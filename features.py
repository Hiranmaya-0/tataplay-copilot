"""Shared point-in-time churn features for training and SQLite re-scoring."""
import numpy as np
import pandas as pd

SNAPSHOT = "2026-03-31"
WINDOW_START = "2025-10-01"
NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
    "recency_days",
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKAGE = ["next_cycle_recharge_inr", "closure_request_logged"]

FEATURE_QUERY = """
WITH recharge_features AS (
    SELECT subscriber_id,
           SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS n_success_6m,
           SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m,
           MAX(CASE WHEN status = 'success' THEN DATE(recharge_date) END) AS last_success
    FROM recharges
    WHERE DATE(recharge_date) BETWEEN :window_start AND :snapshot
      AND (:subscriber_id IS NULL OR subscriber_id = :subscriber_id)
    GROUP BY subscriber_id
)
SELECT s.*,
       COALESCE(r.n_success_6m, 0) AS n_success_6m,
       COALESCE(r.n_failed_6m, 0) AS n_failed_6m,
       CAST(JULIANDAY(:snapshot) - JULIANDAY(r.last_success) AS INTEGER) AS recency_days
FROM subscribers AS s
LEFT JOIN recharge_features AS r USING (subscriber_id)
WHERE :subscriber_id IS NULL OR s.subscriber_id = :subscriber_id
ORDER BY s.rowid
"""


def build_features(conn, subscriber_id=None):
    """Compute observation-window counts and return None values as NumPy NaNs."""
    frame = pd.read_sql_query(FEATURE_QUERY, conn, params={
        "window_start": WINDOW_START, "snapshot": SNAPSHOT, "subscriber_id": subscriber_id,
    })
    strings = CATEGORICAL + ["closure_request_logged"]
    categories = frame[strings].astype(object)
    frame[strings] = categories.where(categories.notna(), np.nan)
    numbers = NUMERIC + ["next_cycle_recharge_inr"]
    frame[numbers] = frame[numbers].apply(pd.to_numeric)
    return frame
