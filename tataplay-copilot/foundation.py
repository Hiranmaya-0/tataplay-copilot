"""Audit and clean synthetic exports, load SQLite and execute the four queries."""
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
CLEAN = Path("data/clean")
CITY_ALIASES = {
    "bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
    "calcutta": "Kolkata", "new delhi": "Delhi", "hyd": "Hyderabad",
}


def audit(frame):
    return {
        "shape": list(frame.shape),
        "columns": [
            [col, str(frame[col].dtype), int(frame[col].isna().sum()),
             round(100 * frame[col].isna().mean(), 4)]
            for col in frame
        ],
        "duplicates": int(frame.duplicated().sum()),
    }


def clean_subscribers(raw):
    clean = raw.drop_duplicates().copy()
    city = clean["city"].str.strip().str.lower()
    clean["city"] = city.map(CITY_ALIASES).fillna(city.str.title())
    clean["auto_renew"] = clean["auto_renew"].str.strip().str.lower().map(
        {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
    )
    invalid_age = clean["age"].notna() & ~clean["age"].between(10, 100)
    clean.loc[invalid_age, "age"] = None
    changes = {
        "city_spellings": int(clean["city"].ne(raw.loc[clean.index, "city"]).sum()),
        "auto_renew_spellings": int(clean["auto_renew"].ne(raw.loc[clean.index, "auto_renew"]).sum()),
        "ages_set_missing": int(invalid_age.sum()),
        "duplicates_removed": len(raw) - len(clean),
    }
    return clean, changes


def clean_recharges(raw, subscribers):
    unique = raw.drop_duplicates()
    clean = unique.loc[unique["subscriber_id"].isin(subscribers["subscriber_id"])].copy()
    old_status = clean["status"]
    clean["status"] = old_status.str.lower()
    amounts = pd.to_numeric(clean["amount_inr"], errors="coerce")
    prices = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    clean["amount_inr"] = amounts.fillna(clean["subscriber_id"].map(prices)).astype(int)
    clean["recharge_date"] = pd.to_datetime(clean["recharge_date"], format="%Y-%m-%d")
    changes = {
        "duplicates_removed": len(raw) - len(unique),
        "orphans_removed": len(unique) - len(clean),
        "status_spellings": int(clean["status"].ne(old_status).sum()),
        "amounts_rebuilt": int(amounts.isna().sum()),
        "dates_parsed": len(clean),
    }
    return clean, changes


def run_queries(conn):
    """Run the semicolon-terminated statements in file order."""
    script = Path("sql/queries.sql").read_text(encoding="utf-8")
    statements = [statement for statement in script.split(";") if statement.strip()]
    return [pd.read_sql_query(statement, conn) for statement in statements]


def main():
    raw_subs = pd.read_csv(RAW / "subscribers.csv")
    raw_recharges = pd.read_csv(RAW / "recharges.csv")
    plans = pd.read_csv(RAW / "plans.csv")
    subs, subscriber_changes = clean_subscribers(raw_subs)
    recharges, recharge_changes = clean_recharges(raw_recharges, subs)

    CLEAN.mkdir(parents=True, exist_ok=True)
    subs.to_csv(CLEAN / "subscribers.csv", index=False)
    recharges.to_csv(CLEAN / "recharges.csv", index=False, date_format="%Y-%m-%d")
    shutil.copyfile(RAW / "plans.csv", CLEAN / "plans.csv")
    with closing(sqlite3.connect("data/tataplay.db")) as conn:
        for table, frame in {"subscribers": subs, "recharges": recharges, "plans": plans}.items():
            frame.to_sql(table, conn, if_exists="replace", index=False)
        q1, q2, q3, q4 = run_queries(conn)

    success = recharges.loc[recharges["status"].eq("success")]
    joined = success.merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
    joined = joined.merge(plans[["plan_id", "plan_name"]], on="plan_id")
    premium = joined.groupby("plan_name").agg(
        total_inr=("amount_inr", "sum"), average_inr=("amount_inr", "mean"),
        subscribers=("subscriber_id", "nunique"),
    ).loc["Premium"]
    sql_premium = q1.set_index("plan_name").loc["Premium"]
    pd.testing.assert_series_equal(premium, sql_premium, check_exact=False)
    print(json.dumps({
        "sqlite_version": sqlite3.sqlite_version,
        "subscribers_raw": audit(raw_subs) | {
            "distinct_ids": raw_subs["subscriber_id"].nunique(),
            "invalid_age": int((raw_subs["age"].notna() & ~raw_subs["age"].between(10, 100)).sum()),
            "city_spellings": raw_subs["city"].nunique(),
            "auto_renew_spellings": raw_subs["auto_renew"].nunique(),
        },
        "recharges_raw": audit(raw_recharges) | {
            "distinct_ids": raw_recharges["recharge_id"].nunique(),
            "non_numeric_amounts": int(pd.to_numeric(raw_recharges["amount_inr"], errors="coerce").isna().sum()),
            "status_spellings": raw_recharges["status"].nunique(),
            "orphans": int((~raw_recharges["subscriber_id"].isin(raw_subs["subscriber_id"])).sum()),
        },
        "subscriber_changes": subscriber_changes,
        "recharge_changes": recharge_changes,
        "subscribers_clean": {
            "rows": len(subs), "city": subs["city"].value_counts().to_dict(),
            "auto_renew": subs["auto_renew"].value_counts().to_dict(),
            "missing_age": int(subs["age"].isna().sum()),
            "missing_payment": int(subs["payment_mode"].isna().sum()),
            "churners": int(subs["churned"].sum()),
        },
        "recharges_clean": {
            "rows": len(recharges), "status": recharges["status"].value_counts().to_dict(),
            "successful_inr": int(success["amount_inr"].sum()),
        },
        "q1": q1.to_dict("records"),
        "q2": {"rows": len(q2), "tenure_zero": int(q2["tenure_months"].eq(0).sum())},
        "q3_rank_one": q3.loc[q3["spend_rank"].eq(1), "city"].value_counts().to_dict(),
        "q3_row_number_one": q3.loc[q3["row_num"].eq(1), "city"].value_counts().to_dict(),
        "q3_kolkata": q3.loc[q3["city"].eq("Kolkata")].head(4).to_dict("records"),
        "q4": q4.to_dict("records"),
    }, indent=2))


if __name__ == "__main__":
    main()
