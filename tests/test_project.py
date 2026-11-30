"""Check the delivered artifacts and the API behaviours used by the pipeline."""
import csv
import json
import sqlite3
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import mock_llm
from churn import THRESHOLDS, metrics, read_modelling_table
from copilot import RetentionBrief, risk_band
from features import FEATURES, build_features
from foundation import run_queries
from llm_client import LLMError, call_llm, recovered_rate_limits
from policy_rag import FALLBACK, THRESHOLD, answer_from_hits, chunk_text, contains_fact
from segments_spend import SEGMENT_FEATURES, SPEND_FEATURES
from tickets import TicketRecord

OUTPUTS = Path("outputs")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_jsonl(filename):
    return [json.loads(line) for line in (OUTPUTS / filename).read_text(encoding="utf-8").splitlines()]


class FoundationTests(unittest.TestCase):
    def test_audit_and_sql(self):
        raw_subs = pd.read_csv("data/raw/subscribers.csv")
        raw_recharges = pd.read_csv("data/raw/recharges.csv")
        self.assertEqual((len(raw_subs), raw_subs.duplicated().sum()), (2415, 15))
        self.assertEqual((len(raw_recharges), raw_recharges.duplicated().sum()), (13055, 60))
        with closing(sqlite3.connect("data/tataplay.db")) as conn:
            q1, q2, q3, q4 = run_queries(conn)
            all_features = build_features(conn)
            no_recharge_id = q2.loc[q2["tenure_months"].eq(0), "subscriber_id"].iat[0]
            no_recharges = build_features(conn, no_recharge_id)
        self.assertEqual(q1["total_inr"].tolist(), [1471199, 1323622, 1283471, 1262398, 782554, 334329])
        self.assertEqual(q1["total_inr"].sum(), 6457573)
        self.assertEqual((len(q2), q2["tenure_months"].eq(0).sum()), (76, 68))
        self.assertEqual(q3.loc[q3["spend_rank"].eq(1)].groupby("city").size().tolist(), [10, 10, 5, 5, 2, 6, 4])
        self.assertEqual((len(q4), q4["running_inr"].iat[-1]), (5, 2490))
        self.assertEqual(len(all_features), 2400)
        self.assertEqual(all_features["recency_days"].isna().sum(), 76)
        self.assertEqual(no_recharges[["n_success_6m", "n_failed_6m"]].iloc[0].tolist(), [0, 0])
        self.assertTrue(no_recharges["recency_days"].isna().all())

    def test_sqlite_and_csv_features_match(self):
        expected = read_modelling_table().set_index("subscriber_id")
        missing_payment = expected.loc[expected["payment_mode"].isna()].index[0]
        with closing(sqlite3.connect("data/tataplay.db")) as conn:
            sqlite_frame = build_features(conn).set_index("subscriber_id")
            one = build_features(conn, missing_payment).set_index("subscriber_id")
        pd.testing.assert_frame_equal(sqlite_frame[FEATURES], expected[FEATURES])
        self.assertTrue(np.isnan(one["payment_mode"].iat[0]))
        pd.testing.assert_frame_equal(one[FEATURES], expected.loc[[missing_payment], FEATURES], check_dtype=False)


class ModelTests(unittest.TestCase):
    def test_churn_probabilities_and_acceptance_bars(self):
        frame = read_modelling_table()
        work, test = train_test_split(frame, test_size=0.2, stratify=frame["churned"], random_state=42)
        train, val = train_test_split(work, test_size=0.25, stratify=work["churned"], random_state=42)
        self.assertEqual([(len(x), x["churned"].sum()) for x in (train, val, test)],
                         [(1440, 308), (480, 103), (480, 103)])
        model = joblib.load(OUTPUTS / "churn_model.joblib")
        self.assertEqual(model.feature_names_in_.tolist(), FEATURES)
        self.assertEqual(len(model.named_steps["preprocess"].get_feature_names_out()), 31)
        val_probabilities = model.predict_proba(val[FEATURES])[:, 1]
        threshold = min(THRESHOLDS, key=lambda t: (metrics(val["churned"], val_probabilities >= t)["cost_inr"], t))
        scores = read_csv(OUTPUTS / "test_scores.csv")
        self.assertEqual(list(scores[0]), ["subscriber_id", "churn_probability", "churned"])
        self.assertEqual([row["subscriber_id"] for row in scores], test["subscriber_id"].tolist())
        labels = [int(row["churned"]) for row in scores]
        self.assertEqual(labels, test["churned"].tolist())
        probabilities = np.array([float(row["churn_probability"]) for row in scores])
        np.testing.assert_array_equal(probabilities, model.predict_proba(test[FEATURES])[:, 1])
        outcome = metrics(labels, probabilities >= threshold)
        self.assertLessEqual(outcome["cost_inr"], 74160)
        self.assertGreaterEqual(outcome["recall"], 0.55)
        self.assertGreaterEqual(outcome["f1"], 0.50)

    def test_segments_spend_models_and_priority(self):
        subscribers = pd.read_csv("data/clean/subscribers.csv").set_index("subscriber_id")
        segments = pd.read_csv(OUTPUTS / "segments.csv").set_index("subscriber_id")
        self.assertEqual(len(segments), 2400)
        self.assertEqual(segments["segment_name"].value_counts().to_dict(),
                         {"At-Risk": 784, "Budget Regulars": 593, "Established Viewers": 543, "Premium": 480})
        bundle = joblib.load(OUTPUTS / "segment_model.joblib")
        scaled = bundle["scaler"].transform(subscribers.loc[segments.index, SEGMENT_FEATURES])
        self.assertEqual(bundle["kmeans"].predict(scaled).tolist(), segments["segment_id"].tolist())
        for name in ("linear", "ridge", "lasso"):
            model = joblib.load(OUTPUTS / f"spend_{name}.joblib")
            self.assertEqual(model.feature_names_in_.tolist(), SPEND_FEATURES)

        priority = pd.read_csv(OUTPUTS / "retention_priority.csv")
        scores = pd.read_csv(OUTPUTS / "test_scores.csv")
        self.assertEqual(len(priority), 15)
        self.assertGreaterEqual(priority["churned"].sum(), 9)
        all_scored = subscribers.loc[scores["subscriber_id"], SPEND_FEATURES]
        ridge = joblib.load(OUTPUTS / "spend_ridge.joblib")
        expected_risk = scores["churn_probability"] * ridge.predict(all_scored)
        self.assertEqual(priority["subscriber_id"].tolist(), scores.loc[expected_risk.nlargest(15).index, "subscriber_id"].tolist())
        np.testing.assert_allclose(priority["revenue_at_risk_inr"],
                                   priority["churn_probability"] * priority["predicted_next_recharge_inr"])


class ChatTests(unittest.TestCase):
    messages = [{"role": "user", "content": "What is my name?"}]

    def setUp(self):
        mock_llm.reset()

    def test_mock_length_and_rate_limits(self):
        with self.assertLogs("llm_client", level="WARNING") as logs:
            call_llm(self.messages, max_tokens=3)
        self.assertIn("finish_reason=length", logs.output[0])
        mock_llm.reset()
        before = recovered_rate_limits()
        for _ in range(30):
            self.assertEqual(call_llm(self.messages), "I do not know your name.")
        self.assertEqual((mock_llm._state["calls"], recovered_rate_limits() - before), (33, 3))

    def test_retries_only_on_429_and_stops_after_three(self):
        for status in (400, 401, 404, 429):
            with self.subTest(status=status):
                response = mock_llm.Response(status, {"error": {"message": "test response"}})
                with patch("mock_llm.post", return_value=response) as post, patch("llm_client.time.sleep") as sleep:
                    with self.assertRaisesRegex(LLMError, str(status)):
                        call_llm(self.messages)
                expected_retries = 3 if status == 429 else 0
                self.assertEqual(post.call_count, expected_retries + 1)
                self.assertEqual([call.args[0] for call in sleep.call_args_list],
                                 [0.05 * 2 ** attempt for attempt in range(expected_retries)])

    def test_live_configuration_routes_to_requests(self):
        completion = mock_llm.Response(200, {"choices": [
            {"finish_reason": "stop", "message": {"content": "test response"}},
        ]})
        settings = {"LLM_MODE": "live", "LLM_API_KEY": "unit-test-placeholder",
                    "LLM_URL": "https://example.invalid/chat"}
        with patch.dict("os.environ", settings), patch("requests.post", return_value=completion) as post:
            self.assertEqual(call_llm(self.messages), "test response")
        post.assert_called_once_with(settings["LLM_URL"], timeout=30, headers={
            "Authorization": "Bearer unit-test-placeholder", "Content-Type": "application/json",
        }, json={"model": "openai/gpt-4o-mini", "messages": self.messages, "temperature": 0.0, "max_tokens": 300})


class SupportTests(unittest.TestCase):
    def test_ticket_artifacts(self):
        classified = read_csv(OUTPUTS / "ticket_classification.csv")
        self.assertEqual(len(classified), 146)
        self.assertEqual(sum(row["zero_shot"] == row["true_category"] for row in classified), 123)
        self.assertEqual(sum(row["few_shot"] == row["true_category"] for row in classified), 142)
        self.assertTrue(all(row[field] in mock_llm.LABELS for row in classified for field in ("zero_shot", "few_shot")))
        extracted = read_jsonl("ticket_extractions.jsonl")
        tickets = read_csv("data/raw/tickets.csv")
        self.assertEqual([row["ticket_id"] for row in extracted], [row["ticket_id"] for row in tickets])
        self.assertEqual(Counter((row["status"], row["attempts"]) for row in extracted),
                         {("valid", 1): 118, ("valid", 2): 28, ("manual_review", 3): 4})
        for row, raw in zip(extracted, tickets, strict=True):
            if raw["text"] == "...":
                self.assertIsNone(row["record"])
            else:
                TicketRecord.model_validate(row["record"])
        valid = [row["record"] for row in extracted if row["record"] is not None]
        self.assertEqual(sum(record["wants_refund"] for record in valid), 31)
        self.assertEqual(sum(record["subscriber_id"] is None for record in valid), 75)

    def test_rag_artifact_and_threshold_short_circuit(self):
        expected = read_csv("data/raw/policy_eval.csv")
        evaluated = read_csv(OUTPUTS / "rag_eval.csv")
        self.assertEqual(len(evaluated), 16)
        for row, case in zip(evaluated, expected, strict=True):
            self.assertEqual(row["question"], case["question"])
            self.assertEqual(row["expected_file"], case["expected_file"])
            if case["expected_file"]:
                self.assertEqual(row["top1_source"], case["expected_file"])
                self.assertEqual(row["hit_at_3"], "True")
                self.assertTrue(contains_fact(row["grounded_answer"], case["expected_fact"]))
            else:
                self.assertEqual(row["grounded_answer"], FALLBACK)
        self.assertEqual(len({row["ungrounded_answer"] for row in evaluated}), 1)
        with patch("policy_rag.call_llm") as call:
            self.assertEqual(answer_from_hits("unknown", [{"similarity": THRESHOLD - 0.01}]), (FALLBACK, []))
            call.assert_not_called()
        text = "abcdefghijklmnopqrstuvwxyz"
        self.assertEqual(chunk_text(text, 10, 4), [text[0:10], text[6:16], text[12:22], text[18:28]])

    def test_briefs_follow_policy_and_match_database_facts(self):
        rows = read_jsonl("retention_briefs.jsonl")
        priority = read_csv(OUTPUTS / "retention_priority.csv")
        self.assertEqual([row["subscriber_id"] for row in rows], [row["subscriber_id"] for row in priority])
        self.assertEqual(len(rows), 15)
        with closing(sqlite3.connect("data/tataplay.db")) as conn:
            for row, scored in zip(rows, priority, strict=True):
                with self.subTest(subscriber_id=row["subscriber_id"]):
                    self.assertEqual(row["status"], "valid")
                    brief = RetentionBrief.model_validate(row["brief"])
                    self.assertEqual(brief.subscriber_id, row["subscriber_id"])
                    band = risk_band(float(scored["churn_probability"]))
                    self.assertEqual(brief.risk_band, band)
                    self.assertEqual(row["segment"], scored["segment_name"])
                    self.assertAlmostEqual(row["rescored_probability"], float(scored["churn_probability"]), places=4)
                    facts = build_features(conn, row["subscriber_id"]).iloc[0]
                    self.assertEqual(row["tenure_months"], facts["tenure_months"])
                    self.assertEqual(row["failed_recharges_6m"], facts["n_failed_6m"])
                    self.assertEqual(brief.policy_source, "retention_offers_policy.txt")
                    if band != "High":
                        action = "No retention offer applies; keep monitoring the account."
                    elif facts["n_failed_6m"] >= 3:
                        action = "Offer an auto-renew setup call and a 7 day grace extension."
                    elif facts["tenure_months"] >= 12:
                        action = "Offer a loyalty discount of 15 percent on the next three recharges."
                    else:
                        action = "Offer a free add-on pack for 2 months."
                    self.assertEqual(brief.recommended_action, action)


if __name__ == "__main__":
    unittest.main()
