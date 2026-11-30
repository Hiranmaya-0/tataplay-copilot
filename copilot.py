"""Generate policy-backed retention briefs from saved scores and SQLite facts."""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

import mock_llm
from features import FEATURES, build_features
from policy_rag import POLICY_DIR, format_context, retrieve
from prompt_utils import parse_with_retry

OUTPUTS = Path("outputs")


class RetentionBrief(BaseModel):
    """Structured recommendation returned by the chat model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


@lru_cache(maxsize=1)
def load_artifacts():
    priority = pd.read_csv(OUTPUTS / "retention_priority.csv").set_index("subscriber_id")
    segments = pd.read_csv(OUTPUTS / "segments.csv").set_index("subscriber_id")
    if not (priority.index.is_unique and segments.index.is_unique):
        raise ValueError("Priority and segment files must each contain unique subscriber IDs.")
    model = joblib.load(OUTPUTS / "churn_model.joblib")
    return priority, segments, model


def risk_band(probability):
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief(subscriber_id):
    """Re-score one priority subscriber and produce a validated, sourced brief."""
    priority, segments, model = load_artifacts()
    if subscriber_id not in priority.index:
        raise ValueError(f"Subscriber {subscriber_id!r} is absent from the priority list.")
    probability = float(priority.at[subscriber_id, "churn_probability"])
    with closing(sqlite3.connect("data/tataplay.db")) as conn:
        frame = build_features(conn, subscriber_id)
    if len(frame) != 1:
        raise ValueError(f"Expected one database record for {subscriber_id!r}, found {len(frame)}.")

    rescored = float(model.predict_proba(frame[FEATURES])[0, 1])
    if round(rescored, 4) != round(probability, 4):
        raise ValueError(f"Saved probability and database re-score disagree for {subscriber_id}.")
    band = risk_band(probability)
    tenure = int(frame["tenure_months"].iat[0])
    failed = int(frame["n_failed_6m"].iat[0])
    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "segment": segments.at[subscriber_id, "segment_name"],
    }
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    hits = retrieve(query, k=3)
    fact_lines = "\n".join(f"{name}: {value}" for name, value in facts.items())
    user_text = f"FACTS:\n{fact_lines}\n\nPOLICY CONTEXT:\n{format_context(hits)}"

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "RETENTION BRIEF. Use only the supplied policy context to recommend an action. "
         "Reply with one JSON object only.\n{format_instructions}"),
        ("human", "{text}"),
        MessagesPlaceholder("history"),
    ]).partial(format_instructions=parser.get_format_instructions())

    real_policies = {path.name for path in POLICY_DIR.glob("*.txt")}
    retrieved_sources = {hit["source"] for hit in hits}

    def validate(record):
        if record.subscriber_id != subscriber_id or record.risk_band != band:
            raise OutputParserException("subscriber_id and risk_band must match the supplied facts.")
        if record.policy_source not in real_policies & retrieved_sources:
            raise OutputParserException("policy_source must name a real policy from the retrieved context.")

    record, attempts, _ = parse_with_retry(prompt, {"text": user_text}, parser, validate)
    return {
        **facts, "churn_probability": probability, "rescored_probability": rescored,
        "status": "valid" if record is not None else "manual_review", "attempts": attempts,
        "brief": json.loads(record.model_dump_json()) if record is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subscriber-id", help="Preview one priority brief without overwriting the batch.")
    args = parser.parse_args()
    mock_llm.reset()
    if args.subscriber_id:
        print(json.dumps(build_brief(args.subscriber_id), indent=2))
        return

    priority, _, _ = load_artifacts()
    bands, actions = Counter(), Counter()
    with (OUTPUTS / "retention_briefs.jsonl").open("w", encoding="utf-8") as target:
        for subscriber_id in priority.index:
            result = build_brief(subscriber_id)
            target.write(json.dumps(result) + "\n")
            if result["brief"] is not None:
                bands[result["risk_band"]] += 1
                actions[result["brief"]["recommended_action"]] += 1
    valid = sum(bands.values())
    print(json.dumps({
        "valid": valid, "manual_review": len(priority) - valid,
        "bands": dict(bands), "actions": dict(actions),
    }, indent=2))


if __name__ == "__main__":
    main()
