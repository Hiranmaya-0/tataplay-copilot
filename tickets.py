"""Evaluate three ticket prompts and extract validated support records."""
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import recovered_rate_limits
from prompt_utils import parse_with_retry, prompt_to_llm

RAW = Path("data/raw")
OUTPUTS = Path("outputs")
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = (
    "TICKET CLASSIFIER. You are a support desk triage agent. "
    "Classify the customer's primary intent into one of these labels: "
    "billing, signal, plan_change, cancellation. Respond with only the label. "
    "Do not create new labels."
)


class TicketRecord(BaseModel):
    """Fields extracted from one free-text support ticket."""

    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def classify_tickets(tickets):
    examples = "\n".join(f"Ticket: {row['text']}\nLabel: {row['label']}"
                         for row in read_rows(RAW / "few_shot_examples.csv"))
    prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": f"{STRONG}\n\n{examples}"}
    readable = [row for row in tickets if row["text"].strip() != "..."]
    predictions = {}
    results = {}
    for name, system in prompts.items():
        prompt = ChatPromptTemplate.from_messages([("system", "{rules}"), ("human", "{text}")]).partial(rules=system)
        chain = prompt | prompt_to_llm | StrOutputParser()
        mock_llm.reset()
        before = recovered_rate_limits()
        outputs = [chain.invoke({"text": row["text"]}) for row in readable]
        correct = sum(output == row["true_category"] for row, output in zip(readable, outputs, strict=True))
        predictions[name] = outputs
        results[name] = {
            "total": len(readable), "valid": sum(output in mock_llm.LABELS for output in outputs),
            "correct": correct, "accuracy": correct / len(readable),
            "rate_limits": recovered_rate_limits() - before,
        }

    wrong = []
    columns = ["ticket_id", "true_category", "zero_shot", "few_shot"]
    with (OUTPUTS / "ticket_classification.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        for index, row in enumerate(readable):
            result = {
                "ticket_id": row["ticket_id"], "true_category": row["true_category"],
                "zero_shot": predictions["zero_shot"][index], "few_shot": predictions["few_shot"][index],
            }
            writer.writerow(result)
            if result["true_category"] != result["few_shot"]:
                wrong.append(result | {"text": row["text"]})
    return {"prompt_results": results, "few_shot_errors": wrong}


def pydantic_demo():
    fields = {"subscriber_id": None, "category": "billing", "urgency": "3", "wants_refund": True}
    record = TicketRecord.model_validate(fields)
    examples = {"coerced_urgency": record.urgency, "coerced_type": type(record.urgency).__name__}
    for name, invalid in [("urgency_9", {"urgency": 9}), ("category_refund", {"category": "refund"})]:
        try:
            TicketRecord.model_validate(fields | invalid)
        except ValidationError as error:
            examples[name] = [{"field": ".".join(map(str, item["loc"])), "type": item["type"]}
                              for item in error.errors()]
        else:
            raise AssertionError(f"Expected validation to reject {invalid}")
    return examples


def first_failure_kind(reply, ticket_text):
    try:
        decoded = json.loads(reply)
    except json.JSONDecodeError:
        return "non_json_unreadable" if ticket_text.strip() == "..." else "non_json_chatty"
    try:
        TicketRecord.model_validate(decoded)
    except ValidationError as error:
        return "schema_" + "_".join(str(item["loc"][0]) for item in error.errors())
    return "other_parser_error"


def extract_tickets(tickets):
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the support fields from the ticket.\n{format_instructions}"),
        ("human", "{text}"),
        MessagesPlaceholder("history"),
    ]).partial(format_instructions=parser.get_format_instructions())
    mock_llm.reset()
    before = recovered_rate_limits()
    counts, first_failures = Counter(), Counter()
    with (OUTPUTS / "ticket_extractions.jsonl").open("w", encoding="utf-8") as target:
        for row in tickets:
            record, attempts, failures = parse_with_retry(prompt, {"text": row["text"]}, parser)
            if failures:
                first_failures[first_failure_kind(failures[0][0], row["text"])] += 1
            status = "manual_review" if record is None else "valid"
            if record is None:
                counts["manual_review"] += 1
            else:
                counts[f"valid_after_{attempts}_attempts"] += 1
                counts["wants_refund"] += record.wants_refund
                counts["null_subscriber_id"] += record.subscriber_id is None
            target.write(json.dumps({
                "ticket_id": row["ticket_id"], "status": status, "attempts": attempts,
                "record": json.loads(record.model_dump_json()) if record is not None else None,
            }) + "\n")
    return {
        "pydantic_demo": pydantic_demo(), "counts": dict(counts),
        "first_failures": dict(first_failures), "rate_limits": recovered_rate_limits() - before,
    }


def main():
    OUTPUTS.mkdir(exist_ok=True)
    tickets = read_rows(RAW / "tickets.csv")
    print(json.dumps({"classification": classify_tickets(tickets), "extraction": extract_tickets(tickets)}, indent=2))


if __name__ == "__main__":
    main()
