"""Build and evaluate a cosine-similarity policy assistant grounded in local text."""
import csv
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import mock_llm
from llm_client import call_llm

POLICY_DIR = Path("data/policies")
THRESHOLD = 0.32
FALLBACK = "I don't have enough information to answer that."
SYSTEM = (
    "POLICY ASSISTANT. Answer using only the context below. "
    f"If the context is insufficient, respond exactly: {FALLBACK}"
)


def chunk_text(text, size=400, overlap=60):
    """Return overlapping character slices, omitting a redundant final slice."""
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size.")
    return [text[start:start + size] for start in range(0, len(text) - overlap, size - overlap)]


def read_policies():
    return {path.name: path.read_text(encoding="utf-8") for path in sorted(POLICY_DIR.glob("*.txt"))}


class PolicyIndex:
    """An in-memory Chroma collection containing the five local policy files."""

    def __init__(self, size=400, overlap=60):
        self.client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.policies = read_policies()
        embedding = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2", device="cpu")
        self.collection = self.client.create_collection(
            name=f"policies-{size}-{overlap}", embedding_function=embedding,
            configuration={"hnsw": {"space": "cosine"}},
        )
        documents, metadata, ids = [], [], []
        for filename, text in self.policies.items():
            for chunk_number, chunk in enumerate(chunk_text(text, size, overlap)):
                documents.append(chunk)
                metadata.append({"source": filename, "chunk": chunk_number})
                ids.append(f"{filename}:{chunk_number}")
        self.collection.add(ids=ids, documents=documents, metadatas=metadata)
        self.chunk_counts = Counter(item["source"] for item in metadata)

    def retrieve(self, query, k=3):
        """Return ranked chunks with file name, cosine similarity and text."""
        if k < 1:
            raise ValueError("k must be positive.")
        result = self.collection.query(
            query_texts=[query], n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"source": meta["source"], "similarity": 1.0 - distance, "text": text}
            for meta, distance, text in zip(
                result["metadatas"][0], result["distances"][0], result["documents"][0], strict=True,
            )
        ]


@lru_cache(maxsize=1)
def default_index():
    return PolicyIndex()


def retrieve(query, k=3):
    return default_index().retrieve(query, k)


def format_context(hits):
    """Label each chunk with its policy filename."""
    return "\n\n".join(f"[{hit['source']}]\n{hit['text']}" for hit in hits)


def answer_from_hits(question, hits):
    """Apply the calibrated rejection threshold before sending context to the model."""
    if not hits or hits[0]["similarity"] < THRESHOLD:
        return FALLBACK, []
    text = call_llm([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"},
    ])
    return text, list(dict.fromkeys(hit["source"] for hit in hits))


def answer(question):
    """Return the grounded policy answer and its retrieved source filenames."""
    return answer_from_hits(question, retrieve(question))


def words(text):
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_top1(question, policies):
    terms = words(question)
    return max(sorted(policies), key=lambda filename: len(terms & words(policies[filename])))


def contains_fact(text, fact):
    return " ".join(fact.casefold().split()) in " ".join(text.casefold().split())


def evaluate(index, questions):
    mock_llm.reset()
    results = []
    for row in questions:
        question, file, fact = row["question"], row["expected_file"], row["expected_fact"]
        hits = index.retrieve(question)
        grounded, _ = answer_from_hits(question, hits)
        ungrounded = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ])
        results.append({
            "question": question, "expected_file": file, "top1_source": hits[0]["source"],
            "top1_similarity": hits[0]["similarity"], "hit_at_3": any(hit["source"] == file for hit in hits),
            "grounded_answer": grounded, "ungrounded_answer": ungrounded,
            "keyword_top1": keyword_top1(question, index.policies),
            "fact_in_chunks": bool(fact) and any(
                hit["source"] == file and contains_fact(hit["text"], fact) for hit in hits
            ),
            "fact_in_grounded": bool(fact) and contains_fact(grounded, fact),
        })
    return results


def main():
    with Path("data/raw/policy_eval.csv").open(encoding="utf-8", newline="") as source:
        questions = list(csv.DictReader(source))
    standard = default_index()
    small = PolicyIndex(200, 30)
    results = evaluate(standard, questions)
    smaller = evaluate(small, [row for row in questions if row["expected_file"]])
    output_root = Path("outputs")
    output_root.mkdir(exist_ok=True)
    columns = [
        "question", "expected_file", "top1_source", "top1_similarity",
        "hit_at_3", "grounded_answer", "ungrounded_answer",
    ]
    with (output_root / "rag_eval.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    answerable = [row for row in results if row["expected_file"]]
    unanswerable = [row for row in results if not row["expected_file"]]
    lowest_answerable = min(row["top1_similarity"] for row in answerable)
    highest_unanswerable = max(row["top1_similarity"] for row in unanswerable)
    print(json.dumps({
        "chunk_counts": dict(standard.chunk_counts), "small_chunk_counts": dict(small.chunk_counts),
        "top_3_hits": sum(row["hit_at_3"] for row in answerable),
        "top_1_hits": sum(row["top1_source"] == row["expected_file"] for row in answerable),
        "keyword_hits": sum(row["keyword_top1"] == row["expected_file"] for row in answerable),
        "answerable_range": [lowest_answerable, max(row["top1_similarity"] for row in answerable)],
        "answerable_mean": sum(row["top1_similarity"] for row in answerable) / len(answerable),
        "unanswerable_scores": {row["question"]: row["top1_similarity"] for row in unanswerable},
        "threshold": THRESHOLD, "separation_margin": lowest_answerable - highest_unanswerable,
        "fallbacks": sum(row["grounded_answer"] == FALLBACK for row in unanswerable),
        "fact_in_chunks": sum(row["fact_in_chunks"] for row in answerable),
        "fact_in_grounded": sum(row["fact_in_grounded"] for row in answerable),
        "small_fact_in_chunks": sum(row["fact_in_chunks"] for row in smaller),
        "small_fact_in_grounded": sum(row["fact_in_grounded"] for row in smaller),
        "ungrounded_answer_counts": dict(Counter(row["ungrounded_answer"] for row in results)),
        "details": results, "small_details": smaller,
    }, indent=2))


if __name__ == "__main__":
    main()
