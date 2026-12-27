"""Validate the pilot corpus, multilingual queries, and relevance judgments."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from multilingual_retrieval.data_loader import TRAFFIC_DOCUMENTS_PATH, load_documents

ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "data" / "processed" / "multilingual_queries.jsonl"
QRELS_PATH = ROOT / "data" / "annotations" / "qrels.jsonl"
SUPPORTED_LANGUAGES = {"en", "ne", "ne-Latn", "mixed"}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}, line {line_number}")
            records.append(value)
    return records


def main() -> None:
    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)
    queries = load_jsonl(QUERIES_PATH)
    judgments = load_jsonl(QRELS_PATH)

    document_ids = {document["doc_id"] for document in documents}
    query_ids = set()
    intent_ids = set()
    language_counts: Counter[str] = Counter()
    for query in queries:
        required = {"query_id", "intent_id", "language", "text"}
        missing = required - query.keys()
        if missing:
            raise ValueError(f"Query is missing fields: {sorted(missing)}")
        if query["query_id"] in query_ids:
            raise ValueError(f"Duplicate query ID: {query['query_id']}")
        if query["language"] not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported query language: {query['language']}")
        if not isinstance(query["text"], str) or not query["text"].strip():
            raise ValueError(f"Empty query text: {query['query_id']}")
        query_ids.add(query["query_id"])
        intent_ids.add(query["intent_id"])
        language_counts[query["language"]] += 1

    seen_pairs = set()
    judged_query_ids = set()
    for judgment in judgments:
        query_id = judgment.get("query_id")
        doc_id = judgment.get("doc_id")
        relevance = judgment.get("relevance")
        if query_id not in query_ids:
            raise ValueError(f"Unknown query in qrels: {query_id}")
        if doc_id not in document_ids:
            raise ValueError(f"Unknown document in qrels: {doc_id}")
        if type(relevance) is not int or relevance not in (0, 1, 2):
            raise ValueError(f"Invalid relevance grade: {relevance}")
        pair = (query_id, doc_id)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate qrel: {pair}")
        seen_pairs.add(pair)
        if relevance > 0:
            judged_query_ids.add(query_id)

    missing_qrels = query_ids - judged_query_ids
    if missing_qrels:
        raise ValueError(f"Queries without positive judgments: {sorted(missing_qrels)}")

    print("PILOT DATA VALIDATION PASSED")
    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(queries)}")
    print(f"Underlying intents: {len(intent_ids)}")
    print(f"Relevance judgments: {len(judgments)}")
    print("Query languages:")
    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")
    print("Note: unjudged query-document pairs remain unjudged, not verified negatives.")


if __name__ == "__main__":
    main()
