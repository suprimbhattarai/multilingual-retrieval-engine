import json
from pathlib import Path

from multilingual_retrieval.data_loader import (
    load_documents,
    TRAFFIC_DOCUMENTS_PATH,
)

ROOT_DIR = Path(__file__).resolve().parents[1]

QUERIES_PATH = ROOT_DIR / "data" / "processed" / "multilingual_queries.jsonl"
QRELS_PATH = ROOT_DIR / "data" / "annotations" / "qrels.jsonl"


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {error}")

    return records


def validate_qrels():
    queries = load_jsonl(QUERIES_PATH)
    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)
    qrels = load_jsonl(QRELS_PATH)

    query_ids = {query["query_id"] for query in queries}
    document_ids = {doc["doc_id"] for doc in documents}

    seen_pairs = set()
    judged_queries = set()

    for index, judgment in enumerate(qrels, start=1):
        query_id = judgment.get("query_id")
        doc_id = judgment.get("doc_id")
        relevance = judgment.get("relevance")

        if query_id not in query_ids:
            raise ValueError(f"Unknown query_id at qrels entry {index}: {query_id}")

        if doc_id not in document_ids:
            raise ValueError(f"Unknown doc_id at qrels entry {index}: {doc_id}")

        if type(relevance) is not int or relevance not in (0, 1, 2):
            raise ValueError(f"Invalid relevance grade at entry {index}: {relevance}")

        pair = (query_id, doc_id)

        if pair in seen_pairs:
            raise ValueError(f"Duplicate judgment: query={query_id}, document={doc_id}")

        seen_pairs.add(pair)

        if relevance > 0:
            judged_queries.add(query_id)

    missing_queries = query_ids - judged_queries

    if missing_queries:
        raise ValueError(
            f"Queries without positive judgments: {sorted(missing_queries)}"
        )

    print("=" * 55)
    print("QRELS VALIDATION SUCCESSFUL")
    print("=" * 55)
    print(f"Total queries: {len(query_ids)}")
    print(f"Total documents: {len(document_ids)}")
    print(f"Total judgments: {len(qrels)}")
    print(f"Queries with positive judgments: {len(judged_queries)}")
    print(f"Unique query-document pairs: {len(seen_pairs)}")


if __name__ == "__main__":
    validate_qrels()
