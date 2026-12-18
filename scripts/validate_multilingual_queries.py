import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "multilingual_queries.jsonl"

SUPPORTED_LANGUAGES = {"en", "ne", "ne-Latn", "mixed"}


def main():
    queries = []
    query_ids = set()

    with QUERIES_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            query = json.loads(line)

            required_fields = {
                "query_id",
                "intent_id",
                "language",
                "text",
            }

            missing = required_fields - query.keys()

            if missing:
                raise ValueError(f"Line {line_number}: Missing fields: {missing}")

            if query["query_id"] in query_ids:
                raise ValueError(f"Duplicate query_id: {query['query_id']}")

            if query["language"] not in SUPPORTED_LANGUAGES:
                raise ValueError(f"Unsupported language: {query['language']}")

            if not query["text"].strip():
                raise ValueError(f"Empty query text at line {line_number}")

            query_ids.add(query["query_id"])
            queries.append(query)

    print("Query validation successful.")
    print(f"Total queries: {len(queries)}")

    for language in sorted(SUPPORTED_LANGUAGES):
        count = sum(query["language"] == language for query in queries)
        print(f"{language}: {count}")


if __name__ == "__main__":
    main()
