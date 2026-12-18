import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"

TRAFFIC_DOCUMENTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "selected_documents.jsonl"
)

SUPPORTED_LANGUAGES = {"en", "ne", "ne-Latn", "mixed"}

REQUIRED_FIELDS = {"doc_id", "language", "text", "source"}


def load_documents(file_path: Path = DOCUMENTS_PATH) -> list[dict]:
    documents = []
    seen_ids = set()

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                document = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(f"Line {line_number}: Invalid JSON") from error

            if not isinstance(document, dict):
                raise ValueError(f"Line {line_number}: Document must be a JSON object")

            missing_fields = REQUIRED_FIELDS - document.keys()

            if missing_fields:
                raise ValueError(f"Line {line_number}: Missing fields {missing_fields}")

            for field in REQUIRED_FIELDS:

                if not isinstance(document[field], str) or not document[field].strip():
                    raise ValueError(
                        f"Line {line_number}: " f"'{field}' must be a non-empty string"
                    )

            if document["language"] not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Line {line_number}: "
                    f"Unsupported language '{document['language']}'"
                )

            if document["doc_id"] in seen_ids:
                raise ValueError(
                    f"Line {line_number}: "
                    f"Duplicate document ID '{document['doc_id']}'"
                )

            seen_ids.add(document["doc_id"])
            documents.append(document)

    if not documents:
        raise ValueError(f"No documents found in {file_path}")

    return documents
