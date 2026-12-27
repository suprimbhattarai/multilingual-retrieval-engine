"""Validated JSONL loading for the document collection."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_PATH = PROJECT_ROOT / "data" / "raw" / "documents.jsonl"
TRAFFIC_DOCUMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "selected_documents.jsonl"
SUPPORTED_LANGUAGES = {"en", "ne", "ne-Latn", "mixed"}
REQUIRED_FIELDS = {"doc_id", "language", "text", "source"}


def load_documents(file_path: Path = DOCUMENTS_PATH) -> list[dict]:
    """Load and validate documents from a UTF-8 JSON Lines file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document file does not exist: {path}")

    documents = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as file:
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
                raise ValueError(f"Line {line_number}: Missing fields {sorted(missing_fields)}")
            for field in REQUIRED_FIELDS:
                value = document[field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Line {line_number}: '{field}' must be a non-empty string")
            if document["language"] not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Line {line_number}: Unsupported language '{document['language']}'"
                )
            if document["doc_id"] in seen_ids:
                raise ValueError(f"Line {line_number}: Duplicate document ID '{document['doc_id']}'")

            seen_ids.add(document["doc_id"])
            documents.append(document)

    if not documents:
        raise ValueError(f"No documents found in {path}")
    return documents
