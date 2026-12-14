import json

import pytest

from multilingual_retrieval.data_loader import load_documents


def test_load_valid_documents(tmp_path):
    document = {
        "doc_id": "doc_001",
        "language": "ne",
        "text": "मेसिन लर्निङ",
        "source": "manual",
    }

    file_path = tmp_path / "documents.jsonl"
    file_path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    documents = load_documents(file_path)

    assert len(documents) == 1
    assert documents[0]["doc_id"] == "doc_001"


def test_reject_duplicate_document_ids(tmp_path):
    document = {
        "doc_id": "doc_001",
        "language": "en",
        "text": "Machine learning",
        "source": "manual",
    }

    file_path = tmp_path / "documents.jsonl"
    file_path.write_text(
        json.dumps(document) + "\n" + json.dumps(document) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate document ID"):
        load_documents(file_path)


def test_reject_unsupported_language(tmp_path):
    document = {
        "doc_id": "doc_001",
        "language": "fr",
        "text": "Bonjour",
        "source": "manual",
    }

    file_path = tmp_path / "documents.jsonl"
    file_path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported language"):
        load_documents(file_path)


def test_reject_malformed_json(tmp_path):
    file_path = tmp_path / "documents.jsonl"
    file_path.write_text('{"doc_id": "doc_001", invalid}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_documents(file_path)


def test_reject_missing_fields(tmp_path):
    document = {
        "doc_id": "doc_001",
        "language": "en",
        "text": "Machine learning",
    }

    file_path = tmp_path / "documents.jsonl"
    file_path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing fields"):
        load_documents(file_path)
