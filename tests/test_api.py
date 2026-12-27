import json

import pytest


def test_api_creation_requires_optional_dependency_or_creates_app(tmp_path):
    from multilingual_retrieval.api import create_app

    document = {
        "doc_id": "d1",
        "language": "ne",
        "text": "चालकको कर्तव्य र जिम्मेवारी",
        "source": "test",
    }
    path = tmp_path / "documents.jsonl"
    path.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        app = create_app(path)
    except ImportError as error:
        assert "API extra" in str(error)
    else:
        assert app.title == "Multilingual Retrieval Engine"


def test_api_health_and_search_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from multilingual_retrieval.api import create_app

    app = create_app()
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["document_count"] == 30

    response = client.post("/search", json={"query": "sawari chalak", "top_k": 3, "method": "bm25"})
    assert response.status_code == 200
    assert response.json()["method"] == "BM25"
    assert response.json()["results"]
