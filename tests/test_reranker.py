import pytest

from multilingual_retrieval.reranker import CrossEncoderReranker


class FakeCrossEncoder:

    def predict(self, pairs):

        return [0.2, 0.9, 0.5]


def test_reranker_sorts_documents_by_score():

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)

    reranker.model = FakeCrossEncoder()

    documents = [
        {"doc_id": "doc_001", "text": "Document one"},
        {"doc_id": "doc_002", "text": "Document two"},
        {"doc_id": "doc_003", "text": "Document three"},
    ]

    results = reranker.rerank(
        "test query",
        documents,
        top_k=3,
    )

    assert results[0]["doc_id"] == "doc_002"
    assert results[1]["doc_id"] == "doc_003"
    assert results[2]["doc_id"] == "doc_001"


def test_reranker_returns_top_k():

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)

    reranker.model = FakeCrossEncoder()

    documents = [
        {"doc_id": "doc_001", "text": "Document one"},
        {"doc_id": "doc_002", "text": "Document two"},
        {"doc_id": "doc_003", "text": "Document three"},
    ]

    results = reranker.rerank(
        "test query",
        documents,
        top_k=2,
    )

    assert len(results) == 2


def test_reranker_rejects_empty_query():

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)

    reranker.model = FakeCrossEncoder()

    with pytest.raises(ValueError):
        reranker.rerank(" ", [], top_k=2)


def test_reranker_returns_empty_documents():

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)

    reranker.model = FakeCrossEncoder()

    assert reranker.rerank("test query", []) == []
