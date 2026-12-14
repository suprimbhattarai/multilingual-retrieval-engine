import pytest

from multilingual_retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
)


def test_rrf_combines_rankings():

    bm25_results = [
        {"doc_id": "doc_001", "text": "Document one"},
        {"doc_id": "doc_002", "text": "Document two"},
    ]

    dense_results = [
        {"doc_id": "doc_002", "text": "Document two"},
        {"doc_id": "doc_001", "text": "Document one"},
    ]

    results = reciprocal_rank_fusion(
        bm25_results,
        dense_results,
        top_k=2,
    )

    assert len(results) == 2

    # Both documents occur at rank 1 or 2.
    assert results[0]["doc_id"] in {"doc_001", "doc_002"}


def test_rrf_prefers_document_ranked_first_by_both():

    bm25_results = [
        {"doc_id": "doc_001"},
        {"doc_id": "doc_002"},
    ]

    dense_results = [
        {"doc_id": "doc_001"},
        {"doc_id": "doc_003"},
    ]

    results = reciprocal_rank_fusion(
        bm25_results,
        dense_results,
        top_k=3,
    )

    assert results[0]["doc_id"] == "doc_001"


def test_rrf_rejects_invalid_top_k():

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], top_k=0)


def test_rrf_returns_empty_for_empty_results():

    results = reciprocal_rank_fusion([], [])

    assert results == []
