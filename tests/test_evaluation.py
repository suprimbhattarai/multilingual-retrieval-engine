import pytest

from multilingual_retrieval.evaluation import (
    evaluate_ranking,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_recall_and_reciprocal_rank():
    ranked = ["d1", "d2", "d3"]
    relevant = {"d2", "d3"}
    assert precision_at_k(ranked, relevant, k=2) == 0.5
    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["d1", "d2"], {"d1": 2, "d2": 1}, k=2) == pytest.approx(1.0)


def test_evaluate_ranking_returns_expected_metrics():
    result = evaluate_ranking(["d1", "d2"], {"d1": 2, "d2": 0}, k=2)
    assert result["precision@2"] == 0.5
    assert result["recall@2"] == 1.0
    assert result["mrr"] == 1.0
    assert result["ndcg@2"] == pytest.approx(1.0)


def test_metrics_reject_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k([], set(), k=0)
