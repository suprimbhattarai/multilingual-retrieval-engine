import math


def precision_at_k(ranked_doc_ids, relevant_doc_ids, k=5):
    """
    Fraction of the top-k retrieved documents that are relevant.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k = ranked_doc_ids[:k]

    if not top_k:
        return 0.0

    relevant_count = sum(doc_id in relevant_doc_ids for doc_id in top_k)

    return relevant_count / k


def recall_at_k(ranked_doc_ids, relevant_doc_ids, k=5):
    """
    Fraction of all known relevant documents retrieved in top-k.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_doc_ids:
        return 0.0

    top_k = ranked_doc_ids[:k]

    relevant_count = sum(doc_id in relevant_doc_ids for doc_id in top_k)

    return relevant_count / len(relevant_doc_ids)


def reciprocal_rank(ranked_doc_ids, relevant_doc_ids):
    """
    Reciprocal rank of the first relevant document.
    """
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(ranked_doc_ids, relevance_grades, k=5):
    """
    Normalized Discounted Cumulative Gain.

    relevance_grades:
        Dictionary mapping document IDs to relevance grades.
        Example: {"doc_A": 2, "doc_B": 1}
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    def dcg(doc_ids):
        score = 0.0

        for rank, doc_id in enumerate(doc_ids[:k], start=1):
            grade = relevance_grades.get(doc_id, 0)
            gain = (2**grade) - 1
            discount = math.log2(rank + 1)

            score += gain / discount

        return score

    actual_dcg = dcg(ranked_doc_ids)

    ideal_doc_ids = sorted(
        relevance_grades,
        key=lambda doc_id: relevance_grades[doc_id],
        reverse=True,
    )

    ideal_dcg = dcg(ideal_doc_ids)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate_ranking(ranked_doc_ids, relevance_grades, k=5):
    """
    Calculate all evaluation metrics for one query.
    """
    relevant_doc_ids = {
        doc_id for doc_id, grade in relevance_grades.items() if grade > 0
    }

    return {
        f"precision@{k}": precision_at_k(ranked_doc_ids, relevant_doc_ids, k),
        f"recall@{k}": recall_at_k(ranked_doc_ids, relevant_doc_ids, k),
        "mrr": reciprocal_rank(ranked_doc_ids, relevant_doc_ids),
        f"ndcg@{k}": ndcg_at_k(ranked_doc_ids, relevance_grades, k),
    }
