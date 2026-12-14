from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.dense_retriever import DenseRetriever


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    dense_results: list[dict],
    top_k: int = 5,
    k: int = 60,
) -> list[dict]:

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    scores = {}
    documents = {}
    ranks = {}

    retrieval_lists = [
        ("bm25", bm25_results),
        ("dense", dense_results),
    ]

    for retriever_name, results in retrieval_lists:

        for rank, result in enumerate(results, start=1):

            doc_id = result["doc_id"]

            if doc_id not in scores:
                scores[doc_id] = 0.0
                documents[doc_id] = result.copy()
                ranks[doc_id] = {}

            scores[doc_id] += 1.0 / (k + rank)
            ranks[doc_id][retriever_name] = rank

    ranked_documents = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True,
    )

    fused_results = []

    for doc_id in ranked_documents[:top_k]:

        result = documents[doc_id].copy()

        result["rrf_score"] = scores[doc_id]
        result["bm25_rank"] = ranks[doc_id].get("bm25")
        result["dense_rank"] = ranks[doc_id].get("dense")

        fused_results.append(result)

    return fused_results


class HybridRetriever:

    def __init__(self, documents: list[dict]):

        self.bm25 = BM25Retriever(documents)
        self.dense = DenseRetriever(documents)

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        candidate_k = min(len(self.bm25.documents), max(top_k, 10))

        bm25_results = self.bm25.search(
            query,
            top_k=candidate_k,
        )

        dense_results = self.dense.search(
            query,
            top_k=candidate_k,
        )

        return reciprocal_rank_fusion(
            bm25_results,
            dense_results,
            top_k=top_k,
        )
