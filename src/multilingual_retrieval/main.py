from multilingual_retrieval.data_loader import load_documents
from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.dense_retriever import DenseRetriever
from multilingual_retrieval.hybrid_retriever import HybridRetriever
from multilingual_retrieval.reranker import CrossEncoderReranker


def display_results(title, results, score_field):

    print(f"\n{title}")
    print("=" * 65)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Document: {result['doc_id']}")
        print(f"Language: {result['language']}")
        print(f"Score: {result[score_field]:.6f}")
        print(f"Text: {result['text']}")


def main():

    documents = load_documents()

    print(f"Total documents: {len(documents)}")

    bm25 = BM25Retriever(documents)
    dense = DenseRetriever(documents)
    hybrid = HybridRetriever(documents)
    reranker = CrossEncoderReranker()

    while True:

        query = input("\nEnter query (or 'exit'): ")

        if query.lower() == "exit":
            break

        bm25_results = bm25.search(query, top_k=4)

        dense_results = dense.search(query, top_k=4)

        hybrid_results = hybrid.search(query, top_k=4)

        reranked_results = reranker.rerank(
            query,
            hybrid_results,
            top_k=4,
        )

        display_results(
            "BM25 RESULTS",
            bm25_results,
            "score",
        )

        display_results(
            "DENSE RESULTS",
            dense_results,
            "score",
        )

        display_results(
            "HYBRID RESULTS",
            hybrid_results,
            "rrf_score",
        )

        display_results(
            "HYBRID + CROSS-ENCODER RESULTS",
            reranked_results,
            "rerank_score",
        )


if __name__ == "__main__":
    main()
