from multilingual_retrieval.data_loader import (
    load_documents,
    TRAFFIC_DOCUMENTS_PATH,
)
from multilingual_retrieval.hybrid_retriever import reciprocal_rank_fusion
from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.reranker import CrossEncoderReranker
from multilingual_retrieval.dense_retriever import DenseRetriever


def display_results(title, results, score_field):
    """Display ranked retrieval results."""

    print(f"\n{title}")
    print("=" * 70)

    if not results:
        print("No matching documents found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document: {result['doc_id']}")
        print(f"Section: {result.get('section')}")
        print(f"Page: {result.get('page_number')}")
        print(f"Language: {result['language']}")
        print(f"Score: {result[score_field]:.6f}")

        print("\nDocument text:")
        print(result["text"][:500])

        print("-" * 70)


def main():
    # Load the selected traffic-rule documents.
    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)

    print(f"Loaded documents: {len(documents)}")

    # Initialize BM25 and Dense Retrieval only once.
    bm25 = BM25Retriever(documents)
    dense = DenseRetriever(documents)
    reranker = CrossEncoderReranker()

    print("\nBM25, Dense, and Hybrid Retrieval are ready.")

    while True:
        query = input("\nEnter query (or 'exit'): ").strip()

        if query.lower() == "exit":
            print("Exiting search.")
            break

        if not query:
            print("Please enter a query.")
            continue

        # Retrieve candidates from both retrieval systems.
        candidate_k = min(len(documents), 10)

        bm25_results = bm25.search(
            query,
            top_k=candidate_k,
        )

        dense_results = dense.search(
            query,
            top_k=candidate_k,
        )

        # Combine rankings using Reciprocal Rank Fusion.
        hybrid_results = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            dense_results=dense_results,
            top_k=5,
        )

        reranked_results = reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_k=5,
        )

        # Display the top five results from each system.
        display_results(
            "BM25 RESULTS",
            bm25_results[:5],
            "score",
        )

        display_results(
            "DENSE SEMANTIC RETRIEVAL RESULTS",
            dense_results[:5],
            "score",
        )

        display_results(
            "HYBRID RETRIEVAL RESULTS",
            hybrid_results,
            "rrf_score",
        )

        display_results(
            "CROSS-ENCODER RERANKED RESULTS",
            reranked_results,
            "rerank_score",
        )


if __name__ == "__main__":
    main()
