import json
from pathlib import Path

from multilingual_retrieval.data_loader import (
    load_documents,
    TRAFFIC_DOCUMENTS_PATH,
)
from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.dense_retriever import DenseRetriever
from multilingual_retrieval.hybrid_retriever import reciprocal_rank_fusion
from multilingual_retrieval.reranker import CrossEncoderReranker

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "multilingual_queries.jsonl"

QRELS_PATH = PROJECT_ROOT / "data" / "annotations" / "qrels.jsonl"

TARGET_QUERY_IDS = [
    "q002_latn",
    "q003_latn",
]

CANDIDATE_K = 10


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def display_results(title, results, relevant_docs):

    print(f"\n{title}")
    print("=" * 85)

    if not results:
        print("No results.")
        return

    for rank, document in enumerate(results, start=1):

        doc_id = document["doc_id"]
        relevance = relevant_docs.get(doc_id, 0)

        print(
            f"\nRank: {rank} | "
            f"Document: {doc_id} | "
            f"Page: {document.get('page_number')} | "
            f"Relevance: {relevance}"
        )

        score_fields = [
            "score",
            "rrf_score",
            "rerank_score",
        ]

        for field in score_fields:
            if field in document:
                print(f"{field}: {document[field]:.6f}")

        print(f"Section: {document.get('section')}")
        print(f"Text: {document['text'][:350]}")

        print("-" * 85)


def main():

    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)

    queries = load_jsonl(QUERIES_PATH)
    qrels_records = load_jsonl(QRELS_PATH)

    queries_by_id = {query["query_id"]: query for query in queries}

    qrels = {}

    for record in qrels_records:
        qrels.setdefault(record["query_id"], {})[record["doc_id"]] = record["relevance"]

    print("Initializing retrieval systems...")

    bm25 = BM25Retriever(documents)
    dense = DenseRetriever(documents)
    reranker = CrossEncoderReranker()

    for query_id in TARGET_QUERY_IDS:

        query_data = queries_by_id[query_id]
        query = query_data["text"]

        relevant_docs = qrels.get(query_id, {})

        print("\n\n")
        print("#" * 100)
        print(f"QUERY ID: {query_id}")
        print(f"LANGUAGE: {query_data['language']}")
        print(f"QUERY: {query}")
        print(f"RELEVANT DOCUMENTS: {relevant_docs}")
        print("#" * 100)

        bm25_results = bm25.search(
            query,
            top_k=CANDIDATE_K,
        )

        dense_results = dense.search(
            query,
            top_k=CANDIDATE_K,
        )

        hybrid_results = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            dense_results=dense_results,
            top_k=CANDIDATE_K,
        )

        reranked_results = reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_k=CANDIDATE_K,
        )

        display_results(
            "BM25 RESULTS",
            bm25_results,
            relevant_docs,
        )

        display_results(
            "DENSE RESULTS",
            dense_results,
            relevant_docs,
        )

        display_results(
            "HYBRID RESULTS",
            hybrid_results,
            relevant_docs,
        )

        display_results(
            "RERANKED RESULTS",
            reranked_results,
            relevant_docs,
        )


if __name__ == "__main__":
    main()
