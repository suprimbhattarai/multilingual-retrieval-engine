import json
import platform
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from multilingual_retrieval.bm25 import BM25Retriever
from multilingual_retrieval.data_loader import (
    TRAFFIC_DOCUMENTS_PATH,
    load_documents,
)
from multilingual_retrieval.dense_retriever import (
    DenseRetriever,
    MODEL_NAME as EMBEDDING_MODEL_NAME,
)
from multilingual_retrieval.evaluation import evaluate_ranking
from multilingual_retrieval.hybrid_retriever import reciprocal_rank_fusion
from multilingual_retrieval.reranker import (
    CrossEncoderReranker,
    MODEL_NAME as RERANKER_MODEL_NAME,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUERIES_PATH = PROJECT_ROOT / "data" / "processed" / "multilingual_queries.jsonl"

QRELS_PATH = PROJECT_ROOT / "data" / "annotations" / "qrels.jsonl"

TOP_K = 5
CANDIDATE_K = 10


def load_jsonl(file_path):
    """Load JSON objects from a JSONL file."""

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {file_path}, line {line_number}"
                ) from error

    return records


def load_queries():
    queries = load_jsonl(QUERIES_PATH)

    seen_ids = set()

    for query in queries:
        required = {"query_id", "language", "text"}

        if not required.issubset(query):
            raise ValueError(f"Query is missing fields: {required - query.keys()}")

        if query["query_id"] in seen_ids:
            raise ValueError(f"Duplicate query ID: {query['query_id']}")

        seen_ids.add(query["query_id"])

    return queries


def load_qrels():
    qrels_records = load_jsonl(QRELS_PATH)

    qrels = defaultdict(dict)

    for record in qrels_records:
        query_id = record["query_id"]
        doc_id = record["doc_id"]
        relevance = record["relevance"]

        if doc_id in qrels[query_id]:
            raise ValueError(f"Duplicate qrel: {query_id}, {doc_id}")

        if type(relevance) is not int or relevance < 0:
            raise ValueError(f"Invalid relevance grade: {relevance}")

        qrels[query_id][doc_id] = relevance

    return dict(qrels)


def evaluate_method(
    method_name,
    query,
    ranked_documents,
    qrels,
):
    """Evaluate one retrieval method for one query."""

    ranked_doc_ids = [document["doc_id"] for document in ranked_documents[:TOP_K]]

    relevance_grades = qrels.get(query["query_id"], {})

    if not any(grade > 0 for grade in relevance_grades.values()):
        raise ValueError(f"No positive relevance judgments for {query['query_id']}")

    metrics = evaluate_ranking(
        ranked_doc_ids=ranked_doc_ids,
        relevance_grades=relevance_grades,
        k=TOP_K,
    )

    return {
        "query_id": query["query_id"],
        "language": query["language"],
        "method": method_name,
        **metrics,
    }


def print_results(results):
    """Print macro-average results for each retrieval method."""

    metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        "mrr",
        f"ndcg@{TOP_K}",
    ]

    methods = sorted({result["method"] for result in results})

    print("\nOVERALL RETRIEVAL RESULTS")
    print("=" * 85)

    print(f"{'Method':<25}" + "".join(f"{metric:<15}" for metric in metric_names))

    print("-" * 85)

    for method in methods:
        method_results = [result for result in results if result["method"] == method]

        values = [
            statistics.mean(result[metric] for result in method_results)
            for metric in metric_names
        ]

        print(f"{method:<25}" + "".join(f"{value:<15.4f}" for value in values))

    print("\nLANGUAGE-WISE RESULTS")
    print("=" * 85)

    languages = sorted({result["language"] for result in results})

    for language in languages:

        print(f"\nLanguage: {language}")
        print("-" * 85)

        for method in methods:

            method_results = [
                result
                for result in results
                if result["method"] == method and result["language"] == language
            ]

            if not method_results:
                continue

            mrr = statistics.mean(result["mrr"] for result in method_results)

            ndcg = statistics.mean(result[f"ndcg@{TOP_K}"] for result in method_results)

            print(f"{method:<25} " f"MRR: {mrr:.4f} | " f"nDCG@{TOP_K}: {ndcg:.4f}")


def save_results(results):
    """Save individual query results to CSV."""

    import csv

    output_path = PROJECT_ROOT / "data" / "processed" / "retrieval_evaluation.csv"

    if not results:
        return

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nDetailed results saved to: {output_path}")

    metadata = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "document_count": len(load_documents(TRAFFIC_DOCUMENTS_PATH)),
        "query_count": len(load_queries()),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rrf_constant": 60,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "methods": ["BM25", "Dense", "Hybrid", "Hybrid+Reranker"],
    }
    metadata_path = PROJECT_ROOT / "data" / "processed" / "evaluation_run_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Run metadata saved to: {metadata_path}")


def main():

    print("Loading documents, queries, and relevance judgments...")

    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)
    queries = load_queries()
    qrels = load_qrels()

    document_ids = {doc["doc_id"] for doc in documents}
    query_ids = {query["query_id"] for query in queries}

    if not set(qrels).issubset(query_ids):
        raise ValueError("Qrels contain unknown query IDs.")

    for query_id, judgments in qrels.items():
        unknown_docs = set(judgments) - document_ids

        if unknown_docs:
            raise ValueError(
                f"Qrels for {query_id} contain unknown documents: " f"{unknown_docs}"
            )

    for query in queries:
        if not any(grade > 0 for grade in qrels.get(query["query_id"], {}).values()):
            raise ValueError(f"Query has no positive judgments: {query['query_id']}")

    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(queries)}")
    print(f"Queries with qrels: {len(qrels)}")

    print("\nInitializing retrieval models...")

    bm25 = BM25Retriever(documents)
    dense = DenseRetriever(documents)
    reranker = CrossEncoderReranker()

    all_results = []

    print("\nStarting evaluation...")

    for index, query_data in enumerate(queries, start=1):

        query = query_data["text"]
        query_id = query_data["query_id"]

        print(f"\n[{index}/{len(queries)}] " f"Evaluating {query_id}")

        # E1: BM25
        bm25_results = bm25.search(
            query,
            top_k=TOP_K,
        )

        # E2: Dense retrieval
        dense_results = dense.search(
            query,
            top_k=TOP_K,
        )

        # Retrieve a larger candidate set for hybrid retrieval.
        candidate_k = min(len(documents), CANDIDATE_K)

        bm25_candidates = bm25.search(
            query,
            top_k=candidate_k,
        )

        dense_candidates = dense.search(
            query,
            top_k=candidate_k,
        )

        # E3: Hybrid retrieval
        hybrid_results = reciprocal_rank_fusion(
            bm25_results=bm25_candidates,
            dense_results=dense_candidates,
            top_k=TOP_K,
        )

        # E4: Hybrid retrieval + reranking
        hybrid_candidates = reciprocal_rank_fusion(
            bm25_results=bm25_candidates,
            dense_results=dense_candidates,
            top_k=candidate_k,
        )

        reranked_results = reranker.rerank(
            query=query,
            documents=hybrid_candidates,
            top_k=TOP_K,
        )

        experiments = {
            "BM25": bm25_results,
            "Dense": dense_results,
            "Hybrid": hybrid_results,
            "Hybrid+Reranker": reranked_results,
        }

        for method_name, ranked_documents in experiments.items():

            result = evaluate_method(
                method_name=method_name,
                query=query_data,
                ranked_documents=ranked_documents,
                qrels=qrels,
            )

            all_results.append(result)

    print_results(all_results)
    save_results(all_results)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
