import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "retrieval_evaluation.csv"


def main():

    with RESULTS_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        results = list(csv.DictReader(file))

    print("\nPER-QUERY EVALUATION RESULTS")
    print("=" * 105)

    print(
        f"{'Query ID':<15}"
        f"{'Language':<12}"
        f"{'Method':<22}"
        f"{'Precision@5':<15}"
        f"{'Recall@5':<12}"
        f"{'MRR':<12}"
        f"{'nDCG@5':<12}"
    )

    print("-" * 105)

    for result in results:

        print(
            f"{result['query_id']:<15}"
            f"{result['language']:<12}"
            f"{result['method']:<22}"
            f"{float(result['precision@5']):<15.4f}"
            f"{float(result['recall@5']):<12.4f}"
            f"{float(result['mrr']):<12.4f}"
            f"{float(result['ndcg@5']):<12.4f}"
        )


if __name__ == "__main__":
    main()
