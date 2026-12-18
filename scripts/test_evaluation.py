from multilingual_retrieval.evaluation import evaluate_ranking

relevance_grades = {
    "doc_A": 2,
    "doc_B": 1,
    "doc_C": 0,
}

ranked_doc_ids = [
    "doc_C",
    "doc_B",
    "doc_A",
]

results = evaluate_ranking(
    ranked_doc_ids=ranked_doc_ids,
    relevance_grades=relevance_grades,
    k=3,
)

print("\nEvaluation Results")
print("=" * 40)

for metric, score in results.items():
    print(f"{metric}: {score:.4f}")
