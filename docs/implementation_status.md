# Implementation and Verification Status

## Implemented

- UTF-8 JSONL document loading and validation.
- Unicode-safe tokenization for English and Devanagari Nepali.
- Unicode normalization and conservative Romanized Nepali spelling normalization.
- A small manually reviewed Romanized-to-Devanagari query-expansion lexicon for the current traffic-rule pilot; this is not a general transliteration system.
- Lightweight script/lexicon language hints for `en`, `ne`, `ne-Latn`, and `mixed`.
- BM25-style lexical retrieval implemented in Python.
- Multilingual E5 dense retrieval with optional FAISS and NumPy exact-cosine fallback.
- Reciprocal Rank Fusion hybrid retrieval.
- Cross-encoder reranking.
- Precision@K, Recall@K, MRR, and nDCG@K evaluation.
- Evaluation runner comparing BM25, dense, hybrid, and hybrid plus reranking.
- Optional FastAPI health and search endpoints.
- Unit tests, dataset/query/qrels validation scripts, architecture notes, experiment protocol, and data-quality documentation.

## Latest user-reported local verification

The project developer reported the following results from the local Windows environment:

- `python -m pytest -q`: **34 passed, 1 skipped**.
- `python scripts/validate_project_data.py`: passed.
- `python scripts/validate_multilingual_queries.py`: passed.
- `python scripts/validate_qrels.py`: passed.
- Dataset snapshot: 30 documents, 12 query records, 3 underlying intents, and 33 relevance judgments.
- The multilingual E5 embedding model and BGE reranker weights loaded successfully during a local model-backed evaluation.
- The evaluation runner completed all 12 queries and wrote `retrieval_evaluation.csv` and `evaluation_run_metadata.json`.

The evaluation results are reported in the repository README as a pilot run. They should not be interpreted as statistically conclusive because the corpus and relevance pool are small and incomplete.

## Environment-dependent behavior

- FAISS is optional. If it is unavailable, dense retrieval uses exact NumPy cosine similarity.
- Dense retrieval and reranking require downloading pretrained model weights on first use.
- The API requires the optional `api` dependencies.
- Model loading, package installation, and API execution should be rechecked when reproducing the project in a different environment.

## Suggested local verification

From the project root:

```bash
python -m pip install -e ".[dev,api]"
python -m pytest -q
python scripts/validate_project_data.py
python scripts/validate_multilingual_queries.py
python scripts/validate_qrels.py
```

For FAISS acceleration, additionally install:

```bash
python -m pip install -e ".[vector]"
```

Run the interactive CLI with:

```bash
python -m multilingual_retrieval.main
```

Run the model-backed retrieval evaluation with:

```bash
python scripts/evaluate_retrievers.py
```

For the API, install the API extra and start:

```bash
uvicorn multilingual_retrieval.api:create_app --factory --reload
```
