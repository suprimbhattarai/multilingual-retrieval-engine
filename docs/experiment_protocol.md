# Retrieval Experiment Protocol

## Systems to compare

1. BM25 lexical retrieval.
2. Dense retrieval using `intfloat/multilingual-e5-small` and FAISS inner product over normalized embeddings.
3. Hybrid retrieval using Reciprocal Rank Fusion (RRF) over BM25 and dense candidate rankings.
4. Hybrid retrieval followed by `BAAI/bge-reranker-v2-m3` cross-encoder reranking.

## Current default settings

- Evaluation cutoff: `K = 5`.
- Hybrid candidate pool: up to 10 documents from each first-stage retriever.
- RRF constant: 60.
- Document embedding input prefix: `passage: `.
- Query embedding input prefix: `query: `.

## Metrics

The evaluator reports Precision@5, Recall@5, MRR, and nDCG@5. Results are macro-averaged
across queries overall and grouped by query language. Per-query results are written to
`data/processed/retrieval_evaluation.csv`.

## Reproducibility and interpretation

The evaluation script loads the same document collection, queries, and qrels for every method.
The first-stage candidate pool is shared by hybrid and reranked hybrid methods. Model names and
retrieval settings are constants in the source code.

The current pilot is too small and has incomplete judgments. Do not claim statistically robust
improvements or broad cross-lingual conclusions from these results. Record model/library versions,
corpus revisions, query/qrel revisions, and hardware when producing a research report.

Romanized Nepali lexical expansion uses a small manually reviewed vocabulary in
`preprocessing.py`. It includes spellings aligned to the current extracted traffic-rule corpus,
including OCR variants. It is not a general transliteration system. Evaluate it as an explicit
ablation before making claims about its effect.
