# Multilingual NLP & Cross-Lingual Semantic Retrieval Engine

A research-oriented retrieval prototype for exploring cross-lingual information retrieval across English, Nepali written in Devanagari, Romanized Nepali, and Nepali-English code-switched queries.

The system retrieves relevant Nepali traffic-rule documents even when a query is expressed in a different language or script. It compares lexical retrieval, multilingual dense retrieval, hybrid ranking, and cross-encoder reranking.

> **Project status:** Working pilot implementation. The code, API, tests, data validation, and model-backed evaluation have been exercised locally. The current dataset is small and is not a general-purpose multilingual benchmark.

## 1. Problem

Traditional keyword search can miss relevant documents when a query and document use different languages, scripts, or wording. For example, a user may ask:

- English: `What are the responsibilities of a vehicle driver?`
- Nepali Unicode: `सवारी चालकका कर्तव्यहरू के के हुन्?`
- Romanized Nepali: `sawari chalak ko kartabya ke ho?`
- Code-switched: `sawari driver ko responsibilities ke ho?`

The project investigates how lexical and multilingual semantic retrieval methods behave on these query forms when searching a Nepali-language document collection.

## 2. Implemented capabilities

- UTF-8 JSONL document loading and validation.
- Unicode normalization, case folding, whitespace cleanup, and Unicode-aware tokenization.
- Lightweight language/script hints for `en`, `ne`, `ne-Latn`, and `mixed`.
- Conservative, manually reviewed Romanized-Nepali spelling normalization and a small query-expansion lexicon.
- BM25-style lexical retrieval implemented in Python.
- Dense retrieval using `intfloat/multilingual-e5-small`.
- FAISS inner-product search when FAISS is installed, with exact NumPy cosine-similarity fallback.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking using `BAAI/bge-reranker-v2-m3`.
- Evaluation using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and nDCG@K.
- Optional FastAPI health and search endpoints.
- Unit tests and data/query/qrels validation scripts.

### Retrieval pipeline

```text
User query
   |
   v
Unicode cleanup and query preprocessing
   |
   +----------------------+----------------------+
   |                                             |
   v                                             v
BM25 lexical retrieval                 Multilingual E5 embeddings
   |                                             |
   +----------------------+----------------------+
                          |
                          v
              Reciprocal Rank Fusion
                          |
                          v
                Candidate documents
                          |
                          v
              Cross-encoder reranking
                          |
                          v
                 Ranked search results
```

The API can also request BM25, dense, or hybrid retrieval without using the reranker.

## 3. Technology

| Area | Technology |
|---|---|
| Language | Python |
| Dense embeddings | Sentence Transformers, `intfloat/multilingual-e5-small` |
| Reranking | `BAAI/bge-reranker-v2-m3` |
| Lexical retrieval | Custom BM25-style implementation |
| Vector search | FAISS when installed; NumPy fallback |
| Hybrid fusion | Reciprocal Rank Fusion |
| API | FastAPI, Pydantic |
| Testing | Pytest |
| Data format | UTF-8 JSONL, CSV |
| Packaging | `pyproject.toml` |

The embedding and reranker models are used for inference. This project does not fine-tune or train these pretrained models.

## 4. Repository structure

```text
.
├── data/
│   ├── raw/
│   │   └── sources/                 # Source PDFs
│   ├── processed/
│   │   ├── selected_documents.jsonl
│   │   ├── multilingual_queries.jsonl
│   │   ├── retrieval_evaluation.csv
│   │   └── evaluation_run_metadata.json
│   └── annotations/
│       └── qrels.jsonl              # Relevance judgments
├── docs/
│   ├── architecture.md
│   ├── api_usage.md
│   ├── dataset_guidelines.md
│   ├── data_quality_and_limitations.md
│   └── experiment_protocol.md
├── scripts/
│   ├── evaluate_retrievers.py
│   ├── validate_project_data.py
│   ├── validate_multilingual_queries.py
│   └── validate_qrels.py
├── src/
│   └── multilingual_retrieval/
│       ├── api.py
│       ├── bm25.py
│       ├── data_loader.py
│       ├── dense_retriever.py
│       ├── evaluation.py
│       ├── hybrid_retriever.py
│       ├── language.py
│       ├── preprocessing.py
│       ├── reranker.py
│       └── main.py
├── tests/
├── pyproject.toml
└── README.md
```

## 5. Dataset

The current pilot contains:

| Item | Count |
|---|---:|
| Selected Nepali document records | 30 |
| Query records | 12 |
| Underlying information needs/intents | 3 |
| Query language forms | 4 |
| Relevance judgments | 33 |

There are three query formulations for each of four language categories: English (`en`), Nepali Unicode (`ne`), Romanized Nepali (`ne-Latn`), and code-switched (`mixed`). The 12 queries represent only three underlying intents; they are not 12 independent information needs.

The selected documents were extracted from the supplied vehicle and traffic management PDF. The current document collection is Nepali-language content. The pilot therefore tests cross-lingual queries against Nepali documents; it is not a balanced multilingual document corpus.

Relevance judgments use graded labels:

- `2`: highly relevant / directly answers the information need.
- `1`: partially relevant.
- `0`: judged non-relevant.

Unjudged query-document pairs are unknown, not confirmed negatives.

### Data and licensing caution

The repository includes source material and extracted text for development. Before redistributing the source PDF, extracted content, or dataset, independently verify the source's copyright, license, and redistribution conditions. The project notes also identify unresolved provenance metadata and text-extraction/OCR issues. See `docs/dataset_sources.md`, `docs/source_evaluation.md` (if present), and `docs/data_quality_and_limitations.md`.

## 6. Evaluation

The latest local evaluation run supplied with this project used:

- Embedding model: `intfloat/multilingual-e5-small`
- Reranker: `BAAI/bge-reranker-v2-m3`
- Evaluation cutoff: `K = 5`
- Hybrid candidate pool: up to 10 results from each first-stage retriever
- RRF constant: 60

### Overall results

| Method | Precision@5 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.2000 | 0.3875 | 0.5208 | 0.4481 |
| Dense | 0.2833 | 0.6208 | 0.6042 | 0.5585 |
| Hybrid | **0.3333** | **0.7208** | 0.8403 | **0.7154** |
| Hybrid + Reranker | 0.3167 | 0.6792 | **0.8750** | 0.7114 |

### MRR and nDCG@5 by query language

| Query language | Method | MRR | nDCG@5 |
|---|---|---:|---:|
| English | BM25 | 0.1667 | 0.1083 |
| English | Dense | 0.6111 | 0.6319 |
| English | Hybrid | 0.7778 | 0.6953 |
| English | Hybrid + Reranker | 1.0000 | 0.7975 |
| Code-switched | BM25 | 0.1667 | 0.1083 |
| Code-switched | Dense | 0.5278 | 0.5863 |
| Code-switched | Hybrid | 0.7500 | 0.6721 |
| Code-switched | Hybrid + Reranker | 1.0000 | 0.8384 |
| Nepali Unicode | BM25 | 0.7500 | 0.7406 |
| Nepali Unicode | Dense | 0.6111 | 0.5439 |
| Nepali Unicode | Hybrid | 0.8333 | 0.7482 |
| Nepali Unicode | Hybrid + Reranker | 0.8333 | 0.7362 |
| Romanized Nepali | BM25 | 1.0000 | 0.8349 |
| Romanized Nepali | Dense | 0.6667 | 0.4720 |
| Romanized Nepali | Hybrid | 1.0000 | 0.7458 |
| Romanized Nepali | Hybrid + Reranker | 0.6667 | 0.4736 |

### Interpretation

In this pilot run, hybrid retrieval has the highest overall Precision@5, Recall@5, and nDCG@5. Hybrid plus reranking has the highest overall MRR, but does not improve nDCG@5 over hybrid retrieval. The reranker does not improve every language group; Romanized Nepali is a notable case where reranking performs worse than the first-stage hybrid ranking.

These results are observations from this particular pilot run, not evidence of statistically significant or general performance improvements.

## 7. Limitations and research cautions

- The collection has only 30 documents and 12 query strings covering three underlying intents.
- All selected documents are Nepali-language records; the collection is not balanced across document languages.
- The 33 relevance judgments do not cover every query-document pair. Metrics may be affected by incomplete judgments.
- There is no held-out test split by information need. The current results should be treated as pilot diagnostics, not a generalization benchmark.
- Some extracted Nepali text contains likely legacy-font or OCR errors. Original extracted text should be preserved and corrections checked against the source.
- Romanized Nepali handling is a small manually reviewed normalization and expansion lexicon, not a general transliteration system.
- Source URL, collection date, and license metadata need further verification before redistribution or publication.
- The observed results do not isolate the causal effect of Romanized Nepali normalization. A controlled ablation would be needed for that claim.

See the `docs/` directory for the collection guidelines, experiment protocol, architecture, and data-quality notes.

## 8. Setup

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
```

Activate the environment.

Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the package and development/API dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,api]"
```

The first dense retrieval or reranking run downloads pretrained model weights from Hugging Face. Internet access is required for the initial download. A Hugging Face token is optional; unauthenticated downloads may have lower rate limits.

### Optional FAISS backend

FAISS is optional. Without it, dense retrieval uses exact NumPy cosine similarity, which is suitable for this small pilot collection.

```bash
python -m pip install -e ".[vector]"
```

## 9. Run the project

### Interactive retrieval CLI

```bash
python -m multilingual_retrieval.main
```

Enter a query in English, Nepali Unicode, Romanized Nepali, or a code-switched form. Type `exit` to stop.

The interactive CLI initializes the embedding and reranker models, so the first run may take time while model weights are downloaded.

### Run evaluation

```bash
python scripts/evaluate_retrievers.py
```

The script compares BM25, dense, hybrid, and hybrid-plus-reranker retrieval. It writes detailed per-query results to:

- `data/processed/retrieval_evaluation.csv`
- `data/processed/evaluation_run_metadata.json`

### Validate tests and data

```bash
python -m pytest -q
python scripts/validate_project_data.py
python scripts/validate_multilingual_queries.py
python scripts/validate_qrels.py
```

### Run the API

Install the API extra if it was not installed already:

```bash
python -m pip install -e ".[api]"
```

Start the server:

```bash
uvicorn multilingual_retrieval.api:create_app --factory --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

Endpoints:

- `GET /health`
- `POST /search`

Example request:

```json
{
  "query": "sawari chalak ko niyam ke ho?",
  "top_k": 5,
  "method": "hybrid"
}
```

Supported methods: `bm25`, `dense`, `hybrid`, and `hybrid_rerank`. The default is `bm25`, which does not require model downloads. Dense and reranked methods load their models when first requested.

More details: `docs/api_usage.md`.

## 10. Verification snapshot

The latest verification output reported by the project developer:

```text
34 passed, 1 skipped
PILOT DATA VALIDATION PASSED
Total queries: 12
Total documents: 30
Relevance judgments: 33
Query validation successful
QRELS VALIDATION SUCCESSFUL
```

One test is skipped by the test suite. The results above describe the reported local environment and should be rerun when reproducing the project on another machine.

## 11. Future work

1. Verify source provenance, licensing, and redistribution rights.
2. Review OCR/extracted Nepali text against authoritative source pages.
3. Expand the corpus with independently sourced documents in all target language categories.
4. Add more distinct information needs and independently annotated relevance judgments.
5. Create development and held-out test splits by intent.
6. Run controlled ablations for Romanized Nepali normalization and query expansion.
7. Analyze errors by language, script, intent, and document quality.
8. Re-evaluate model and retrieval settings on a larger, more complete judgment pool.

## 12. Project objective

This project is intended as a practical engineering and research foundation in multilingual NLP and information retrieval. It demonstrates an end-to-end retrieval pipeline and a reproducible pilot evaluation workflow while making the current dataset and experimental limitations explicit.
