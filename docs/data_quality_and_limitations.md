# Pilot Dataset Quality and Limitations

## Current collection snapshot

The current project snapshot contains:

- 30 selected document records extracted from `vehicle_and_traffic_management.pdf`.
- 12 query records: three underlying intents, each represented in English, Nepali Unicode,
  Romanized Nepali, and code-switched Nepali-English.
- 33 relevance judgments with grades 0, 1, or 2.
- Four query-language labels, with three query records per label.

The selected document records are all labeled `ne`. The current corpus therefore does
not provide a balanced multilingual document collection. It is suitable for a small
pilot of cross-lingual query-to-Nepali-document retrieval, not a general multilingual
benchmark.

## Known extraction concerns

A quick text inspection found 18 Unicode private-use characters across the selected text.
There are no Unicode replacement characters in the current 30 records, but several
extracted words show likely legacy-font/OCR mapping errors. These are not silently
rewritten because the authoritative source text must be checked before corrections are made.

The source filename is retained in each document, but individual document records do not
yet contain a source URL, collection date, or license field. `docs/source_evaluation.md`
remains pending and must be completed before redistribution or research publication.

## Query and relevance-judgment limitations

The 12 queries are four language renderings of only three intents. Each rendering currently
shares the same relevance judgments as the other language renderings of its intent. This
is a useful controlled pilot design, but these are not 12 independent information needs.

The 33 qrels identify selected relevant documents. Not every query-document pair has been
judged. Unjudged documents must not be described as confirmed non-relevant. Metrics calculated
from this pool should be interpreted cautiously because incomplete judgments can affect
Precision@K, Recall@K, and nDCG@K.

The current dataset has no documented train/validation/test split. This is a retrieval-only
pilot; do not report these results as model-training performance or a generalization benchmark.

## Required next data work

1. Verify source provenance and redistribution terms.
2. Review the extracted Nepali text against the original PDF and document corrections.
3. Add independently sourced English, Nepali, Romanized Nepali, and code-switched documents.
4. Expand query intents rather than only adding paraphrases of existing intents.
5. Create and double-check relevance judgments with an annotation guide.
6. Keep development queries separate from a held-out test set by intent, not merely by wording.

## Existing evaluation outputs

The current archive includes `data/processed/retrieval_evaluation.csv` and
`data/processed/evaluation_run_metadata.json`. The metadata records the run timestamp,
Python version, document/query counts, cutoff, candidate pool size, RRF constant, and
model names. It does not capture every dependency version, hardware detail, or source-code
revision. Preserve these outputs as a record of the reported pilot run, and capture those
additional details in future research experiments.
