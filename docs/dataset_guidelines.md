
# Dataset Collection Guidelines

## 1. Project Objective

Build a multilingual document collection for evaluating cross-lingual information retrieval across English, Nepali Unicode, Romanized Nepali, and Nepali-English code-switched queries.

## 2. Initial Domain

General knowledge and educational content.

## 3. Language Coverage

- en: English
- ne: Nepali Unicode (Devanagari)
- ne-Latn: Romanized Nepali
- mixed: Nepali-English code-switched text

## 4. Document Requirements

- Each document must have a unique document ID.
- Documents must contain meaningful information.
- Original source information must be recorded.
- Text must be stored without losing Unicode characters.
- Duplicate documents must be identified.
- Documents must not be generated merely to inflate dataset size.

## 5. Source Requirements

- Prefer legitimate, publicly accessible sources.
- Record source URLs and collection dates.
- Respect source licensing and usage restrictions.
- Preserve attribution and provenance.

## 6. Evaluation Principles

- Keep evaluation documents separate from development data.
- Create relevance judgments for each evaluation query.
- Include cross-lingual query-document pairs.
- Never use test relevance judgments to tune the retrieval system.
