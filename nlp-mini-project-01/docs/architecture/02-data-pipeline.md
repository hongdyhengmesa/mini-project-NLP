# Data Pipeline

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

1. Acquire articles and record IDs, titles, URLs and retrieval date.
2. Clean markup and deduplicate before splitting by article with seed 42.
3. Split 70/10/20; record actual article and token counts.
4. Segment sentences and tokenize with NLTK; lowercase consistently, preserve useful punctuation.
5. Fit capped vocabulary on training only; reserve `<UNK>` and `</s>`; ensure some training words map to UNK (e.g. exclude rare words).
6. Apply frozen mapping to every split. Add three `<s>` context markers and one `</s>` target per sentence.
7. Save JSON datasets and vocabulary; record source and preprocessing configuration.

Proposed JSON: array of article objects with `id`, `title`, `source_url`, `sentences` (arrays of mapped tokens without padding). Padding is performed once by the shared engine/evaluator. Vocabulary JSON contains prediction tokens only.

Use the [snapshot procedure and manifest contract](../plan-in-detail/03-corpus-and-data-design.md) for T03–T06. Store unpadded mapped sentences; count or score BOS/EOS exactly once when consuming them.

## Revision history

2026-12-24 · v1.2 · Linked acquisition and freeze criteria.
