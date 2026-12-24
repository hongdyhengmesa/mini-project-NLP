# Corpus and data design

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

### Proposed snapshot procedure

CHANTHA selects one dated English Wikipedia pages-articles XML dump and records its filename and published dump date. In namespace 0 keep current nonredirect pages with nonempty English Wikipedia article prose after markup removal. Record the extractor version and options. Sort by numeric page ID, keep the first occurrence of each ID and each SHA-256 of cleaned text (Unicode NFC, whitespace collapsed, UTF-8). This detects exact normalized duplicates. Select the first 1,000 eligible unique pages in that order. This simple sample favors older page IDs; disclose that limitation in the report. If capacity requires fewer, choose the target before freezing.

Shuffle the selected IDs in sorted order with an isolated Python random.Random(42), recording the Python version. First floor(0.7N) articles go to training, next floor(0.1N) to validation, remainder to test. At N=1,000 this gives 700/100/200. Articles vary in length; report measured article and token percentages separately.

### Manifest contract and illustrative record

Use one JSON snapshot manifest with corpus_version, dump filename/date, extraction settings, Python and NLTK versions, tokenizer settings/resource digest, split seed, vocabulary policy and articles array. Each article has a unique page ID, title, source URL, revision ID, UTC retrieval timestamp, relative raw-text path, raw-byte SHA-256, normalized-text SHA-256 and split enum (train, validation, test). IDs are decimal strings. Save the extracted prose as UTF-8 before normalization. Include source attribution and license with the snapshot.

Illustrative JSON fragment only. Angle-bracket fields stand for values to capture during collection.

```json
{
  "corpus_version": "<snapshot label>",
  "split_seed": 42,
  "articles": [{
    "article_id": "<page ID>", "title": "<title>",
    "source_url": "https://en.wikipedia.org/w/index.php?oldid=<revision ID>",
    "revision_id": "<revision ID>", "retrieved_at": "<UTC ISO 8601 timestamp>",
    "raw_path": "data/raw/<page ID>.txt", "raw_sha256": "<64 hex characters>",
    "normalized_sha256": "<64 hex characters>", "split": "train"
  }]
}
```

### Tokenization and vocabulary

Segment with NLTK English Punkt, tokenize each sentence with TreebankWordTokenizer, lowercase and retain punctuation. Record installed NLTK version and exact English sentence model resource and checksum before freeze. Keep nonempty sentences. Fit lexical counts on training only. Rank types by descending frequency, breaking ties by Unicode lexical order. Keep frequency ≥2 within 9,998 lexical slots; reserve the other two prediction slots for UNK and EOS. BOS is context only. Escape literal reserved-token spellings before mapping. If nothing maps to UNK, withhold the lowest-ranked training type. Reject an empty training corpus. Record the resulting positive UNK training count. Map every excluded or novel token to UNK on all splits and prompts.

Export mapped, unpadded article sentences. Processed JSON is an array of article records with id, title, source_url and sentences (lists of mapped token lists). Vocabulary JSON lists prediction tokens only. Freeze one bundle containing the manifest, raw text, processed splits, vocabulary and tokenizer configuration. Record SHA-256 for each artifact in a checksum list distributed with the versioned bundle. All five developers verify that same list before use. Any change requires a new version and regeneration of downstream counts and results. Only mapped training sentences enter the shared count engine.

## Revision history

2026-12-24 · v1.2 · Specified selection, snapshot schema, tokenizer and reproducible UNK policy.
