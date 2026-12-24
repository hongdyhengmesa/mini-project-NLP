# Corpus and data design

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

Proposed: 1,000 English Wikipedia articles, seed 42, vocabulary cap 10,000 prediction tokens. Reduce size if runtime is excessive. Record source URLs, article IDs, retrieval date and license attribution. Remove duplicates before seeded article-level split (700/100/200); report actual token ratios.

Raw JSON records: `{"id":"example","title":"Example","url":"...","text":"..."}`. Processed JSON: list of article records with `id` and `sentences` (lists of token lists). Tokenize with NLTK, lowercase, preserve punctuation, no stemming. Fit vocabulary only on training tokens; reserve UNK and end marker, exclude start marker from prediction vocabulary. Ensure rare training words map to UNK. Store unpadded sentences; engine pads consistently. Export vocabulary and split statistics including OOV rates. Verify disjoint IDs and deterministic output.
