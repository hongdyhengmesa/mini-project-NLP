# Requirements Specification

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

| ID | Requirement | Backlog |
|---|---|---|
| R01 | Collect English Wikipedia and retain source metadata | P01 |
| R02 | Split articles 70/10/20 before fitting vocabulary; no overlap | P02 |
| R03 | Tokenize and map excluded words to `<UNK>` using training-only vocabulary | P02 |
| R04 | Count 1–4 grams and valid prediction contexts | P03 |
| R05 | Implement unsmoothed backoff LM1 | P04 |
| R06 | Implement add-k and four-order interpolation LM2 | P05 |
| R07 | Tune k and lambda on validation only | P07 |
| R08 | Evaluate both models on identical test tokens using perplexity | P08 |
| R09 | Generate text from both models | P06 |
| R10 | Write 1–2 page report with actual results | P09 |

## Quality requirements
Reproducible seeds, sparse counts, log-space evaluation, automated tests, clear CLI, source attribution, no test leakage. Verify probability normalization and document LM1 interpretation.
