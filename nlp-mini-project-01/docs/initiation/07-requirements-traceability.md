# Academic Requirements Traceability

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

Planned evidence for the assignment. Record actual results and review links during execution.

| ID | Requirement | Product item | Sprint tasks | Responsible | Acceptance and evidence |
|---|---|---|---|---|---|
| R01 | Collect English Wikipedia and retain source metadata | P01 | T03 | CHANTHA | Manifest references saved revisions and matching raw checksums |
| R02 | Split articles 70/10/20 before fitting vocabulary; no overlap | P02 | T04 | CHANTHA | Disjoint IDs and expected article counts |
| R03 | Tokenize and map excluded words to `<UNK>` using training-only vocabulary | P02 | T05,T06 | CHANTHA | Held-out-only word maps to UNK; positive training UNK count |
| R04 | Count 1–4 grams and valid prediction contexts | P03 | T07,T08 | BUN | Hand-counted fixture matches orders 1–4 and valid denominators |
| R05 | Implement unsmoothed backoff LM1 | P04 | T09,T10 | BUN | Worked fallback example matches documented convention |
| R06 | Implement add-k and four-order interpolation LM2 | P05 | T11,T12 | HONG | Four add-k terms and normalized mixture match fixture |
| R07 | Tune k and lambda on validation only | P07 | T13,T17 | HONG with HAK | Validation CSV and frozen winning k and weights |
| R08 | Evaluate both models on identical test tokens using perplexity | P08 | T14,T18 | HAK | Manual perplexity check and paired final test metrics |
| R09 | Generate text from both models | P06 | T15,T19 | HAK | Seeded prompt examples from both models and stopping checks |
| R10 | Write 1–2 page report with actual results | P09 | T21,T22 | All; HENG packages | Reviewed 1–2 page report with measured results |

## Revision history

2026-12-24 · v1.2 · Mapped every requirement to owners, tasks and observable evidence.
