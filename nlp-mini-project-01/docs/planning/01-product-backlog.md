# Product Backlog

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

| ID | Item | Proposed owner | Acceptance criteria |
|---|---|---|---|
| P01 | Corpus acquisition | CHANTHA | Source manifest and deduplicated articles |
| P02 | Preprocessing | CHANTHA | Disjoint splits, fixed vocabulary and tokenized sentences |
| P03 | Shared counts | BUN | Hand-calculated counts and MLE tests pass |
| P04 | LM1 | BUN | Fallback tests and documented provisional normalization pending instructor confirmation |
| P05 | LM2 | HONG | Add-k and interpolation tests; distribution sums to one |
| P06 | Generator and evaluator | HAK | Both generators run; perplexity matches hand calculation |
| P07 | Validation tuning | HONG + HAK | CSV of actual runs and frozen best config |
| P08 | Final evaluation | HAK | Identical test tokens and both perplexities recorded |
| P09 | Integration and report | All | Clean run, README, 1–2 page report |
| P10 | Optional charts/UI | Available developer | Only after P01–P09 |

P01–P09 mandatory; P10 optional. All initially unverified. PO orders items; developers estimate during planning.

## Revision history

2026-12-24 · v1.2 · Clarified P04 acceptance.
