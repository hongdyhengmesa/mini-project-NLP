# Sprint 01 Backlog

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

Proposed sprint selection P01–P09. All tasks await execution. Dependencies apply to completion on real data. After T01, developers can prototype on the shared toy corpus. On Dec 25 sequence T04 → T05 → T06 → T07 → T08. Begin T03 on Dec 24. P01 covers T03; P02 covers T04–T06; P03 covers T07–T08; P04 covers T09–T10; P05 covers T11–T12; P06 covers T14–T15 and T19; P07 covers T13 and T17; P08 covers T18; P09 covers T01–T02, T16 and T20–T22. T20 and T21 estimates are team totals.

| ID | Task | Owner | Hours | Due Dec | Required for completion | Acceptance |
|---|---|---|---:|---:|---|---|
| T01 | Repository and module contracts | HENG | 2 | 24 | None | Shared interfaces and sample fixture documented |
| T02 | Mathematical specification | HENG | 3 | 25 | None | Formulas, boundary conventions and LM1 ambiguity documented |
| T03 | Collect Wikipedia articles | CHANTHA | 4 | 25 | T01 | Revision manifest, checksums and deduplicated raw text |
| T04 | Clean and split corpus | CHANTHA | 3 | 25 | T03 | Disjoint article IDs; 70/10/20 split; fixed seed |
| T05 | Tokenize and build vocabulary | CHANTHA | 4 | 25 | T04 | Training-only vocabulary; UNK observed in training; same mapping for all splits |
| T06 | Export datasets and statistics | CHANTHA | 2 | 25 | T05 | Versioned bundle verified and handed to BUN |
| T07 | Shared 1--4 gram counts | BUN | 4 | 25 | T01,T06 | Fixture counts correct; production counts use frozen training only |
| T08 | MLE probabilities | BUN | 2 | 25 | T07 | Correct denominators; unseen cases handled |
| T09 | LM1 backoff | BUN | 4 | 26 | T08,T02 | Fallback order tested; probability semantics documented |
| T10 | LM1 tests | BUN | 2 | 27 | T09 | Manual examples and edge cases pass |
| T11 | Add-k smoothing | HONG | 3 | 25 | T01 | Positive probabilities; all four orders supported |
| T12 | LM2 interpolation | HONG | 3 | 26 | T07,T11 | Weights validated; distribution sums to one |
| T13 | Experiment runner | HONG | 3 | 27 | T12,T14 | Logs configuration and validation perplexity |
| T14 | Perplexity engine | HAK | 4 | 26 | T01,T06,T09,T12 | Manual perplexity and zero case pass; both models scored on same prepared training sample |
| T15 | Shared text generator | HAK | 4 | 27 | T09,T12 | Both models generate; seed and stopping rules supported |
| T16 | Integrate pipeline | HENG | 4 | 27 | T06,T09,T12,T14,T15 | End-to-end run succeeds |
| T17 | Validation experiments | HONG | 4 | 28 | T13,T16 | Candidate settings recorded; best validation configuration frozen |
| T18 | Final test evaluation | HAK | 3 | 29 | T17 | Identical test targets; valid perplexity for both models |
| T19 | Generated examples | HAK | 2 | 29 | T17,T15 | Same prompts and settings recorded for both models |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | Tests pass; clean environment run documented |
| T21 | Academic report | All | 5 | 30 | T18,T19 | 1--2 pages; actual results, methods and limitations |
| T22 | Release and submission check | HENG | 2 | 30 | T20,T21 | Submission-ready package and instructions |

## Revision history

2026-12-24 · v1.2 · Compiled the central T01–T22 task register from the five individual plans.
