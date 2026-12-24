# Sprint 01 --- HAK Sengkea

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

**Ownership:** Evaluation and generation. **Individual estimate:** 13 hours, excluding shared work and meetings.

## Assigned tasks

| ID | Task | Owner | Hours | Due Dec | Required for completion | Acceptance |
|---|---|---|---:|---:|---|---|
| T14 | Perplexity engine | HAK | 4 | 26 | T01,T06,T09,T12 | Manual perplexity and zero case pass; both models scored on same prepared training sample |
| T15 | Shared text generator | HAK | 4 | 27 | T09,T12 | Both models generate; seed and stopping rules supported |
| T18 | Final test evaluation | HAK | 3 | 29 | T17 | Identical test targets; valid perplexity for both models |
| T19 | Generated examples | HAK | 2 | 29 | T17,T15 | Same prompts and settings recorded for both models |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | Tests pass; clean environment run documented |
| T21 | Academic report | All | 5 | 30 | T18,T19 | 1--2 pages; actual results, methods and limitations |

## Implementation, checks and handoff

Consume mapped sentences and the two model interfaces. Check log-space perplexity on known probabilities, then exercise seeded sampling and EOS stopping. After tuning, hand the team both test metrics, identical target counts and paired generated examples.

Begin on the shared fixture after T01. Complete real-data checks only after the listed dependencies. Shared estimates are team totals.

## Daily progress

  Date     Completed   Next   Blockers   Evidence/PR
  -------- ----------- ------ ---------- -------------
  24 Dec                                 
  25 Dec                                 
  26 Dec                                 
  27 Dec                                 
  28 Dec                                 
  29 Dec                                 
  30 Dec                                 

## Handoff and done

Peer review, passing tests, documented outputs and integration evidence required. Update task status on the shared board. Attend review and retrospective on 30 Dec.

Review the [preparation checklist](preparation.md) on December 24.

## Revision history

2026-12-24 · v1.2 · Synchronized dates, dependencies, contracts and handoffs with central tasks.
