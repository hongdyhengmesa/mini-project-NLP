# Sprint 01 --- HONG Dyhengmesa

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

**Ownership:** LM2 and experiments. **Individual estimate:** 13 hours, excluding shared work and meetings.

## Assigned tasks

| ID | Task | Owner | Hours | Due Dec | Required for completion | Acceptance |
|---|---|---|---:|---:|---|---|
| T11 | Add-k smoothing | HONG | 3 | 25 | T01 | Positive probabilities; all four orders supported |
| T12 | LM2 interpolation | HONG | 3 | 26 | T07,T11 | Weights validated; distribution sums to one |
| T13 | Experiment runner | HONG | 3 | 27 | T12,T14 | Logs configuration and validation perplexity |
| T17 | Validation experiments | HONG | 4 | 28 | T13,T16 | Candidate settings recorded; best validation configuration frozen |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | Tests pass; clean environment run documented |
| T21 | Academic report | All | 5 | 30 | T18,T19 | 1--2 pages; actual results, methods and limitations |

## Implementation, checks and handoff

Use shared counts to compute add-k for each suffix order, then combine the four distributions. Check unseen histories and weight normalization. Use HAK’s evaluator on validation, freeze the winning settings and hand HAK the configuration and run log.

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
