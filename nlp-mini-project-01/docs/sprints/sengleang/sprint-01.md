# Sprint 01 --- BUN Sengleang

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

**Ownership:** Counts and LM1. **Individual estimate:** 12 hours, excluding shared work and meetings.

## Assigned tasks

| ID | Task | Owner | Hours | Due Dec | Required for completion | Acceptance |
|---|---|---|---:|---:|---|---|
| T07 | Shared 1--4 gram counts | BUN | 4 | 25 | T01,T06 | Fixture counts correct; production counts use frozen training only |
| T08 | MLE probabilities | BUN | 2 | 25 | T07 | Correct denominators; unseen cases handled |
| T09 | LM1 backoff | BUN | 4 | 26 | T08,T02 | Fallback order tested; probability semantics documented |
| T10 | LM1 tests | BUN | 2 | 27 | T09 | Manual examples and edge cases pass |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | Tests pass; clean environment run documented |
| T21 | Academic report | All | 5 | 30 | T18,T19 | 1--2 pages; actual results, methods and limitations |

## Implementation, checks and handoff

Consume unpadded mapped training sentences and vocabulary. Build sparse suffix counters, derive MLEs, then implement the provisional LM1 distribution. Compare counts and normalized probabilities with the worked fixture. Hand HONG shared counts and HAK the LM1 interface.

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
