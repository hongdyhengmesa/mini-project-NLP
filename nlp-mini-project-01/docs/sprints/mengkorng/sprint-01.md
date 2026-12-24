# Sprint 01 --- CHANTHA Mengkorng

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

**Ownership:** Corpus and preprocessing. **Individual estimate:** 13 hours, excluding shared work and meetings.

## Assigned tasks

| ID | Task | Owner | Hours | Due Dec | Required for completion | Acceptance |
|---|---|---|---:|---:|---|---|
| T03 | Collect Wikipedia articles | CHANTHA | 4 | 25 | T01 | Revision manifest, checksums and deduplicated raw text |
| T04 | Clean and split corpus | CHANTHA | 3 | 25 | T03 | Disjoint article IDs; 70/10/20 split; fixed seed |
| T05 | Tokenize and build vocabulary | CHANTHA | 4 | 25 | T04 | Training-only vocabulary; UNK observed in training; same mapping for all splits |
| T06 | Export datasets and statistics | CHANTHA | 2 | 25 | T05 | Versioned bundle verified and handed to BUN |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | Tests pass; clean environment run documented |
| T21 | Academic report | All | 5 | 30 | T18,T19 | 1--2 pages; actual results, methods and limitations |

## Implementation, checks and handoff

Turn dump pages into a revision manifest and saved text, then split, tokenize, fit the vocabulary and export mapped sentences. Check checksums, disjoint IDs and positive training UNK count. Hand BUN the frozen training split and vocabulary, and HAK the evaluation split paths.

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
