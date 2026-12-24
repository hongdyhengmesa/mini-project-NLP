# Sprint 01 --- CHANTHA Mengkorng

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

**Ownership:** Corpus and preprocessing. **Individual estimate:** 13 hours, excluding shared work and meetings.

## Assigned tasks

  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  ID        Task                             Owner            Hours      Due Dec Dependencies   Acceptance criteria
  --------- -------------------------------- --------- ------------ ------------ -------------- ---------------------------------------------------------------------------------
  T03       Collect Wikipedia articles       CHANTHA              4           25 None           Source metadata retained; duplicates removed

  T04       Clean and split corpus           CHANTHA              3           25 T03            Disjoint article IDs; 70/10/20 split; fixed seed

  T05       Tokenize and build vocabulary    CHANTHA              4           26 T04            Training-only vocabulary; UNK observed in training; same mapping for all splits

  T06       Export datasets and statistics   CHANTHA              2           26 T05            Valid JSON and documented token counts

  T20       Reproducibility and QA           All                  5           30 T18,T19        Tests pass; clean environment run documented

  T21       Academic report                  All                  5           30 T18,T19        1--2 pages; actual results, methods and limitations
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Shared task estimates are team totals, not per-person allocations.

## Execution checklist

-   [ ] T03 --- Collect Wikipedia articles (due 25 Dec). Verify: Source metadata retained; duplicates removed.
-   [ ] T04 --- Clean and split corpus (due 25 Dec). Verify: Disjoint article IDs; 70/10/20 split; fixed seed.
-   [ ] T05 --- Tokenize and build vocabulary (due 26 Dec). Verify: Training-only vocabulary; UNK observed in training; same mapping for all splits.
-   [ ] T06 --- Export datasets and statistics (due 26 Dec). Verify: Valid JSON and documented token counts.
-   [ ] T20 --- Reproducibility and QA (due 30 Dec). Verify: Tests pass; clean environment run documented.
-   [ ] T21 --- Academic report (due 30 Dec). Verify: 1--2 pages; actual results, methods and limitations.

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
