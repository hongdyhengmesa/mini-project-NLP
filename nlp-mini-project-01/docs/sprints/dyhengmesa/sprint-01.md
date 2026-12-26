# Sprint 01 --- HONG Dyhengmesa

**Status:** In Progress (Core LM2 & Experiments Complete) | **Sprint:** 24--30 December 2026 | **Submission:** 31 December 2026 | **Version:** 1.3

**Ownership:** LM2 and experiments. **Individual estimate:** 13 hours, excluding shared work and meetings.

## Assigned tasks

| ID | Task | Owner | Hours | Due Dec | Required for completion | Status | Acceptance |
|---|---|---|---:|---:|---|---|---|
| T11 | Add-k smoothing | HONG | 3 | 25 | T01 | Done | Positive probabilities; all four orders supported (`src/models/interpolation.py`) |
| T12 | LM2 interpolation | HONG | 3 | 26 | T07,T11 | Done | Weights validated; distribution sums to one within `1e-9` (`tests/test_interpolation.py`) |
| T13 | Experiment runner | HONG | 3 | 27 | T12,T14 | Done | Logs configuration and validation perplexity (`src/evaluation/experiments.py`) |
| T17 | Validation experiments | HONG | 4 | 28 | T13,T16 | Done (prototype) | 25 runs recorded (`results/validation_results.csv`); Run R04 frozen; ready to re-run on team frozen split |
| T20 | Reproducibility and QA | All | 5 | 30 | T18,T19 | In Progress | 29/29 tests pass locally; pending final team integration check |
| T21 | Academic report | All | 5 | 30 | T18,T19 | In Progress | 2-page report drafted (`docs/report/final-report.pdf`); ready for team review |

## Implementation, checks and handoff

Use shared counts to compute add-k for each suffix order, then combine the four distributions. Check unseen histories and weight normalization. Use HAK’s evaluator on validation, freeze the winning settings and hand HAK the configuration and run log.

## Daily progress

| Date | Completed | Next | Blockers | Evidence/PR |
|---|---|---|---|---|
| 24 Dec | Reviewed all 43 docs, contracts, math fixtures, and set up `.venv` | Implement T11 add-k smoothing and T12 LM2 interpolation | None | `docs/sprints/dyhengmesa/preparation.md` |
| 25 Dec | Implemented T11/T12 (`InterpolatedLM`), T13 (`run_validation_grid`), and unit tests on shared fixtures | Run full validation grid & verify end-to-end integration | None | `src/models/interpolation.py`, `src/evaluation/experiments.py`, `tests/test_interpolation.py` |
| 26 Dec | Completed 25-config validation prototype (`R04`: `k=0.01`, `lambda_D`, Val PP `181.36`), built Streamlit demo UI, and prepared clean feature branch `feat/lm2-interpolation-experiments` | Sync with BUN (`T07`) and HAK (`T14`) on team repo and open PR | Pending team freeze of shared corpus/counts on upstream repo | `results/validation_results.csv`, `feat/lm2-interpolation-experiments` |
| 27 Dec | | | | |
| 28 Dec | | | | |
| 29 Dec | | | | |
| 30 Dec | | | | |

## Handoff and done

Peer review, passing tests, documented outputs and integration evidence required. Update task status on the shared board. Attend review and retrospective on 30 Dec.

Review the [preparation checklist](preparation.md) on December 24.

## Revision history

- 2026-12-26 · v1.3 · Updated task statuses and daily progress logs for Dec 24–26.
- 2026-12-24 · v1.2 · Synchronized dates, dependencies, contracts and handoffs with central tasks.
