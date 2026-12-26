# Preparation --- HONG Dyhengmesa

**Status:** Completed | **Sprint:** 24--30 December 2026 | **Submission:** 31 December 2026 | **Version:** 1.3

**Ownership:** LM2 and experiments

-   [x] Review add-k, interpolation and validation search; hand-check probability distributions (`P_1(i|sam) = 4/11`, unseen `1/6`, `P_1(b|a) = 2/6`).
-   [x] Set up Python environment (`.venv`, Python 3.15.3, NLTK 3.10.4, pytest 9.2.0, Streamlit 1.69.0) and repository access.
-   [x] Read relevant detailed plans and shared contracts (`04-language-model-design.md`, `05-module-design-and-contracts.md`, `06-experiment-plan.md`).
-   [x] Confirm availability, estimates (13h individual), and dependencies (`T01`, `T07`, `T14`, `T16`).
-   [x] Run shared fixture and verify zero blockers (`pytest tests/test_interpolation.py -v` passing).

Target: 24 December. Evidence: `.venv` verified, hand-checked toy fixtures pass within `1e-12`, and module interfaces implemented in `src/models/interpolation.py` and `src/evaluation/experiments.py`.

## Implementation handoff

Use shared counts (`NGramCounts`) to compute add-k for each suffix order (unigram to 4-gram), then combine the four distributions. Check unseen histories (`1/|V|`) and weight normalization (`sum == 1` within `1e-9`). Use HAK’s `perplexity` evaluator on validation, freeze the winning settings (`R04`: `k=0.01`, `lambdas=[0.4, 0.3, 0.2, 0.1]`, Val PP `181.36`) and hand HAK the frozen configuration (`configs/config.json`) and run log (`results/validation_results.csv`).

Review T11, T12, T13, T17, T20, T21 in the [individual Sprint Backlog](sprint-01.md) for hours, dependencies, target dates and acceptance criteria.

## Revision history

- 2026-12-26 · v1.3 · Marked all preparation items complete with verified environment and fixture evidence.
- 2026-12-24 · v1.2 · Connected preparation to assigned tasks and acceptance evidence.
