# Implementation roadmap

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

| December | Deliverable and dependency |
|---|---|
| 24 | Sprint Planning, capacity check, interfaces and shared toy corpus. Begin acquisition after agreeing snapshot fields. |
| 25 | Freeze raw corpus → article splits → training vocabulary → mapped splits → shared training counts. |
| 26 | Run LM1, LM2 and perplexity on the same prepared data using a training subset for the smoke check. |
| 27 | Integrate both models and generate from each through the CLI. |
| 28 | Run validation experiments and freeze selected settings. |
| 29 | Evaluate both models on identical test targets and save generated examples. |
| 30 | Complete testing, report, Sprint Review and Retrospective; package after QA and report. |
| 31 | Submit package and retain receipt. Exact cutoff pending. |

Start model and evaluation development on the shared fixture. Real-data acceptance follows the freeze sequence. Check daily capacity on the 24th; start collection and fixture-based module work that day and reduce the proposed corpus size before freeze if necessary.

## Revision history

2026-12-24 · v1.2 · Aligned daily milestones and same-day handoffs.
