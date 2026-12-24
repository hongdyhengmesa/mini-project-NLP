# System architecture design

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

  --------------------------------------------------------------------------------------------------
  Layer                   Module                         Responsibility
  ----------------------- ------------------------------ -------------------------------------------
  Acquisition             src/data/collector.py          Fetch articles and metadata

  Processing              src/data/preprocessing.py      Clean, split, tokenize and map vocabulary

  Statistics              src/models/ngram.py            Shared sparse counts and MLE

  Models                  backoff.py, interpolation.py   Next-token probabilities

  Evaluation              src/evaluation/                Perplexity and validation search

  Generation              src/generation/generator.py    Sample next tokens

  Orchestration           main.py                        Run stages and export results
  --------------------------------------------------------------------------------------------------

Dependencies flow from CLI to modules, not between unrelated layers. Models share immutable training counts. Evaluation and generation consume the same probability interface. No server or database required. Integration gate: tiny fixture runs through both models before real data.
