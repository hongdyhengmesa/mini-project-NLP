# System Overview

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24


```mermaid
flowchart TD
    A["English Wikipedia"] --> B["Text Cleaning and Splitting"]

    B --> T["Training 70%"]
    B --> V["Validation 10%"]
    B --> E["Testing 20%"]

    T --> W["Build Vocabulary"]
    W --> U["Tokenization and UNK Mapping"]

    T --> U
    V --> U
    E --> U

    U --> C["Shared N-gram Counts - Training Only"]

    C --> L1["LM1 - Unsmoothed Backoff"]
    C --> L2["LM2 - Add-k Interpolation"]

    L2 --> X["Hyperparameter Tuning"]
    V --> X
    X --> F["Frozen LM2 Configuration"]

    L1 --> P["Final Perplexity Evaluation"]
    F --> P
    E --> P

    L1 --> G["Text Generation"]
    F --> G

    P --> R["Final Report"]
    G --> R
```

Python modular application; no server required. CLI orchestrates modules. Only training fits vocabulary and counts; validation selects settings; test measures final performance.
