# System Overview

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

```mermaid
flowchart TD
 A["Frozen Wikipedia articles"] --> S["Deduplicate and split by article"]
 S --> T["Tokenize training (70%)"]
 S --> V["Tokenize validation (10%)"]
 S --> E["Tokenize test (20%)"]
 T --> W["Fit vocabulary"]
 T --> M["Map training"]
 W --> M
 M --> C["Shared training counts for orders 1 to 4"]
 C --> B["LM1 unsmoothed backoff"]
 C --> I["LM2 add-k interpolation"]
 V --> X["Map validation"]
 W --> X
 X --> H["Select k and weights by validation perplexity"]
 I --> H
 H --> F["Freeze selected LM2"]
 E --> Y["Map test"]
 W --> Y
 Y --> P["Final test perplexity"]
 F --> P
 B --> P
 F --> G["Generate from each model"]
 B --> G
 G --> R["Report"]
 P --> R
```

Python modular application; no server required. CLI orchestrates modules. Only training fits vocabulary and counts; validation selects settings; test measures final performance.

## Revision history

2026-12-24 · v1.2 · Separated the three data paths and the validation decision.
