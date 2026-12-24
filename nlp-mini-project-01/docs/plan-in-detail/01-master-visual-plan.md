# Master visual plan

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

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

Training alone learns vocabulary and counts. Validation selects settings; test is reserved for final evaluation. Each split is tokenized consistently before mapping. The CLI is the delivery interface. See the remaining plans for contracts and acceptance gates.

## Revision history

2026-12-24 · v1.2 · Separated the three data paths and the validation decision.
