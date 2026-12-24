# Master visual plan

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

``` mermaid
flowchart TD
 A["Wikipedia"] --> B["Clean and split articles"]
 B --> T["Training 70%"]
 B --> V["Validation 10%"]
 B --> E["Testing 20%"]
 T --> W["Fit vocabulary and count N-grams"]
 W --> L1["LM1 backoff"]
 W --> L2["LM2 interpolation"]
 V --> X["Validation with fixed vocabulary"]
 W --> X
 L2 --> X
 X --> F["Freeze settings"]
 E --> P["Test with fixed vocabulary"]
 W --> P
 F --> P
 L1 --> P
 F --> G["Generate text"]
 L1 --> G
 P --> R["Report"]
 G --> R
```

Training alone learns vocabulary and counts. Validation selects settings; test is reserved for final evaluation. Each split is tokenized consistently before mapping. The CLI is the delivery interface. See the remaining plans for contracts and acceptance gates.
