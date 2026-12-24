# Module design and contracts

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026 | **Version:** 1.2

Proposed Python interfaces; agree before coding.

``` python
# preprocessing
prepare(articles, config) -> dict  # train, validation, test, vocabulary
# ngram
NGramCounts.fit(sentences, vocabulary) -> NGramCounts
# model objects
probability(word, context) -> float
distribution(context) -> dict[str, float]
# evaluation
perplexity(model, sentences) -> float
# generation
generate(model, prompt, max_tokens=50, seed=42) -> str
```

Contexts are tuples of up to three mapped tokens; sentences are unpadded. All models expose the same methods and prediction vocabulary. Probability must be finite in \[0,1\], distribution sum near 1. Unknown prompt words map to UNK. Errors: invalid config raises ValueError; empty evaluation raises ValueError; genuine zero probability yields infinite perplexity. Agree on fixture and signatures in T01; changes require notifying consumers.

## Revision history

2026-12-24 · v1.2 · Aligned shared count and preparation interfaces.
