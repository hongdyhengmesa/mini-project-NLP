# Module Interfaces

**Status:** Draft for team review | **Version:** 1.2 | **Date:** 2026-12-24

Proposed Python contracts (agree before coding):

```python
collect(config) -> list[dict]
prepare(articles, config) -> dict
NGramCounts.fit(sentences, vocabulary) -> NGramCounts
NGramCounts.count(context, word) -> int
NGramCounts.context_count(context) -> int
model.probability(word, context) -> float
model.distribution(context) -> dict[str, float]
perplexity(model, sentences) -> float
generate(model, prompt, max_tokens=50, seed=42) -> str
```

Context is a tuple of at most three mapped tokens; each order uses its suffix. Empty context is unigram. Sentences passed to fit/evaluation are mapped and unpadded. Start markers never appear in prediction vocabulary. Both models must expose normalized probabilities for standard perplexity; any teacher-requested alternative score must be separately labeled. Raise clear errors for invalid parameters or empty evaluation corpus.

## Revision history

2026-12-24 · v1.2 · Aligned signatures with the detailed contracts.
