# Testing and Evaluation Plan

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

## Tests
- Data: disjoint article IDs, 70/10/20 article counts, deterministic split, training-only vocabulary, UNK observed in training.
- Counts: no cross-sentence transitions; exclude start markers from targets; hand-check all orders.
- LM1: observed and unseen candidates, fallback, normalized sum near 1.
- LM2: positive probabilities, unseen context uniform per order, valid weights, sum near 1.
- Perplexity: known toy result; zero probability yields infinity; identical token count for both models.
- Generation: seeded repeatability, prompt OOV, EOS and length limit.
- Integration: clean environment run with documented commands.

## Final evaluation
Freeze vocabulary, counts and selected settings before opening test set. Record N, perplexity, config, corpus version and seed. Do not invent results.
