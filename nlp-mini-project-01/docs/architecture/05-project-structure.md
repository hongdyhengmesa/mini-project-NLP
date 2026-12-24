# Project Structure

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

```text
configs/config.json
data/raw/
data/processed/{train,validation,test}.json
data/vocabulary.json
src/data/{collector,preprocessing}.py
src/models/{ngram,backoff,interpolation}.py
src/evaluation/{perplexity,experiments}.py
src/generation/generator.py
tests/
results/{corpus_statistics.json,validation_results.csv,test_results.json,generated_samples.txt}
notebooks/demonstration.ipynb
docs/
main.py
requirements.txt
README.md
```
Proposed CLI subcommands: prepare, train, tune, evaluate, generate. These are design targets, not verified existing commands. Keep generated large datasets out of Git; provide retrieval instructions and source manifest.
