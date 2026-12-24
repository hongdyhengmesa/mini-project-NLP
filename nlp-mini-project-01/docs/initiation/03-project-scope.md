# Scope Statement

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

## Mandatory
Corpus, preprocessing, shared counts, LM1, LM2, validation tuning, test evaluation, both generators, report and runnable source.

## Optional
Charts, notebook polish and Streamlit only after mandatory work passes.

## Excluded
Neural networks, BPE, stemming, lemmatization, stop-word removal, databases and cloud deployment.

## Proposed defaults
1,000 articles (reduce if runtime requires), 10,000 prediction tokens, seed 42, NLTK, max 50 generated tokens. Report actual article and token ratios. These are not teacher-mandated settings.
