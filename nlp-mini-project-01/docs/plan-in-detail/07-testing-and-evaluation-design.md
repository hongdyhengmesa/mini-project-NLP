# Testing and evaluation design

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

  -----------------------------------------------------------------------------------------------------------
  Test                                Expected
  ----------------------------------- -----------------------------------------------------------------------
  Split                               Disjoint article IDs, reproducible 70/10/20

  Vocabulary                          Training only, UNK observed

  Counts                              Fixture matches hand counts; no cross-sentence grams

  LM1                                 Correct fallback and normalized distribution under provisional policy

  LM2                                 Positive probabilities and sum near one

  Perplexity                          Log-space matches manual example; zero gives infinity

  Generator                           Both models, EOS/max length, deterministic seed

  Integration                         Clean environment runs full pipeline
  -----------------------------------------------------------------------------------------------------------

Fixture: sentences `a b`, `a c`. P(b\|a)=1/2; with prediction vocabulary a,b,c,EOS and k=1, P(b\|a)=2/6. Two target probabilities 0.5 and 0.25 yield perplexity sqrt(8). Tune five k values (0.01,0.05,0.1,0.5,1) against five lambda vectors: equal, (0.1,0.2,0.3,0.4), (0.05,0.1,0.25,0.6), reverse emphasis (0.4,0.3,0.2,0.1), (0.15,0.35,0.35,0.15). Order unigram to 4-gram. Freeze lowest validation perplexity, then evaluate identical test targets. Save actual results only.
