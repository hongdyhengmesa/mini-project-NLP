# Language model design

**Status:** Proposed for team approval \| **Sprint:** 24--30 December 2026 \| **Submission:** 31 December 2026

For each target token including EOS, use up to three preceding tokens; pad each sentence with three BOS markers. Count all suffix orders 1--4 at each prediction position. Context denominator is sum of continuation counts. Never predict BOS.

MLE: P(w\|h)=C(h,w)/C(h) for observed contexts. LM1: use first positive MLE from longest suffix down to unigram. Raw scores may not sum to one. Ask teacher whether normalization is expected; provisional approach divides scores by their sum over prediction vocabulary, without add-k. Cache normalizers by context. Use the same distribution for generation and perplexity; disclose assumption.

LM2: each order uses (C(h,w)+k)/(C(h)+kV), including unseen contexts. Combine four probabilities with nonnegative weights summing to one; k\>0. Test both against hand calculations. Do not tune using test data.
