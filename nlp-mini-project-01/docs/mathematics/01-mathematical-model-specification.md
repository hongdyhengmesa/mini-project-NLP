# Mathematical Model Specification

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

## MLE
$P(w|h)=C(h,w)/C(h)$ for observed context; unigram denominator is total prediction targets. For unseen context, back off rather than divide by zero.

## LM1
For each candidate w, choose the longest suffix h with positive count C(h,w); score s(w|h) is its unsmoothed MLE. Provisional normalized backoff: $P(w|h)=s(w|h)/\sum_{v\in V}s(v|h)$. No additive smoothing. Raw scores need not sum to one and cannot be treated as standard probabilities. Confirm teacher's expected convention; document any change.

## LM2
$P_k(w|h)=(C(h,w)+k)/(C(h)+k|V|)$, k > 0. For unseen context this equals 1/|V|. Combine orders: $P(w|h)=\sum_{j=1}^4\lambda_j P_{j,k}(w|h_j)$, nonnegative weights summing to 1.

## Perplexity
$PP=\exp(-\sum_i\ln P(w_i|h_i)/N)$. Include EOS, exclude start markers. Zero probability implies infinite perplexity; empty evaluation is invalid. Use same tokens for both models.

## Generation
Map prompt using training vocabulary, take last three tokens, pad short context, sample from normalized distribution, update context, stop at EOS or maximum length.
