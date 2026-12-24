# Mathematical Test Cases

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

Toy corpus (already mapped): `i am sam`, `sam i am`, `sam i like`, `sam i do like`, `do i like sam`. Add boundaries as specified. Prediction vocabulary: i, am, sam, like, do, EOS (six tokens; toy fixture does not test UNK).

| Test | Expected |
|---|---|
| Count sam | 5 |
| Count sam i | 3 |
| Count i am | 2 |
| MLE i given sam | 3/5 |
| MLE am given i | 2/5 |
| Add-one i given sam | (3+1)/(5+6)=4/11 |
| Add-one unseen context | 1/6 per token |
| Normalized LM1 and LM2 | Sum 1 within 1e-9 |
| Perplexity for probabilities 0.5, 0.25 | sqrt(8) ≈ 2.828427 |
| Perplexity with zero | Infinity |

Additional fixture with rare words must verify training UNK mapping and nonzero UNK count. Verify no start marker targets and no cross-sentence n-grams. These are expected values, not executed test results.
