# Language Model Architecture

**Status:** Draft for team review | **Version:** 1.1 | **Date:** 2026-12-24

Shared sparse counters store observed (context, target) pairs for orders 1–4. Context denominators count valid following targets. LM1 uses highest-order nonzero MLE for each candidate, provisionally normalizing scores across vocabulary; teacher confirmation pending. LM2 mixes four add-k distributions. Both expose identical probability and distribution interfaces. Evaluator consumes probabilities; generator samples distribution and stops at EOS or max length. Cache LM1 normalization by context where practical.
