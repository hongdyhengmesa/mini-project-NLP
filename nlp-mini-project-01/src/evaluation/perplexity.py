"""Log-space perplexity evaluation engine for 4-gram language models.

Rules enforced:
- Sentences are unpadded lists of mapped tokens.
- Each sentence is padded once with (order - 1) BOS tokens on the left and
  1 EOS token on the right.
- Perplexity includes EOS targets and excludes BOS markers.
- Any zero probability yields float('inf').
- Empty evaluation corpus raises ValueError.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

DEFAULT_BOS = "<s>"
DEFAULT_EOS = "</s>"


def perplexity_from_probabilities(probabilities: Sequence[float]) -> float:
    """Compute perplexity exp(-1/N * sum ln(p_i)) directly from a sequence of probs."""
    if not probabilities:
        raise ValueError("Cannot compute perplexity of an empty probability sequence.")
    log_sum = 0.0
    for p in probabilities:
        if not isinstance(p, (int, float)) or math.isnan(p) or p < 0.0:
            raise ValueError(f"Invalid probability value: {p!r}")
        if p == 0.0:
            return float("inf")
        log_sum += math.log(p)
    avg_neg_log = -log_sum / len(probabilities)
    try:
        return math.exp(avg_neg_log)
    except OverflowError:
        return float("inf")


def evaluate_perplexity(
    model: Any,
    sentences: Iterable[Sequence[str]],
) -> dict[str, Any]:
    """Evaluate a language model on unpadded mapped sentences in log space.

    Returns a dictionary containing ``perplexity``, ``target_tokens`` (N),
    ``sentence_count``, ``zero_prob_tokens``, and ``avg_neg_log_prob``.
    """
    order = int(getattr(model, "order", 4))
    bos_token = getattr(model, "bos_token", DEFAULT_BOS)
    eos_token = getattr(model, "eos_token", DEFAULT_EOS)
    pad_len = order - 1
    bos_prefix = [bos_token] * pad_len

    sentence_count = 0
    target_tokens = 0
    zero_prob_tokens = 0
    log_prob_sum = 0.0

    for sent in sentences:
        if not sent:
            continue
        sentence_count += 1
        padded = bos_prefix + list(sent) + [eos_token]
        for idx in range(pad_len, len(padded)):
            ctx = tuple(padded[idx - pad_len : idx])
            target = padded[idx]
            target_tokens += 1
            p = model.probability(target, ctx)
            if p <= 0.0 or not math.isfinite(p):
                zero_prob_tokens += 1
            elif zero_prob_tokens == 0:
                log_prob_sum += math.log(p)

    if target_tokens == 0:
        raise ValueError("Cannot evaluate perplexity on an empty sentence corpus.")

    if zero_prob_tokens > 0:
        return {
            "perplexity": float("inf"),
            "target_tokens": target_tokens,
            "sentence_count": sentence_count,
            "zero_prob_tokens": zero_prob_tokens,
            "avg_neg_log_prob": float("inf"),
        }

    avg_neg_log_prob = -log_prob_sum / target_tokens
    try:
        pp = math.exp(avg_neg_log_prob)
    except OverflowError:
        pp = float("inf")

    return {
        "perplexity": pp,
        "target_tokens": target_tokens,
        "sentence_count": sentence_count,
        "zero_prob_tokens": 0,
        "avg_neg_log_prob": avg_neg_log_prob,
    }


def perplexity(
    model: Any,
    sentences: Iterable[Sequence[str]],
) -> float:
    """Compute held-out perplexity of ``model`` on unpadded mapped ``sentences``."""
    return float(evaluate_perplexity(model, sentences)["perplexity"])
