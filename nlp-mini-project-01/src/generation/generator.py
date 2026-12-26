"""Shared statistical text generator for LM1 and LM2.

Behavior:
- Tokenizes and maps the prompt with the model's training vocabulary (OOV -> <UNK>).
- Takes the last (order - 1) prompt tokens and left-pads short contexts with BOS.
- Samples next tokens from the model's probability distribution using an isolated
  random.Random(seed) for deterministic reproducibility.
- Stops when EOS is sampled or when ``max_tokens`` tokens have been generated.
- Hides BOS/EOS markers in rendered text and retains <UNK> visibly.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from src.data.preprocessing import (
    DEFAULT_BOS,
    DEFAULT_EOS,
    DEFAULT_UNK,
    tokenize_prompt,
)

_NO_SPACE_BEFORE = {".", ",", ";", ":", "!", "?", ")", "]", "}", "%", "'s", "n't", "'re", "'ve", "'ll", "'d", "'m"}
_NO_SPACE_AFTER = {"(", "[", "{", "$", "``"}


def _format_tokens(tokens: Sequence[str]) -> str:
    """Render token sequence into readable text, keeping <UNK> visible."""
    out: list[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
        elif tok in _NO_SPACE_BEFORE or out[-1] in _NO_SPACE_AFTER:
            out[-1] = out[-1] + tok
        else:
            out.append(tok)
    return " ".join(out)


def _sample_from_distribution(
    dist: dict[str, float],
    vocabulary: Sequence[str],
    rng: random.Random,
) -> str:
    """Draw one token from ``dist`` in deterministic vocabulary order."""
    weights = [max(0.0, float(dist.get(tok, 0.0))) for tok in vocabulary]
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("Cannot sample from a zero-mass probability distribution.")

    threshold = rng.random() * total
    cumulative = 0.0
    last_positive = vocabulary[0]
    for tok, w in zip(vocabulary, weights):
        if w > 0.0:
            last_positive = tok
        cumulative += w
        if cumulative >= threshold and w > 0.0:
            return tok
    return last_positive


def generate_detailed(
    model: Any,
    prompt: str = "",
    max_tokens: int = 50,
    seed: int = 42,
    unk_token: str = DEFAULT_UNK,
) -> dict[str, Any]:
    """Generate text and return full trace metadata alongside formatted output."""
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be an integer >= 1, got {max_tokens!r}.")

    order = int(getattr(model, "order", 4))
    bos_token = getattr(model, "bos_token", DEFAULT_BOS)
    eos_token = getattr(model, "eos_token", DEFAULT_EOS)
    vocabulary = tuple(getattr(model, "vocabulary"))
    pad_len = order - 1

    mapped_prompt = tokenize_prompt(
        prompt,
        vocabulary=vocabulary,
        bos_token=bos_token,
        eos_token=eos_token,
        unk_token=unk_token,
    )

    if len(mapped_prompt) >= pad_len:
        context = tuple(mapped_prompt[-pad_len:])
    else:
        context = (bos_token,) * (pad_len - len(mapped_prompt)) + tuple(mapped_prompt)

    rng = random.Random(seed)
    generated_tokens: list[str] = []
    stop_reason = "max_tokens"

    for _ in range(max_tokens):
        dist = model.distribution(context)
        next_tok = _sample_from_distribution(dist, vocabulary, rng)
        if next_tok == eos_token:
            stop_reason = "eos"
            break
        generated_tokens.append(next_tok)
        if pad_len > 0:
            context = (context + (next_tok,))[-pad_len:]

    combined_tokens = mapped_prompt + generated_tokens
    rendered_text = _format_tokens(combined_tokens)

    return {
        "prompt": prompt,
        "mapped_prompt_tokens": mapped_prompt,
        "generated_tokens": generated_tokens,
        "num_generated": len(generated_tokens),
        "stop_reason": stop_reason,
        "seed": seed,
        "max_tokens": max_tokens,
        "text": rendered_text,
    }


def generate(
    model: Any,
    prompt: str = "",
    max_tokens: int = 50,
    seed: int = 42,
) -> str:
    """Generate text from ``model`` given ``prompt`` using deterministic ``seed``."""
    return str(
        generate_detailed(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            seed=seed,
        )["text"]
    )
