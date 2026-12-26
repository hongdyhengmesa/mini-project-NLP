"""LM2: 4-gram language model with add-k smoothing and 4-order linear interpolation.

Formulas:
- Add-k smoothing for order j in {1, 2, 3, 4} with suffix h_j (len j-1), k > 0:
      P_{j,k}(w | h_j) = (C(h_j, w) + k) / (C(h_j) + k * |V|)
  For an unseen context C(h_j) == 0, this reduces cleanly to 1 / |V|.
- Four-order linear interpolation (lambdas ordered unigram -> 4-gram):
      P(w | h) = sum_{j=1}^4 lambda_j * P_{j,k}(w | h_j)
  where lambda_j >= 0 and sum(lambdas) == 1.
"""

from __future__ import annotations

import math
from typing import Sequence

from src.models.ngram import NGramCounts


class InterpolatedLM:
    """LM2: Add-k smoothed 4-order linear interpolation language model."""

    def __init__(
        self,
        counts: NGramCounts,
        k: float = 0.1,
        lambdas: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
    ) -> None:
        if not isinstance(counts, NGramCounts):
            raise ValueError("counts must be an NGramCounts instance.")
        if not isinstance(k, (int, float)) or not math.isfinite(k) or k <= 0.0:
            raise ValueError(f"Add-k parameter k must be finite and > 0, got {k!r}.")

        lambda_tuple = tuple(float(w) for w in lambdas)
        if len(lambda_tuple) != counts.order:
            raise ValueError(
                f"Expected {counts.order} interpolation weights (unigram to "
                f"{counts.order}-gram), got {len(lambda_tuple)}."
            )
        if any(not math.isfinite(w) or w < 0.0 for w in lambda_tuple):
            raise ValueError(
                f"All interpolation weights must be finite and >= 0, got {lambda_tuple}."
            )
        if not math.isclose(sum(lambda_tuple), 1.0, abs_tol=1e-9):
            raise ValueError(
                f"Interpolation weights must sum to 1.0 (got sum={sum(lambda_tuple)})."
            )

        self.counts: NGramCounts = counts
        self.order: int = counts.order
        self.vocabulary: tuple[str, ...] = counts.vocabulary
        self.vocab_set: frozenset[str] = counts.vocab_set
        self.vocab_size: int = counts.vocab_size
        self.bos_token: str = counts.bos_token
        self.eos_token: str = counts.eos_token
        self.k: float = float(k)
        self.lambdas: tuple[float, ...] = lambda_tuple
        self._k_vocab: float = self.k * self.vocab_size

    def _normalize_context(self, context: Sequence[str]) -> tuple[str, ...]:
        max_len = self.order - 1
        ctx = tuple(context)
        return ctx[-max_len:] if len(ctx) > max_len else ctx

    def _order_suffixes(self, context: Sequence[str]) -> list[tuple[str, ...]]:
        """Return suffix tuples [h_1, h_2, ..., h_order] for orders 1..order.

        If ``context`` has fewer than ``order - 1`` tokens, left-pad with BOS
        for higher-order suffixes so every order j uses a suffix of length j - 1.
        """
        ctx = self._normalize_context(context)
        max_len = self.order - 1
        if len(ctx) < max_len:
            padded = (self.bos_token,) * (max_len - len(ctx)) + ctx
        else:
            padded = ctx
        # j=1 -> (), j=2 -> padded[-1:], j=3 -> padded[-2:], j=4 -> padded[-3:]
        suffixes: list[tuple[str, ...]] = [()]
        for suffix_len in range(1, self.order):
            suffixes.append(padded[-suffix_len:])
        return suffixes

    def add_k_probability(self, word: str, context: Sequence[str]) -> float:
        """Compute add-k probability P_k(word | context) for an exact suffix context."""
        if word not in self.vocab_set:
            return 0.0
        ctx = tuple(context)
        denom = self.counts.context_count(ctx)
        if denom == 0:
            return 1.0 / self.vocab_size
        c = self.counts.count(ctx, word)
        return (c + self.k) / (denom + self._k_vocab)

    def probability(self, word: str, context: Sequence[str]) -> float:
        """Return 4-order interpolated add-k probability P_LM2(word | context)."""
        if word not in self.vocab_set:
            return 0.0
        suffixes = self._order_suffixes(context)
        k = self.k
        k_vocab = self._k_vocab
        inv_v = 1.0 / self.vocab_size
        counts = self.counts

        total = 0.0
        for lam, suffix in zip(self.lambdas, suffixes):
            if lam == 0.0:
                continue
            denom = counts.context_count(suffix)
            if denom == 0:
                total += lam * inv_v
            else:
                c = counts.count(suffix, word)
                total += lam * ((c + k) / (denom + k_vocab))
        return total

    def distribution(self, context: Sequence[str]) -> dict[str, float]:
        """Return full normalized next-token distribution over prediction vocabulary."""
        suffixes = self._order_suffixes(context)
        k = self.k
        k_vocab = self._k_vocab
        inv_v = 1.0 / self.vocab_size
        counts = self.counts

        # Base probability shared by all words in vocabulary (from the +k terms).
        base_mass = 0.0
        sparse_terms: list[tuple[float, dict[str, int]]] = []

        for lam, suffix in zip(self.lambdas, suffixes):
            if lam == 0.0:
                continue
            denom = counts.context_count(suffix)
            if denom == 0:
                base_mass += lam * inv_v
            else:
                inv_denom = 1.0 / (denom + k_vocab)
                base_mass += lam * (k * inv_denom)
                followers = counts.followers(suffix)
                if followers:
                    sparse_terms.append((lam * inv_denom, followers))

        dist = {w: base_mass for w in self.vocabulary}
        for scale, followers in sparse_terms:
            for word, c in followers.items():
                dist[word] += scale * c
        return dist
