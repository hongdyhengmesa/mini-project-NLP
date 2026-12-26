"""LM1: 4-gram language model with unsmoothed recursive backoff.

Convention:
- For each candidate word w in V, select the longest suffix h_j (from 4-gram
  down to unigram) with positive count C(h_j, w) > 0, and set raw score
  s(w | h) = C(h_j, w) / C(h_j). If every suffix misses (e.g., a zero-count
  vocabulary item), s(w | h) = 0.0. No additive smoothing is applied.
- Default mode (``normalized=True`` — provisional normalized backoff):
  P(w | h) = s(w | h) / sum_{v in V} s(v | h).
  The denominator Z(h) is computed exactly in sparse O(|F_4| + |F_3| + |F_2|)
  time and cached by context tuple.
- Optional raw mode (``normalized=False``):
  Returns unnormalized raw backoff scores s(w | h) directly (not guaranteed to
  sum to 1; clearly labeled via ``self.convention``).
"""

from __future__ import annotations

from typing import Sequence

from src.models.ngram import NGramCounts


class BackoffLM:
    """LM1: Unsmoothed 4-gram backoff language model."""

    def __init__(
        self,
        counts: NGramCounts,
        normalized: bool = True,
    ) -> None:
        if not isinstance(counts, NGramCounts):
            raise ValueError("counts must be an NGramCounts instance.")
        self.counts: NGramCounts = counts
        self.order: int = counts.order
        self.vocabulary: tuple[str, ...] = counts.vocabulary
        self.vocab_set: frozenset[str] = counts.vocab_set
        self.bos_token: str = counts.bos_token
        self.eos_token: str = counts.eos_token
        self.normalized: bool = bool(normalized)
        self.convention: str = (
            "provisional_normalized_backoff"
            if self.normalized
            else "raw_unnormalized_backoff"
        )

        # Precompute total unigram MLE mass over vocabulary (1.0 when total_targets > 0).
        unigram_total = counts.context_count(())
        self._unigram_total: int = unigram_total
        self._unigram_counts = counts.followers(())
        self._unigram_mass: float = 1.0 if unigram_total > 0 else 0.0

        # Cache context -> Z(context) normalizer for fast exact evaluation.
        self._normalizer_cache: dict[tuple[str, ...], float] = {}

    def _normalize_context(self, context: Sequence[str]) -> tuple[str, ...]:
        """Normalize context to canonical (order - 1)-token history, left-padded with BOS.

        Ensures identical short, empty, and full-length context semantics across
        both BackoffLM (LM1) and InterpolatedLM (LM2).
        """
        max_len = self.order - 1
        ctx = tuple(context)
        if len(ctx) >= max_len:
            return ctx[-max_len:]
        return (self.bos_token,) * (max_len - len(ctx)) + ctx

    def raw_score(self, word: str, context: Sequence[str]) -> float:
        """Compute unsmoothed backoff score s(word | context) from longest suffix down."""
        if word not in self.vocab_set:
            return 0.0
        ctx = self._normalize_context(context)
        # Try longest suffix first down to empty unigram context ().
        for start in range(len(ctx) + 1):
            suffix = ctx[start:]
            denom = self.counts.context_count(suffix)
            if denom == 0:
                continue
            c = self.counts.count(suffix, word)
            if c > 0:
                return c / denom
        return 0.0

    def _higher_order_overrides(
        self, ctx: tuple[str, ...]
    ) -> dict[str, float]:
        """Return {word: raw_score} for all words backed by a non-unigram suffix."""
        overrides: dict[str, float] = {}
        for start in range(len(ctx)):
            suffix = ctx[start:]
            denom = self.counts.context_count(suffix)
            if denom == 0:
                continue
            followers = self.counts.followers(suffix)
            inv_denom = 1.0 / denom
            for word, c in followers.items():
                if word not in overrides and c > 0:
                    overrides[word] = c * inv_denom
        return overrides

    def normalizer(self, context: Sequence[str]) -> float:
        """Compute exact Z(h) = sum_{v in V} s(v | h) using sparse overrides."""
        ctx = self._normalize_context(context)
        cached = self._normalizer_cache.get(ctx)
        if cached is not None:
            return cached

        overrides = self._higher_order_overrides(ctx)
        if not overrides:
            z = self._unigram_mass
        else:
            unigram_denom = self._unigram_total
            unigram_counts = self._unigram_counts
            delta = 0.0
            for word, score in overrides.items():
                uni_p = (
                    unigram_counts.get(word, 0) / unigram_denom
                    if unigram_denom > 0
                    else 0.0
                )
                delta += score - uni_p
            z = self._unigram_mass + delta

        self._normalizer_cache[ctx] = z
        return z

    def probability(self, word: str, context: Sequence[str]) -> float:
        """Return P_LM1(word | context) under the configured backoff convention."""
        score = self.raw_score(word, context)
        if not self.normalized:
            return score
        if score == 0.0:
            return 0.0
        z = self.normalizer(context)
        if z <= 0.0:
            return 0.0
        return score / z

    def distribution(self, context: Sequence[str]) -> dict[str, float]:
        """Return full next-token distribution over prediction vocabulary."""
        ctx = self._normalize_context(context)
        overrides = self._higher_order_overrides(ctx)
        unigram_denom = self._unigram_total
        unigram_counts = self._unigram_counts

        if self.normalized:
            z = self.normalizer(ctx)
            if z <= 0.0:
                return {w: 0.0 for w in self.vocabulary}
            inv_z = 1.0 / z
            inv_uni = (1.0 / unigram_denom) * inv_z if unigram_denom > 0 else 0.0
            dist: dict[str, float] = {}
            for w in self.vocabulary:
                override = overrides.get(w)
                if override is not None:
                    dist[w] = override * inv_z
                else:
                    c = unigram_counts.get(w, 0)
                    dist[w] = c * inv_uni if c > 0 else 0.0
            return dist

        # Raw unnormalized backoff scores.
        inv_uni_raw = 1.0 / unigram_denom if unigram_denom > 0 else 0.0
        dist = {}
        for w in self.vocabulary:
            override = overrides.get(w)
            if override is not None:
                dist[w] = override
            else:
                c = unigram_counts.get(w, 0)
                dist[w] = c * inv_uni_raw if c > 0 else 0.0
        return dist
