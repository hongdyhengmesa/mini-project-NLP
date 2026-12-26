"""Shared sparse n-gram count engine (orders 1 to 4) and MLE estimator.

Rules enforced:
- Sentences passed to ``fit`` are unpadded mapped token lists.
- Each sentence is padded once with ``order - 1`` BOS markers on the left and
  1 EOS marker on the right.
- BOS markers are context-only and are never predicted or included in vocabulary.
- No cross-sentence n-grams are ever counted.
"""

from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_BOS = "<s>"
DEFAULT_EOS = "</s>"


class NGramCounts:
    """Immutable-style sparse n-gram count store for orders 1..order."""

    def __init__(
        self,
        vocabulary: Sequence[str],
        order: int = 4,
        bos_token: str = DEFAULT_BOS,
        eos_token: str = DEFAULT_EOS,
    ) -> None:
        if order < 1:
            raise ValueError("N-gram order must be >= 1.")
        if not vocabulary:
            raise ValueError("Prediction vocabulary must not be empty.")
        if bos_token in vocabulary:
            raise ValueError(
                f"Start marker {bos_token!r} must not appear in prediction vocabulary."
            )
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Prediction vocabulary must not contain duplicates.")

        self.order: int = int(order)
        self.bos_token: str = bos_token
        self.eos_token: str = eos_token
        self.vocabulary: tuple[str, ...] = tuple(vocabulary)
        self.vocab_set: frozenset[str] = frozenset(self.vocabulary)
        self.vocab_size: int = len(self.vocabulary)

        # Sparse mapping: context tuple (len 0..order-1) -> Counter({word: count})
        self._context_followers: dict[tuple[str, ...], Counter[str]] = defaultdict(
            Counter
        )
        # Cached denominator per context: sum of continuation counts
        self._context_totals: dict[tuple[str, ...], int] = defaultdict(int)
        self.sentence_count: int = 0
        self.total_targets: int = 0

    @classmethod
    def fit(
        cls,
        sentences: Iterable[Sequence[str]],
        vocabulary: Sequence[str],
        order: int = 4,
        bos_token: str = DEFAULT_BOS,
        eos_token: str = DEFAULT_EOS,
    ) -> NGramCounts:
        """Fit sparse 1..order n-gram counts from unpadded mapped sentences."""
        instance = cls(
            vocabulary=vocabulary,
            order=order,
            bos_token=bos_token,
            eos_token=eos_token,
        )
        pad_len = instance.order - 1
        bos_prefix = [bos_token] * pad_len
        vocab_set = instance.vocab_set
        followers = instance._context_followers
        totals = instance._context_totals

        sentence_count = 0
        total_targets = 0

        for sent in sentences:
            if not sent:
                continue
            sentence_count += 1
            padded = bos_prefix + list(sent) + [eos_token]
            for idx in range(pad_len, len(padded)):
                target = padded[idx]
                if target not in vocab_set:
                    raise ValueError(
                        f"Token {target!r} is not in the prediction vocabulary. "
                        "Map OOV tokens to <UNK> before fitting."
                    )
                total_targets += 1
                for ctx_len in range(instance.order):
                    ctx = tuple(padded[idx - ctx_len : idx])
                    followers[ctx][target] += 1
                    totals[ctx] += 1

        if total_targets == 0:
            raise ValueError("Cannot fit NGramCounts on an empty sentence list.")

        # Convert defaultdicts to plain dicts so lookups never mutate state.
        instance._context_followers = dict(followers)
        instance._context_totals = dict(totals)
        instance.sentence_count = sentence_count
        instance.total_targets = total_targets
        return instance

    def _validate_context(self, context: Sequence[str]) -> tuple[str, ...]:
        ctx = tuple(context)
        if len(ctx) >= self.order:
            raise ValueError(
                f"Context length {len(ctx)} exceeds max context length {self.order - 1}."
            )
        return ctx

    def count(self, context: Sequence[str], word: str) -> int:
        """Return C(context, word) for exact context tuple of length 0..order-1."""
        ctx = self._validate_context(context)
        counter = self._context_followers.get(ctx)
        if counter is None:
            return 0
        return counter.get(word, 0)

    def context_count(self, context: Sequence[str]) -> int:
        """Return denominator C(context) = sum_w C(context, w)."""
        ctx = self._validate_context(context)
        return self._context_totals.get(ctx, 0)

    def followers(self, context: Sequence[str]) -> Counter[str]:
        """Return sparse Counter of observed words following exact context."""
        ctx = self._validate_context(context)
        return self._context_followers.get(ctx, Counter())

    def mle(self, word: str, context: Sequence[str]) -> float:
        """Return unsmoothed MLE P(word | context) = C(h, w) / C(h), or 0.0 if unseen."""
        ctx = self._validate_context(context)
        denom = self._context_totals.get(ctx, 0)
        if denom == 0:
            return 0.0
        counter = self._context_followers.get(ctx)
        if counter is None:
            return 0.0
        c = counter.get(word, 0)
        return c / denom if c > 0 else 0.0

    def summary(self) -> dict[str, int]:
        """Return count of distinct observed n-grams per order."""
        distinct_by_order: dict[int, int] = {o: 0 for o in range(1, self.order + 1)}
        for ctx, counter in self._context_followers.items():
            distinct_by_order[len(ctx) + 1] += len(counter)
        return {
            "sentences": self.sentence_count,
            "total_targets": self.total_targets,
            "vocab_size": self.vocab_size,
            **{f"distinct_{o}grams": distinct_by_order[o] for o in range(1, self.order + 1)},
        }

    def save(self, path: str | Path) -> None:
        """Serialize counts to disk using pickle."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> NGramCounts:
        """Load serialized counts from disk."""
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected NGramCounts in {path}, got {type(obj).__name__}.")
        return obj
