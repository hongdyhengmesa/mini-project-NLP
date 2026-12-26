"""Tests for LM1 unsmoothed backoff language model."""

from __future__ import annotations

import math

import pytest

from src.evaluation.perplexity import perplexity
from src.models.backoff import BackoffLM
from src.models.ngram import NGramCounts


def test_lm1_worked_example_provisional_normalization(ab_counts: NGramCounts) -> None:
    """Exact worked example from docs/mathematics/02-mathematical-test-cases.md.

    Training sentence: `a b`, prediction targets: `a, b, </s>`.
    At history `<s> <s> a`:
      raw scores: b -> 1.0, a -> 1/3, </s> -> 1/3; raw mass = 5/3.
      normalized: (a, b, </s>) = (1/5, 3/5, 1/5).
    """
    lm1 = BackoffLM(ab_counts, normalized=True)
    ctx = ("<s>", "<s>", "a")

    assert math.isclose(lm1.raw_score("b", ctx), 1.0, abs_tol=1e-12)
    assert math.isclose(lm1.raw_score("a", ctx), 1 / 3, abs_tol=1e-12)
    assert math.isclose(lm1.raw_score("</s>", ctx), 1 / 3, abs_tol=1e-12)
    assert math.isclose(lm1.normalizer(ctx), 5 / 3, abs_tol=1e-12)

    assert math.isclose(lm1.probability("a", ctx), 1 / 5, abs_tol=1e-9)
    assert math.isclose(lm1.probability("b", ctx), 3 / 5, abs_tol=1e-9)
    assert math.isclose(lm1.probability("</s>", ctx), 1 / 5, abs_tol=1e-9)

    dist = lm1.distribution(ctx)
    assert math.isclose(dist["a"], 1 / 5, abs_tol=1e-9)
    assert math.isclose(dist["b"], 3 / 5, abs_tol=1e-9)
    assert math.isclose(dist["</s>"], 1 / 5, abs_tol=1e-9)
    assert math.isclose(sum(dist.values()), 1.0, abs_tol=1e-9)


def test_lm1_zero_count_candidate_has_zero_mass_and_infinite_perplexity() -> None:
    """Fixture-only candidate 'z' with 0 training count gets 0 mass (no add-k)."""
    counts = NGramCounts.fit([["a", "b"]], ["a", "b", "z", "</s>"], order=4)
    lm1 = BackoffLM(counts, normalized=True)
    ctx = ("<s>", "<s>", "a")

    assert lm1.raw_score("z", ctx) == 0.0
    assert lm1.probability("z", ctx) == 0.0
    dist = lm1.distribution(ctx)
    assert dist["z"] == 0.0
    assert math.isclose(sum(dist.values()), 1.0, abs_tol=1e-9)
    assert math.isinf(perplexity(lm1, [["a", "z"]]))


def test_lm1_raw_mode_flag(ab_counts: NGramCounts) -> None:
    lm1_raw = BackoffLM(ab_counts, normalized=False)
    ctx = ("<s>", "<s>", "a")
    assert lm1_raw.convention == "raw_unnormalized_backoff"
    assert math.isclose(lm1_raw.probability("b", ctx), 1.0, abs_tol=1e-12)
    assert math.isclose(lm1_raw.probability("a", ctx), 1 / 3, abs_tol=1e-12)
    assert math.isclose(sum(lm1_raw.distribution(ctx).values()), 5 / 3, abs_tol=1e-12)


def test_lm1_sparse_normalizer_matches_brute_force(sam_counts: NGramCounts) -> None:
    lm1 = BackoffLM(sam_counts, normalized=True)
    contexts = [
        ("<s>", "<s>", "<s>"),
        ("<s>", "<s>", "sam"),
        ("<s>", "sam", "i"),
        ("sam", "i", "do"),
        ("unseen", "ctx", "sam"),
        ("completely", "unseen", "history"),
    ]
    for ctx in contexts:
        brute_z = sum(lm1.raw_score(w, ctx) for w in sam_counts.vocabulary)
        assert math.isclose(lm1.normalizer(ctx), brute_z, abs_tol=1e-12)
        dist = lm1.distribution(ctx)
        assert math.isclose(sum(dist.values()), 1.0, abs_tol=1e-9)
        for w in sam_counts.vocabulary:
            assert math.isclose(dist[w], lm1.probability(w, ctx), abs_tol=1e-12)


def test_lm1_short_empty_full_and_overlong_context_consistency(
    ab_counts: NGramCounts, sam_counts: NGramCounts
) -> None:
    """Short contexts left-pad with BOS consistently with full 3-token contexts."""
    lm1_ab = BackoffLM(ab_counts, normalized=True)
    # 1-token context ("a",) == ("<s>", "<s>", "a")
    assert lm1_ab.distribution(("a",)) == lm1_ab.distribution(("<s>", "<s>", "a"))
    assert math.isclose(lm1_ab.probability("b", ("a",)), 3 / 5, abs_tol=1e-9)

    lm1 = BackoffLM(sam_counts, normalized=True)
    pairs = [
        ((), ("<s>", "<s>", "<s>")),
        (("sam",), ("<s>", "<s>", "sam")),
        (("sam", "i"), ("<s>", "sam", "i")),
        (("extra", "sam", "i", "do"), ("sam", "i", "do")),
    ]
    for short_ctx, canonical_ctx in pairs:
        d_short = lm1.distribution(short_ctx)
        d_canon = lm1.distribution(canonical_ctx)
        assert math.isclose(sum(d_short.values()), 1.0, abs_tol=1e-9)
        for w in sam_counts.vocabulary:
            assert math.isclose(d_short[w], d_canon[w], abs_tol=1e-12)
            assert math.isclose(
                lm1.probability(w, short_ctx), lm1.probability(w, canonical_ctx), abs_tol=1e-12
            )
