"""Tests for log-space perplexity engine."""

from __future__ import annotations

import math

import pytest

from src.evaluation.perplexity import (
    evaluate_perplexity,
    perplexity,
    perplexity_from_probabilities,
)
from src.models.backoff import BackoffLM
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts


def test_perplexity_from_known_probabilities() -> None:
    # From docs/mathematics/02-mathematical-test-cases.md: [0.5, 0.25] -> sqrt(8)
    pp = perplexity_from_probabilities([0.5, 0.25])
    assert math.isclose(pp, math.sqrt(8), abs_tol=1e-9)
    assert math.isinf(perplexity_from_probabilities([0.5, 0.0, 0.25]))
    with pytest.raises(ValueError):
        perplexity_from_probabilities([])


def test_perplexity_matches_manual_calculation(ab_counts: NGramCounts) -> None:
    lm2 = InterpolatedLM(ab_counts, k=1.0, lambdas=(0.25, 0.25, 0.25, 0.25))
    sent = ["a", "b"]
    p1 = lm2.probability("a", ("<s>", "<s>", "<s>"))
    p2 = lm2.probability("b", ("<s>", "<s>", "a"))
    p3 = lm2.probability("</s>", ("<s>", "a", "b"))
    expected = math.exp(-(math.log(p1) + math.log(p2) + math.log(p3)) / 3)

    metrics = evaluate_perplexity(lm2, [sent])
    assert metrics["target_tokens"] == 3
    assert metrics["zero_prob_tokens"] == 0
    assert math.isclose(metrics["perplexity"], expected, abs_tol=1e-9)
    assert math.isclose(perplexity(lm2, [sent]), expected, abs_tol=1e-9)


def test_identical_target_counts_for_lm1_and_lm2(
    sam_counts: NGramCounts, sam_sentences: list[list[str]]
) -> None:
    lm1 = BackoffLM(sam_counts, normalized=True)
    lm2 = InterpolatedLM(sam_counts, k=0.1, lambdas=(0.1, 0.2, 0.3, 0.4))

    m1 = evaluate_perplexity(lm1, sam_sentences)
    m2 = evaluate_perplexity(lm2, sam_sentences)
    assert m1["target_tokens"] == m2["target_tokens"] == 22
    assert math.isfinite(m1["perplexity"]) and m1["perplexity"] >= 1.0
    assert math.isfinite(m2["perplexity"]) and m2["perplexity"] >= 1.0


def test_empty_evaluation_raises(sam_counts: NGramCounts) -> None:
    lm2 = InterpolatedLM(sam_counts, k=1.0)
    with pytest.raises(ValueError):
        perplexity(lm2, [])
    with pytest.raises(ValueError):
        perplexity(lm2, [[]])
