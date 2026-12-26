"""Tests for shared 1..4 gram sparse counts and MLE probabilities."""

from __future__ import annotations

import math

import pytest

from src.models.ngram import NGramCounts


def test_sam_fixture_hand_counts_and_mle(sam_counts: NGramCounts) -> None:
    # Hand-calculated expectations from docs/mathematics/02-mathematical-test-cases.md
    assert sam_counts.count((), "sam") == 5
    assert sam_counts.count(("sam",), "i") == 3
    assert sam_counts.count(("i",), "am") == 2

    assert math.isclose(sam_counts.mle("i", ("sam",)), 3 / 5, abs_tol=1e-12)
    assert math.isclose(sam_counts.mle("am", ("i",)), 2 / 5, abs_tol=1e-12)

    # 5 sentences -> 5 EOS targets; total tokens = (3+3+3+4+4) + 5 = 22
    assert sam_counts.count((), "</s>") == 5
    assert sam_counts.context_count(()) == 22
    assert sam_counts.total_targets == 22


def test_no_cross_sentence_ngrams_and_no_bos_targets(sam_counts: NGramCounts) -> None:
    # Sentence 1 ends with 'sam' and sentence 2 starts with 'sam' -> never adjacent!
    assert sam_counts.count(("sam",), "sam") == 0
    # BOS is never counted as a target
    assert sam_counts.count((), "<s>") == 0
    assert sam_counts.count(("<s>",), "<s>") == 0
    # Sentence-start contexts use 3 BOS markers
    assert sam_counts.count(("<s>", "<s>", "<s>"), "sam") == 3
    assert sam_counts.count(("<s>", "<s>", "<s>"), "i") == 1
    assert sam_counts.count(("<s>", "<s>", "<s>"), "do") == 1
    assert sam_counts.context_count(("<s>", "<s>", "<s>")) == 5


def test_unseen_context_mle_is_zero(sam_counts: NGramCounts) -> None:
    assert sam_counts.context_count(("never", "seen")) == 0
    assert sam_counts.mle("sam", ("never", "seen")) == 0.0


def test_invalid_inputs_raise(sam_vocab: list[str]) -> None:
    with pytest.raises(ValueError):
        NGramCounts.fit([], sam_vocab)
    with pytest.raises(ValueError):
        NGramCounts.fit([["i", "am"]], ["i", "am", "<s>", "</s>"])
    with pytest.raises(ValueError):
        NGramCounts.fit([["unknown_word"]], sam_vocab)
    counts = NGramCounts.fit([["i", "am"]], sam_vocab)
    with pytest.raises(ValueError):
        counts.count(("a", "b", "c", "d"), "i")
