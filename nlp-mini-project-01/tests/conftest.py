"""Shared mathematical fixtures from docs/mathematics/02-mathematical-test-cases.md."""

from __future__ import annotations

import pytest

from src.models.ngram import NGramCounts


@pytest.fixture
def sam_sentences() -> list[list[str]]:
    return [
        ["i", "am", "sam"],
        ["sam", "i", "am"],
        ["sam", "i", "like"],
        ["sam", "i", "do", "like"],
        ["do", "i", "like", "sam"],
    ]


@pytest.fixture
def sam_vocab() -> list[str]:
    return ["i", "am", "sam", "like", "do", "</s>"]


@pytest.fixture
def sam_counts(sam_sentences: list[list[str]], sam_vocab: list[str]) -> NGramCounts:
    return NGramCounts.fit(sam_sentences, sam_vocab, order=4)


@pytest.fixture
def ab_counts() -> NGramCounts:
    return NGramCounts.fit([["a", "b"]], ["a", "b", "</s>"], order=4)


@pytest.fixture
def ab_ac_counts() -> NGramCounts:
    return NGramCounts.fit([["a", "b"], ["a", "c"]], ["a", "b", "c", "</s>"], order=4)
