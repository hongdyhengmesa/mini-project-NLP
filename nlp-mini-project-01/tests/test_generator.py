"""Tests for shared text generator and end-to-end mini-pipeline integration."""

from __future__ import annotations

import math

import pytest

from src.data.preprocessing import prepare
from src.evaluation.experiments import run_validation_grid
from src.evaluation.perplexity import evaluate_perplexity
from src.generation.generator import generate, generate_detailed
from src.models.backoff import BackoffLM
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts


def test_seeded_repeatability_for_both_models(sam_counts: NGramCounts) -> None:
    lm1 = BackoffLM(sam_counts, normalized=True)
    lm2 = InterpolatedLM(sam_counts, k=0.1, lambdas=(0.1, 0.2, 0.3, 0.4))

    out1_a = generate(lm1, prompt="sam i", max_tokens=20, seed=42)
    out1_b = generate(lm1, prompt="sam i", max_tokens=20, seed=42)
    assert out1_a == out1_b

    out2_a = generate(lm2, prompt="sam i", max_tokens=20, seed=42)
    out2_b = generate(lm2, prompt="sam i", max_tokens=20, seed=42)
    assert out2_a == out2_b


def test_empty_prompt_oov_and_stopping_rules() -> None:
    # Include <UNK> in vocab so OOV prompt words map cleanly
    sents = [["i", "am", "sam"], ["sam", "i", "<UNK>"], ["<UNK>", "like", "sam"]]
    vocab = ["i", "am", "sam", "like", "<UNK>", "</s>"]
    counts = NGramCounts.fit(sents, vocab, order=4)
    lm2 = InterpolatedLM(counts, k=0.5, lambdas=(0.25, 0.25, 0.25, 0.25))

    # Empty prompt works
    res_empty = generate_detailed(lm2, prompt="", max_tokens=10, seed=7)
    assert res_empty["mapped_prompt_tokens"] == []
    assert res_empty["num_generated"] <= 10
    assert res_empty["stop_reason"] in {"eos", "max_tokens"}
    assert "<s>" not in res_empty["text"]
    assert "</s>" not in res_empty["text"]

    # Prompt with OOV token maps to <UNK>
    res_oov = generate_detailed(lm2, prompt="sam unknownwordxyz", max_tokens=5, seed=7)
    assert res_oov["mapped_prompt_tokens"] == ["sam", "<UNK>"]
    assert "<UNK>" in res_oov["text"]
    assert res_oov["num_generated"] <= 5


def test_zero_mass_token_never_sampled_by_lm1() -> None:
    counts = NGramCounts.fit([["a", "b"]], ["a", "b", "z", "</s>"], order=4)
    lm1 = BackoffLM(counts, normalized=True)
    for seed in range(25):
        res = generate_detailed(lm1, prompt="a", max_tokens=10, seed=seed)
        assert "z" not in res["generated_tokens"]


def test_invalid_max_tokens_raises(sam_counts: NGramCounts) -> None:
    lm1 = BackoffLM(sam_counts, normalized=True)
    with pytest.raises(ValueError):
        generate(lm1, prompt="sam", max_tokens=0, seed=42)


def test_end_to_end_mini_pipeline_integration() -> None:
    """Exercise full pipeline from raw articles through evaluation & generation."""
    articles = [
        {
            "id": str(i),
            "title": f"Doc {i}",
            "source_url": f"https://en.wikipedia.org/w/index.php?oldid={i}",
            "text": (
                f"Statistical language models estimate word probabilities in English text. "
                f"A four-gram model uses three previous words to predict the next token. "
                f"Smoothing and interpolation help handle unseen n-grams in document {i}."
            ),
        }
        for i in range(1, 11)
    ]
    cfg = {
        "corpus": {
            "corpus_version": "toy-e2e",
            "split_seed": 42,
            "train_ratio": 0.7,
            "val_ratio": 0.1,
            "test_ratio": 0.2,
            "vocab_size": 50,
            "min_freq": 2,
        },
        "tokens": {"bos": "<s>", "eos": "</s>", "unk": "<UNK>"},
    }
    prepared = prepare(articles, cfg)
    train_sents = [s for a in prepared["train"] for s in a["sentences"]]
    val_sents = [s for a in prepared["validation"] for s in a["sentences"]]
    test_sents = [s for a in prepared["test"] for s in a["sentences"]]
    vocab = prepared["vocabulary"]

    counts = NGramCounts.fit(train_sents, vocab, order=4)
    lm1 = BackoffLM(counts, normalized=True)

    tuning = run_validation_grid(
        counts=counts,
        validation_sentences=val_sents,
        k_values=[0.05, 0.5],
        lambda_candidates=[
            {"id": "A", "weights": [0.25, 0.25, 0.25, 0.25]},
            {"id": "B", "weights": [0.1, 0.2, 0.3, 0.4]},
        ],
    )
    best = tuning["best"]
    lm2 = InterpolatedLM(
        counts=counts,
        k=best["k"],
        lambdas=[best["lambda_1"], best["lambda_2"], best["lambda_3"], best["lambda_4"]],
    )

    m1 = evaluate_perplexity(lm1, test_sents)
    m2 = evaluate_perplexity(lm2, test_sents)
    assert m1["target_tokens"] == m2["target_tokens"] > 0
    assert math.isfinite(m1["perplexity"])
    assert math.isfinite(m2["perplexity"])

    s1 = generate(lm1, prompt="Statistical language", max_tokens=15, seed=42)
    s2 = generate(lm2, prompt="Statistical language", max_tokens=15, seed=42)
    assert isinstance(s1, str) and len(s1) > 0
    assert isinstance(s2, str) and len(s2) > 0
