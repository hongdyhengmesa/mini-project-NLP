"""Tests for LM2 add-k smoothing, 4-order linear interpolation, and validation tuning."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.evaluation.experiments import freeze_best_config, run_validation_grid
from src.models.backoff import BackoffLM
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts


def test_add_k_hand_calculated_fixtures(
    sam_counts: NGramCounts, ab_ac_counts: NGramCounts
) -> None:
    # From docs/mathematics/02-mathematical-test-cases.md:
    # Add-one P(i | sam) = (3 + 1) / (5 + 6) = 4/11
    lm_sam = InterpolatedLM(sam_counts, k=1.0, lambdas=(0.25, 0.25, 0.25, 0.25))
    assert math.isclose(lm_sam.add_k_probability("i", ("sam",)), 4 / 11, abs_tol=1e-12)
    # Add-one unseen context = 1/6 for every prediction token
    for tok in sam_counts.vocabulary:
        assert math.isclose(
            lm_sam.add_k_probability(tok, ("unseen_ctx",)), 1 / 6, abs_tol=1e-12
        )

    # From docs/plan-in-detail/07-testing-and-evaluation-design.md:
    # Sentences `a b`, `a c`; vocab a, b, c, </s>; k=1 -> P(b | a) = (1+1)/(2+4) = 2/6
    lm_abac = InterpolatedLM(ab_ac_counts, k=1.0, lambdas=(0.25, 0.25, 0.25, 0.25))
    assert math.isclose(lm_abac.add_k_probability("b", ("a",)), 2 / 6, abs_tol=1e-12)


def test_lm2_interpolation_exact_formula_and_normalization(
    sam_counts: NGramCounts,
) -> None:
    lambdas = (0.1, 0.2, 0.3, 0.4)
    lm2 = InterpolatedLM(sam_counts, k=0.5, lambdas=lambdas)

    contexts = [
        ("<s>", "<s>", "<s>"),
        ("<s>", "sam", "i"),
        ("sam", "i", "do"),
        ("totally", "unseen", "context"),
    ]
    for ctx in contexts:
        dist = lm2.distribution(ctx)
        assert math.isclose(sum(dist.values()), 1.0, abs_tol=1e-9)
        for w in sam_counts.vocabulary:
            p_manual = (
                lambdas[0] * lm2.add_k_probability(w, ())
                + lambdas[1] * lm2.add_k_probability(w, ctx[-1:])
                + lambdas[2] * lm2.add_k_probability(w, ctx[-2:])
                + lambdas[3] * lm2.add_k_probability(w, ctx[-3:])
            )
            p_model = lm2.probability(w, ctx)
            assert p_model > 0.0
            assert math.isclose(p_model, p_manual, abs_tol=1e-12)
            assert math.isclose(dist[w], p_model, abs_tol=1e-12)


def test_lm2_positive_mass_for_zero_count_vocab_item() -> None:
    counts = NGramCounts.fit([["a", "b"]], ["a", "b", "z", "</s>"], order=4)
    lm2 = InterpolatedLM(counts, k=0.1, lambdas=(0.25, 0.25, 0.25, 0.25))
    p_z = lm2.probability("z", ("<s>", "<s>", "a"))
    assert p_z > 0.0
    assert math.isclose(sum(lm2.distribution(("<s>", "<s>", "a")).values()), 1.0, abs_tol=1e-9)


def test_lm2_invalid_hyperparameters_raise(sam_counts: NGramCounts) -> None:
    with pytest.raises(ValueError):
        InterpolatedLM(sam_counts, k=0.0)
    with pytest.raises(ValueError):
        InterpolatedLM(sam_counts, k=-0.5)
    with pytest.raises(ValueError):
        InterpolatedLM(sam_counts, k=1.0, lambdas=(0.5, 0.5))
    with pytest.raises(ValueError):
        InterpolatedLM(sam_counts, k=1.0, lambdas=(0.4, 0.4, 0.4, -0.2))
    with pytest.raises(ValueError):
        InterpolatedLM(sam_counts, k=1.0, lambdas=(0.2, 0.2, 0.2, 0.2))


def test_validation_grid_runner_logs_csv_and_picks_best(
    sam_counts: NGramCounts, sam_sentences: list[list[str]], tmp_path: Path
) -> None:
    out_csv = tmp_path / "validation_results.csv"
    res = run_validation_grid(
        counts=sam_counts,
        validation_sentences=sam_sentences,
        k_values=[0.01, 1.0],
        lambda_candidates=[
            {"id": "A", "weights": [0.25, 0.25, 0.25, 0.25]},
            {"id": "C", "weights": [0.05, 0.1, 0.25, 0.6]},
        ],
        output_csv=out_csv,
    )
    assert out_csv.exists()
    assert len(res["runs"]) == 4
    best = res["best"]
    assert best["status"] == "ok"
    assert best["val_tokens"] == 22
    assert best["perplexity"] == min(r["perplexity"] for r in res["runs"])


def test_lm2_short_empty_full_and_overlong_context_consistency(
    sam_counts: NGramCounts,
) -> None:
    """LM2 and LM1 normalize empty, short, full, and overlong contexts identically."""
    lm1 = BackoffLM(sam_counts, normalized=True)
    lm2 = InterpolatedLM(sam_counts, k=0.1, lambdas=(0.1, 0.2, 0.3, 0.4))

    pairs = [
        ((), ("<s>", "<s>", "<s>")),
        (("sam",), ("<s>", "<s>", "sam")),
        (("sam", "i"), ("<s>", "sam", "i")),
        (("extra", "sam", "i", "do"), ("sam", "i", "do")),
    ]
    for short_ctx, canonical_ctx in pairs:
        assert lm1._normalize_context(short_ctx) == lm2._normalize_context(short_ctx) == canonical_ctx
        d_short = lm2.distribution(short_ctx)
        d_canon = lm2.distribution(canonical_ctx)
        assert math.isclose(sum(d_short.values()), 1.0, abs_tol=1e-9)
        for w in sam_counts.vocabulary:
            assert math.isclose(d_short[w], d_canon[w], abs_tol=1e-12)
            assert math.isclose(
                lm2.probability(w, short_ctx), lm2.probability(w, canonical_ctx), abs_tol=1e-12
            )


def test_freeze_best_config_persists_winner(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"model": {"lm2": {"frozen": False}}}), encoding="utf-8")
    best_run = {
        "run_id": "R04",
        "k": 0.01,
        "lambda_id": "D",
        "lambda_1": 0.4,
        "lambda_2": 0.3,
        "lambda_3": 0.2,
        "lambda_4": 0.1,
        "perplexity": 181.356468,
    }
    freeze_best_config(cfg_path, best_run)
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["model"]["lm2"]["frozen"] is True
    assert saved["model"]["lm2"]["k"] == 0.01
    assert saved["model"]["lm2"]["lambdas"] == [0.4, 0.3, 0.2, 0.1]
    assert saved["model"]["lm2"]["selected_run_id"] == "R04"
