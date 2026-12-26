"""Validation hyperparameter grid search for LM2 (add-k and interpolation weights).

Evaluates all candidate (k, lambda_1..lambda_4) configurations on validation data
ONLY, logs every run to CSV, and selects the lowest validation perplexity
(breaking ties by configuration run_id).
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

from src.evaluation.perplexity import evaluate_perplexity
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts

CSV_FIELDNAMES = [
    "run_id",
    "k",
    "lambda_id",
    "lambda_1",
    "lambda_2",
    "lambda_3",
    "lambda_4",
    "val_tokens",
    "perplexity",
    "runtime_sec",
    "status",
]


def run_validation_grid(
    counts: NGramCounts,
    validation_sentences: Sequence[Sequence[str]],
    k_values: Sequence[float],
    lambda_candidates: Sequence[dict[str, Any]],
    output_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run grid search over (k, lambdas) on validation sentences.

    Args:
        counts: Shared training NGramCounts.
        validation_sentences: Unpadded mapped validation sentences.
        k_values: Candidate add-k smoothing values (> 0).
        lambda_candidates: List of dicts ``{"id": "A", "weights": [l1, l2, l3, l4]}``.
        output_csv: Optional path to write ``validation_results.csv``.

    Returns:
        Dict with ``runs`` (list of row dicts) and ``best`` (winning row dict).
    """
    if not k_values:
        raise ValueError("k_values must not be empty.")
    if not lambda_candidates:
        raise ValueError("lambda_candidates must not be empty.")
    if not validation_sentences:
        raise ValueError("validation_sentences must not be empty.")

    rows: list[dict[str, Any]] = []
    run_idx = 0

    for k in k_values:
        for cand in lambda_candidates:
            run_idx += 1
            run_id = f"R{run_idx:02d}"
            lam_id = str(cand["id"])
            weights = [float(w) for w in cand["weights"]]
            t0 = time.perf_counter()
            try:
                model = InterpolatedLM(counts=counts, k=float(k), lambdas=weights)
                metrics = evaluate_perplexity(model, validation_sentences)
                elapsed = time.perf_counter() - t0
                pp = metrics["perplexity"]
                status = "ok" if math.isfinite(pp) else "infinite"
                row = {
                    "run_id": run_id,
                    "k": float(k),
                    "lambda_id": lam_id,
                    "lambda_1": weights[0],
                    "lambda_2": weights[1],
                    "lambda_3": weights[2],
                    "lambda_4": weights[3],
                    "val_tokens": metrics["target_tokens"],
                    "perplexity": round(pp, 6) if math.isfinite(pp) else pp,
                    "runtime_sec": round(elapsed, 4),
                    "status": status,
                }
            except Exception as exc:  # pragma: no cover - defensive logging
                elapsed = time.perf_counter() - t0
                row = {
                    "run_id": run_id,
                    "k": float(k),
                    "lambda_id": lam_id,
                    "lambda_1": weights[0],
                    "lambda_2": weights[1],
                    "lambda_3": weights[2],
                    "lambda_4": weights[3],
                    "val_tokens": 0,
                    "perplexity": float("inf"),
                    "runtime_sec": round(elapsed, 4),
                    "status": f"error: {exc}",
                }
            rows.append(row)

    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    valid_rows = [r for r in rows if r["status"] == "ok"]
    if not valid_rows:
        raise RuntimeError("No valid finite validation runs completed.")

    # Select lowest validation perplexity; break ties deterministically by run_id.
    best = min(valid_rows, key=lambda r: (float(r["perplexity"]), r["run_id"]))
    return {"runs": rows, "best": best}


def freeze_best_config(
    config_path: str | Path,
    best_run: dict[str, Any],
) -> dict[str, Any]:
    """Persist winning validation LM2 hyperparameters to config.json and mark frozen."""
    cfg_file = Path(config_path)
    config = json.loads(cfg_file.read_text(encoding="utf-8"))
    config.setdefault("model", {}).setdefault("lm2", {})
    config["model"]["lm2"]["k"] = float(best_run["k"])
    config["model"]["lm2"]["lambdas"] = [
        float(best_run["lambda_1"]),
        float(best_run["lambda_2"]),
        float(best_run["lambda_3"]),
        float(best_run["lambda_4"]),
    ]
    config["model"]["lm2"]["selected_run_id"] = str(best_run["run_id"])
    config["model"]["lm2"]["selected_lambda_id"] = str(best_run["lambda_id"])
    config["model"]["lm2"]["validation_perplexity"] = float(best_run["perplexity"])
    config["model"]["lm2"]["frozen"] = True
    cfg_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config
