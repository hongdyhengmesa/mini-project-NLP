"""CLI orchestrator for I5GIC NLP Mini Project 1 (Statistical 4-gram LMs).

Subcommands:
    prepare   Collect English Wikipedia articles, split 70/10/20, fit train vocab, export splits
    train     Fit shared 1..4 gram counts on frozen training data and run smoke checks
    tune      Run 25-config validation grid search for LM2 and freeze best (k, lambdas)
    evaluate  Evaluate LM1 and frozen LM2 on identical held-out test tokens
    generate  Generate text from LM1, LM2, or both using identical prompts and seeds
    all       Run the complete end-to-end pipeline (prepare -> train -> tune -> evaluate -> generate)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.collector import collect
from src.data.preprocessing import (
    export_prepared_bundle,
    load_sentences_from_split,
    load_vocabulary,
    map_sentences,
    prepare,
    tokenize_text,
)
from src.evaluation.experiments import freeze_best_config, run_validation_grid
from src.evaluation.perplexity import evaluate_perplexity
from src.generation.generator import generate_detailed
from src.models.backoff import BackoffLM
from src.models.interpolation import InterpolatedLM
from src.models.ngram import NGramCounts

DEFAULT_CONFIG_PATH = "configs/config.json"


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_lm1(counts: NGramCounts, config: dict[str, Any]) -> BackoffLM:
    normalized = bool(config.get("model", {}).get("lm1", {}).get("normalized", True))
    return BackoffLM(counts=counts, normalized=normalized)


def _build_lm2(counts: NGramCounts, config: dict[str, Any]) -> InterpolatedLM:
    lm2_cfg = config.get("model", {}).get("lm2", {})
    return InterpolatedLM(
        counts=counts,
        k=float(lm2_cfg["k"]),
        lambdas=lm2_cfg["lambdas"],
    )


def _load_or_fit_counts(config: dict[str, Any]) -> NGramCounts:
    paths = config["paths"]
    counts_path = Path(paths["counts_path"])
    if counts_path.exists():
        return NGramCounts.load(counts_path)
    train_sents = load_sentences_from_split(Path(paths["processed_dir"]) / "train.json")
    vocab = load_vocabulary(paths["vocabulary_path"])
    tok_cfg = config["tokens"]
    counts = NGramCounts.fit(
        sentences=train_sents,
        vocabulary=vocab,
        order=int(config["model"]["order"]),
        bos_token=tok_cfg["bos"],
        eos_token=tok_cfg["eos"],
    )
    counts.save(counts_path)
    return counts


def cmd_prepare(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    t0 = time.perf_counter()
    allow_net = bool(getattr(args, "allow_network_recovery", False))
    print(f"[prepare] Collecting/loading {config['corpus']['target_articles']} Wikipedia articles...")
    articles = collect(
        config,
        force=args.force,
        allow_network_recovery=allow_net,
    )
    print(f"[prepare] Collected {len(articles)} unique eligible articles. Running preprocessing...")
    prepared = prepare(articles, config)
    checksums = export_prepared_bundle(prepared, config)
    elapsed = time.perf_counter() - t0

    stats = prepared["statistics"]
    print(f"[prepare] Completed in {elapsed:.2f}s | Vocab size: {stats['vocab_size']}")
    for split_name in ("train", "validation", "test"):
        s = stats["splits"][split_name]
        print(
            f"  - {split_name:10s}: {s['articles']:4d} articles ({s['article_pct']:5.2f}%), "
            f"{s['sentences']:6d} sents, {s['word_tokens']:7d} words ({s['token_pct']:5.2f}%), "
            f"UNK={s['unk_tokens']} ({s['unk_rate']*100:.2f}%)"
        )
    print(f"[prepare] Exported {len(checksums)} verified artifacts.")


def cmd_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = config["paths"]
    tok_cfg = config["tokens"]
    t0 = time.perf_counter()

    train_sents = load_sentences_from_split(Path(paths["processed_dir"]) / "train.json")
    vocab = load_vocabulary(paths["vocabulary_path"])
    counts = NGramCounts.fit(
        sentences=train_sents,
        vocabulary=vocab,
        order=int(config["model"]["order"]),
        bos_token=tok_cfg["bos"],
        eos_token=tok_cfg["eos"],
    )
    counts.save(paths["counts_path"])
    elapsed = time.perf_counter() - t0

    summary = counts.summary()
    print(f"[train] Fitted shared 1-4 gram counts in {elapsed:.2f}s -> {paths['counts_path']}")
    for key, val in summary.items():
        print(f"  - {key}: {val:,}")

    # Smoke-check both models on the first 50 training sentences.
    sample_sents = train_sents[:50]
    lm1 = _build_lm1(counts, config)
    lm2 = _build_lm2(counts, config)
    m1 = evaluate_perplexity(lm1, sample_sents)
    m2 = evaluate_perplexity(lm2, sample_sents)
    print(
        f"[train] Smoke check (50 train sents, N={m1['target_tokens']}): "
        f"LM1 PP={m1['perplexity']:.4f} | LM2(default) PP={m2['perplexity']:.4f}"
    )


def cmd_tune(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = config["paths"]
    tuning_cfg = config["tuning"]
    counts = _load_or_fit_counts(config)
    val_sents = load_sentences_from_split(Path(paths["processed_dir"]) / "validation.json")
    out_csv = Path(paths["results_dir"]) / "validation_results.csv"

    print(
        f"[tune] Running {len(tuning_cfg['k_values']) * len(tuning_cfg['lambda_candidates'])} "
        f"LM2 configurations on validation split ({len(val_sents):,} sentences)..."
    )
    t0 = time.perf_counter()
    res = run_validation_grid(
        counts=counts,
        validation_sentences=val_sents,
        k_values=tuning_cfg["k_values"],
        lambda_candidates=tuning_cfg["lambda_candidates"],
        output_csv=out_csv,
    )
    elapsed = time.perf_counter() - t0
    best = res["best"]
    print(f"[tune] Completed {len(res['runs'])} runs in {elapsed:.2f}s -> {out_csv}")
    print(
        f"[tune] Best validation run: {best['run_id']} | k={best['k']} | "
        f"lambda_{best['lambda_id']}=({best['lambda_1']}, {best['lambda_2']}, "
        f"{best['lambda_3']}, {best['lambda_4']}) | val_tokens={best['val_tokens']:,} | "
        f"val_PP={best['perplexity']:.4f}"
    )

    if not args.no_freeze:
        freeze_best_config(args.config, best)
        print(f"[tune] Frozen best LM2 settings into {args.config}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = config["paths"]
    counts = _load_or_fit_counts(config)
    tok_cfg = config["tokens"]

    lm1_norm = not getattr(args, "lm1_raw", False)
    lm1 = BackoffLM(counts=counts, normalized=lm1_norm) if getattr(args, "lm1_raw", False) else _build_lm1(counts, config)
    lm2 = _build_lm2(counts, config)

    # Ad-hoc evaluation mode for live teacher testing on custom text or a text file.
    custom_text = getattr(args, "text", None)
    custom_file = getattr(args, "text_file", None)
    if custom_text is not None or custom_file is not None:
        raw_text = (
            Path(custom_file).read_text(encoding="utf-8")
            if custom_file is not None
            else str(custom_text)
        )
        raw_sents = tokenize_text(
            raw_text,
            bos_token=tok_cfg["bos"],
            eos_token=tok_cfg["eos"],
            unk_token=tok_cfg["unk"],
        )
        mapped_sents = map_sentences(
            raw_sents,
            counts.vocabulary,
            unk_token=tok_cfg["unk"],
            eos_token=tok_cfg["eos"],
            bos_token=tok_cfg["bos"],
        )
        m1 = evaluate_perplexity(lm1, mapped_sents)
        m2 = evaluate_perplexity(lm2, mapped_sents)
        print(f"[evaluate-custom] Sentences: {len(mapped_sents)} | Identical targets (N): {m1['target_tokens']}")
        print(f"[evaluate-custom] Mapped tokens: {mapped_sents}")
        print(f"  - LM1 ({lm1.convention}) PP: {m1['perplexity']:.4f} (zero_probs={m1['zero_prob_tokens']})")
        print(f"  - LM2 (k={lm2.k}, lambdas={list(lm2.lambdas)}) PP: {m2['perplexity']:.4f}")
        return

    test_sents = load_sentences_from_split(Path(paths["processed_dir"]) / "test.json")

    print(f"[evaluate] Evaluating LM1 ({lm1.convention}) on test split ({len(test_sents):,} sentences)...")
    t0 = time.perf_counter()
    lm1_metrics = evaluate_perplexity(lm1, test_sents)
    lm1_time = time.perf_counter() - t0

    print(
        f"[evaluate] Evaluating LM2 (k={lm2.k}, lambdas={list(lm2.lambdas)}) "
        f"on identical test split..."
    )
    t1 = time.perf_counter()
    lm2_metrics = evaluate_perplexity(lm2, test_sents)
    lm2_time = time.perf_counter() - t1

    assert (
        lm1_metrics["target_tokens"] == lm2_metrics["target_tokens"]
    ), "LM1 and LM2 must be evaluated on identical test token counts!"

    # Also report optional LM1 raw backoff score comparison for transparency if requested.
    lm1_raw = BackoffLM(counts=counts, normalized=False)
    lm1_raw_metrics = evaluate_perplexity(lm1_raw, test_sents)

    result_payload = {
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_version": config["corpus"]["corpus_version"],
        "split_seed": config["corpus"]["split_seed"],
        "vocab_size": counts.vocab_size,
        "test_sentences": lm1_metrics["sentence_count"],
        "test_target_tokens_with_eos": lm1_metrics["target_tokens"],
        "identical_test_tokens_verified": (
            lm1_metrics["target_tokens"] == lm2_metrics["target_tokens"]
        ),
        "lm1": {
            "convention": lm1.convention,
            "normalized": lm1.normalized,
            "test_perplexity": round(lm1_metrics["perplexity"], 6),
            "avg_neg_log_prob": round(lm1_metrics["avg_neg_log_prob"], 6),
            "zero_prob_tokens": lm1_metrics["zero_prob_tokens"],
            "runtime_sec": round(lm1_time, 4),
        },
        "lm1_raw_reference_non_normalized": {
            "convention": lm1_raw.convention,
            "note": "Non-normalized raw backoff scores; reported for transparency only (does not sum to 1).",
            "raw_score_exp_neg_avg_log": round(lm1_raw_metrics["perplexity"], 6),
            "zero_prob_tokens": lm1_raw_metrics["zero_prob_tokens"],
        },
        "lm2": {
            "k": lm2.k,
            "lambdas": list(lm2.lambdas),
            "selected_run_id": config["model"]["lm2"].get("selected_run_id"),
            "selected_lambda_id": config["model"]["lm2"].get("selected_lambda_id"),
            "validation_perplexity": config["model"]["lm2"].get("validation_perplexity"),
            "frozen": config["model"]["lm2"].get("frozen", False),
            "test_perplexity": round(lm2_metrics["perplexity"], 6),
            "avg_neg_log_prob": round(lm2_metrics["avg_neg_log_prob"], 6),
            "zero_prob_tokens": lm2_metrics["zero_prob_tokens"],
            "runtime_sec": round(lm2_time, 4),
        },
    }

    out_path = Path(paths["results_dir"]) / "test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result_payload, indent=2) + "\n", encoding="utf-8")

    print(f"[evaluate] Saved final test results -> {out_path}")
    print(f"  - Identical test targets (N): {lm1_metrics['target_tokens']:,}")
    print(f"  - LM1 ({lm1.convention}) Test PP: {lm1_metrics['perplexity']:.4f} ({lm1_time:.2f}s)")
    print(f"  - LM2 (k={lm2.k}, lambdas={list(lm2.lambdas)}) Test PP: {lm2_metrics['perplexity']:.4f} ({lm2_time:.2f}s)")


def cmd_generate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    counts = _load_or_fit_counts(config)
    lm1 = _build_lm1(counts, config)
    lm2 = _build_lm2(counts, config)

    gen_cfg = config.get("generation", {})
    seed = args.seed if args.seed is not None else int(gen_cfg.get("seed", 42))
    max_tokens = (
        args.max_tokens if args.max_tokens is not None else int(gen_cfg.get("max_tokens", 50))
    )
    unk_token = config["tokens"]["unk"]

    if args.save_samples:
        prompts = gen_cfg.get("prompts", ["Cambodia is", "The history of", ""])
        lines: list[str] = [
            "================================================================================",
            "Statistical 4-gram Language Models — Paired Generated Text Samples",
            f"Corpus Version: {config['corpus']['corpus_version']} | Seed: {seed} | Max Tokens: {max_tokens}",
            f"LM1 Convention: {lm1.convention}",
            f"LM2 Frozen Settings: k={lm2.k}, lambdas={list(lm2.lambdas)} (Run {config['model']['lm2'].get('selected_run_id')})",
            "Display Policy: BOS (<s>) and EOS (</s>) hidden; <UNK> retained visibly.",
            "================================================================================",
            "",
        ]
        for idx, prompt in enumerate(prompts, start=1):
            sample_seed = seed + (idx - 1)
            label = repr(prompt) if prompt else '"" (empty prompt)'
            res1 = generate_detailed(lm1, prompt=prompt, max_tokens=max_tokens, seed=sample_seed, unk_token=unk_token)
            res2 = generate_detailed(lm2, prompt=prompt, max_tokens=max_tokens, seed=sample_seed, unk_token=unk_token)
            lines.extend(
                [
                    f"--- Sample {idx} | Prompt: {label} | Seed: {sample_seed} ---",
                    f"[LM1 | generated={res1['num_generated']} | stop={res1['stop_reason']}]",
                    res1["text"],
                    "",
                    f"[LM2 | generated={res2['num_generated']} | stop={res2['stop_reason']}]",
                    res2["text"],
                    "",
                ]
            )
        out_path = Path(config["paths"]["results_dir"]) / "generated_samples.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"[generate] Saved paired samples ({len(prompts)} prompts) -> {out_path}")
        print("\n".join(lines))
        return

    prompt = args.prompt if args.prompt is not None else ""
    targets = ["lm1", "lm2"] if args.model == "both" else [args.model]
    for name in targets:
        model = lm1 if name == "lm1" else lm2
        res = generate_detailed(model, prompt=prompt, max_tokens=max_tokens, seed=seed, unk_token=unk_token)
        print(
            f"[{name.upper()} | prompt={prompt!r} | seed={seed} | "
            f"generated={res['num_generated']} | stop={res['stop_reason']}]"
        )
        print(res["text"])
        print()


def cmd_all(args: argparse.Namespace) -> None:
    cmd_prepare(args)
    cmd_train(args)
    args.no_freeze = False
    cmd_tune(args)
    cmd_evaluate(args)
    args.save_samples = True
    args.model = "both"
    args.prompt = None
    args.seed = None
    args.max_tokens = None
    cmd_generate(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="I5GIC NLP Mini Project 1 — Statistical 4-gram Language Models CLI",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path to JSON config file (default: configs/config.json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Collect Wikipedia corpus, split 70/10/20, and preprocess")
    p_prep.add_argument("--force", action="store_true", help="Re-fetch Wikipedia articles ignoring saved manifest")
    p_prep.add_argument(
        "--allow-network-recovery",
        action="store_true",
        help="Explicit opt-in: allow revision-level MediaWiki API recovery if frozen archive is missing",
    )
    p_prep.set_defaults(func=cmd_prepare)

    p_train = sub.add_parser("train", help="Fit shared 1-4 gram counts on training split")
    p_train.set_defaults(func=cmd_train)

    p_tune = sub.add_parser("tune", help="Run 25-config validation tuning grid for LM2")
    p_tune.add_argument("--no-freeze", action="store_true", help="Do not update configs/config.json with winner")
    p_tune.set_defaults(func=cmd_tune)

    p_eval = sub.add_parser("evaluate", help="Evaluate LM1 and frozen LM2 on held-out test set or custom text")
    p_eval.add_argument("--text", default=None, help="Evaluate perplexity on a custom text string (live demo)")
    p_eval.add_argument("--text-file", default=None, help="Evaluate perplexity on a custom plain-text file")
    p_eval.add_argument("--lm1-raw", action="store_true", help="Use raw unnormalized LM1 backoff scores")
    p_eval.set_defaults(func=cmd_evaluate)

    p_gen = sub.add_parser("generate", help="Generate text from LM1, LM2, or both")
    p_gen.add_argument("--model", choices=["lm1", "lm2", "both"], default="both")
    p_gen.add_argument("--prompt", default="", help="Prompt text (may be empty)")
    p_gen.add_argument("--seed", type=int, default=None, help="Random seed (default from config)")
    p_gen.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens to generate")
    p_gen.add_argument(
        "--save-samples",
        action="store_true",
        help="Generate paired samples for all configured prompts and save to results/generated_samples.txt",
    )
    p_gen.set_defaults(func=cmd_generate)

    p_all = sub.add_parser("all", help="Run complete end-to-end pipeline")
    p_all.add_argument("--force", action="store_true", help="Re-fetch Wikipedia articles ignoring saved manifest")
    p_all.add_argument(
        "--allow-network-recovery",
        action="store_true",
        help="Explicit opt-in: allow revision-level MediaWiki API recovery if frozen archive is missing",
    )
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
