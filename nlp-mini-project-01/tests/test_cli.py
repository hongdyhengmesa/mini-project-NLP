"""Offline CLI integration tests for main.py subcommands."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

import main as cli
from src.data.collector import normalize_for_hash, sha256_file, sha256_text


def _build_offline_workspace(tmp_path: Path) -> Path:
    """Create a self-contained temp config + frozen 10-article raw snapshot."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_articles = []

    for i in range(1, 11):
        text = (
            f"Statistical language models estimate token probabilities in English prose. "
            f"A four-gram model uses three previous words to predict the next word in article {i}. "
            f"Validation tuning selects smoothing hyperparameters before test evaluation. "
            f"RareMarker{i} occurs only once."
        )
        raw_file = raw_dir / f"{100 + i}.txt"
        raw_file.write_text(text, encoding="utf-8")
        manifest_articles.append(
            {
                "article_id": str(100 + i),
                "title": f"Sample Article {i}",
                "source_url": f"https://en.wikipedia.org/w/index.php?oldid={500 + i}",
                "revision_id": str(500 + i),
                "retrieved_at": "2026-12-25T09:00:00Z",
                "raw_path": raw_file.as_posix(),
                "raw_sha256": sha256_text(text),
                "normalized_sha256": sha256_text(normalize_for_hash(text)),
            }
        )

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "corpus_version": "cli-test-10-v1",
                "source": "mock_snapshot",
                "articles": manifest_articles,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cfg = {
        "corpus": {
            "corpus_version": "cli-test-10-v1",
            "source": "mock_snapshot",
            "target_articles": 10,
            "min_chars": 50,
            "split_seed": 42,
            "train_ratio": 0.7,
            "val_ratio": 0.1,
            "test_ratio": 0.2,
            "vocab_size": 100,
            "min_freq": 2,
        },
        "tokens": {"bos": "<s>", "eos": "</s>", "unk": "<UNK>"},
        "model": {
            "order": 4,
            "lm1": {"normalized": True},
            "lm2": {"k": 0.1, "lambdas": [0.25, 0.25, 0.25, 0.25], "frozen": False},
        },
        "tuning": {
            "k_values": [0.01, 0.5],
            "lambda_candidates": [
                {"id": "A", "weights": [0.25, 0.25, 0.25, 0.25]},
                {"id": "D", "weights": [0.4, 0.3, 0.2, 0.1]},
            ],
        },
        "generation": {
            "seed": 42,
            "max_tokens": 12,
            "prompts": ["Statistical language", ""],
        },
        "paths": {
            "raw_dir": raw_dir.as_posix(),
            "manifest_path": manifest_path.as_posix(),
            "corpus_archive_path": (tmp_path / "data" / "snapshots" / "corpus-v1.zip").as_posix(),
            "processed_dir": (tmp_path / "data" / "processed").as_posix(),
            "vocabulary_path": (tmp_path / "data" / "vocabulary.json").as_posix(),
            "counts_path": (tmp_path / "data" / "counts.pkl").as_posix(),
            "results_dir": (tmp_path / "results").as_posix(),
        },
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def test_cli_full_pipeline_all_and_ad_hoc_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _build_offline_workspace(tmp_path)

    # 1. Run complete `all` subcommand offline using frozen local snapshot.
    assert cli.main(["--config", str(cfg_path), "all"]) == 0
    out = capsys.readouterr().out
    assert "[prepare]" in out
    assert "[train]" in out
    assert "[tune]" in out
    assert "[evaluate]" in out
    assert "[generate]" in out

    # Verify generated artifacts exist and config was frozen.
    results_dir = tmp_path / "results"
    assert (results_dir / "corpus_statistics.json").exists()
    assert (results_dir / "validation_results.csv").exists()
    assert (results_dir / "test_results.json").exists()
    assert (results_dir / "generated_samples.txt").exists()

    frozen_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert frozen_cfg["model"]["lm2"]["frozen"] is True

    test_res = json.loads((results_dir / "test_results.json").read_text(encoding="utf-8"))
    assert test_res["identical_test_tokens_verified"] is True
    assert test_res["test_target_tokens_with_eos"] > 0

    # 2. Test ad-hoc `evaluate --text` and `--lm1-raw`.
    assert (
        cli.main(
            [
                "--config",
                str(cfg_path),
                "evaluate",
                "--text",
                "Statistical language models. UnknownWordXYZ here.",
            ]
        )
        == 0
    )
    eval_out = capsys.readouterr().out
    assert "[evaluate-custom] Sentences: 2" in eval_out
    assert "<UNK>" in eval_out

    assert (
        cli.main(
            [
                "--config",
                str(cfg_path),
                "evaluate",
                "--text",
                "Statistical language models.",
                "--lm1-raw",
            ]
        )
        == 0
    )
    raw_out = capsys.readouterr().out
    assert "raw_unnormalized_backoff" in raw_out

    # 3. Test `evaluate --text-file`.
    sample_txt = tmp_path / "teacher.txt"
    sample_txt.write_text("Validation tuning selects hyperparameters.", encoding="utf-8")
    assert (
        cli.main(
            ["--config", str(cfg_path), "evaluate", "--text-file", str(sample_txt)]
        )
        == 0
    )
    file_out = capsys.readouterr().out
    assert "[evaluate-custom] Sentences: 1" in file_out

    # 4. Test single-model `generate` CLI flags and deterministic seed.
    assert (
        cli.main(
            [
                "--config",
                str(cfg_path),
                "generate",
                "--model",
                "both",
                "--prompt",
                "Statistical language",
                "--seed",
                "7",
                "--max-tokens",
                "10",
            ]
        )
        == 0
    )
    gen1 = capsys.readouterr().out
    assert "[LM1" in gen1 and "[LM2" in gen1

    assert (
        cli.main(
            [
                "--config",
                str(cfg_path),
                "generate",
                "--model",
                "both",
                "--prompt",
                "Statistical language",
                "--seed",
                "7",
                "--max-tokens",
                "10",
            ]
        )
        == 0
    )
    gen2 = capsys.readouterr().out
    assert gen1 == gen2


def test_cli_strict_archive_restoration_and_opt_in_network_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _build_offline_workspace(tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    archive_path = snap_dir / "corpus-v1.zip"

    # Pack all 10 raw files into corpus-v1.zip + .sha256, then delete all raw .txt files.
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ATTRIBUTION.txt", b"CC BY-SA 4.0")
        for txt_file in sorted(raw_dir.glob("*.txt")):
            zf.writestr(txt_file.name, txt_file.read_bytes())
    Path(f"{archive_path}.sha256").write_text(
        f"{sha256_file(archive_path)}  corpus-v1.zip\n", encoding="utf-8"
    )
    for txt_file in raw_dir.glob("*.txt"):
        txt_file.unlink()
    assert list(raw_dir.glob("*.txt")) == []

    # 1. Default strict `main.py prepare` restores all 10 files offline from archive.
    assert cli.main(["--config", str(cfg_path), "prepare"]) == 0
    prep_out = capsys.readouterr().out
    assert "Byte-identical offline restoration" in prep_out
    assert len(list(raw_dir.glob("*.txt"))) == 10

    # 2. Remove raw files AND archive -> default strict mode MUST fail explicitly.
    for txt_file in raw_dir.glob("*.txt"):
        txt_file.unlink()
    archive_path.unlink()
    with pytest.raises(FileNotFoundError, match="--allow-network-recovery"):
        cli.main(["--config", str(cfg_path), "prepare"])

    # 3. Explicit `--allow-network-recovery` passes allow_network_recovery=True to collect().
    recorded_calls: list[bool] = []
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))

    def fake_collect(config, force=False, allow_network_recovery=False, **kwargs):
        recorded_calls.append(allow_network_recovery)
        return [
            {
                "id": a["article_id"],
                "article_id": a["article_id"],
                "title": a["title"],
                "source_url": a["source_url"],
                "text": (
                    f"Statistical language models estimate probabilities in English prose for doc {a['article_id']}. "
                    f"Validation selects smoothing parameters cleanly in sample {a['article_id']}."
                ),
            }
            for a in manifest["articles"]
        ]

    monkeypatch.setattr(cli, "collect", fake_collect)
    assert cli.main(["--config", str(cfg_path), "prepare", "--allow-network-recovery"]) == 0
    assert recorded_calls == [True]
