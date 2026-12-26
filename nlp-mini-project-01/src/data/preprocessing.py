"""Corpus cleaning, article splitting, NLTK tokenization, and vocabulary mapping.

Enforces strict separation of splits:
- Deduplicate and split by article (70/10/20) with fixed seed BEFORE vocabulary fitting.
- Fit prediction vocabulary on training data only (capped, freq >= min_freq, reserving
  <UNK> and </s>; <s> is context-only and excluded from prediction vocabulary).
- Guarantee a positive training <UNK> count so <UNK> receives probability mass.
- Export unpadded mapped sentences; padding is performed once by the count/eval engine.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import nltk
from nltk.tokenize import TreebankWordTokenizer

DEFAULT_BOS = "<s>"
DEFAULT_EOS = "</s>"
DEFAULT_UNK = "<UNK>"
_TREEBANK = TreebankWordTokenizer()
_ESCAPE_PREFIX = "__lit__"


def ensure_nltk_punkt() -> None:
    """Ensure NLTK English Punkt sentence tokenizer data is available."""
    local_nltk_dir = Path(__file__).resolve().parents[2] / ".venv" / "nltk_data"
    if local_nltk_dir.exists() and str(local_nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(local_nltk_dir))
    for resource in ("tokenizers/punkt_tab/english", "tokenizers/punkt/english.pickle"):
        try:
            nltk.data.find(resource)
            return
        except LookupError:
            continue
    raise LookupError(
        "NLTK Punkt sentence tokenizer data not found. "
        "Run: python -m nltk.downloader punkt_tab"
    )


def clean_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse redundant whitespace."""
    if not isinstance(text, str):
        raise ValueError("Article text must be a string.")
    text = unicodedata.normalize("NFC", text)
    # Remove MediaWiki section-heading markers if any survived.
    text = re.sub(r"={2,}\s*([^=]+?)\s*={2,}", r"\1.", text)
    # Collapse whitespace while preserving paragraph sentence boundaries.
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def escape_reserved_token(
    token: str,
    bos_token: str = DEFAULT_BOS,
    eos_token: str = DEFAULT_EOS,
    unk_token: str = DEFAULT_UNK,
) -> str:
    """Escape literal occurrences of reserved special tokens before vocabulary mapping."""
    reserved_lower = {bos_token.lower(), eos_token.lower(), unk_token.lower()}
    if token.lower() in reserved_lower:
        return f"{_ESCAPE_PREFIX}{token}"
    return token


def tokenize_text(
    text: str,
    bos_token: str = DEFAULT_BOS,
    eos_token: str = DEFAULT_EOS,
    unk_token: str = DEFAULT_UNK,
) -> list[list[str]]:
    """Segment prose into sentences with NLTK Punkt and tokenize with Treebank.

    Lowercases tokens, retains punctuation, escapes literal reserved spellings,
    and discards empty sentences.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    ensure_nltk_punkt()

    sentences: list[list[str]] = []
    for paragraph in cleaned.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sent in nltk.sent_tokenize(paragraph, language="english"):
            raw_tokens = _TREEBANK.tokenize(sent)
            tokens = [
                escape_reserved_token(
                    tok.lower(),
                    bos_token=bos_token,
                    eos_token=eos_token,
                    unk_token=unk_token,
                )
                for tok in raw_tokens
                if tok.strip()
            ]
            if tokens:
                sentences.append(tokens)
    return sentences


def tokenize_prompt(
    prompt: str,
    vocabulary: Iterable[str],
    bos_token: str = DEFAULT_BOS,
    eos_token: str = DEFAULT_EOS,
    unk_token: str = DEFAULT_UNK,
) -> list[str]:
    """Tokenize and map a generation prompt using the frozen training vocabulary.

    Applies the exact same NLTK Punkt sentence segmentation and
    TreebankWordTokenizer pipeline as ``tokenize_text`` so multi-sentence
    prompts split punctuation consistently with training sentences.
    """
    if not prompt or not prompt.strip():
        return []
    vocab_set = set(vocabulary)
    lexical_vocab = vocab_set - {bos_token, eos_token}
    sentences = tokenize_text(
        prompt,
        bos_token=bos_token,
        eos_token=eos_token,
        unk_token=unk_token,
    )
    return [
        tok if tok in lexical_vocab else unk_token
        for sent in sentences
        for tok in sent
    ]


def split_articles(
    articles: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate by ID and normalized text, then split deterministically by article."""
    if not articles:
        raise ValueError("Cannot split an empty article collection.")
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1.0.")
    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios must be non-negative with positive train_ratio.")

    # Sort deterministically by numeric ID if possible, else string ID.
    def _sort_key(art: dict[str, Any]) -> tuple[int, Any]:
        art_id = str(art.get("id", art.get("article_id", "")))
        return (0, int(art_id)) if art_id.isdigit() else (1, art_id)

    sorted_articles = sorted(articles, key=_sort_key)

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    unique_articles: list[dict[str, Any]] = []
    for art in sorted_articles:
        art_id = str(art.get("id", art.get("article_id", "")))
        if not art_id:
            raise ValueError("Every article must have an 'id' or 'article_id'.")
        text = clean_text(str(art.get("text", "")))
        norm_hash = art.get("normalized_sha256") or hashlib.sha256(
            re.sub(r"\s+", " ", text).encode("utf-8")
        ).hexdigest()
        if art_id in seen_ids or norm_hash in seen_hashes:
            continue
        seen_ids.add(art_id)
        seen_hashes.add(norm_hash)
        unique_articles.append(art)

    n = len(unique_articles)
    rng = random.Random(seed)
    shuffled = list(unique_articles)
    rng.shuffle(shuffled)

    n_train = math.floor(train_ratio * n)
    n_val = math.floor(val_ratio * n)
    if n >= 3:
        n_train = max(1, n_train)
        if val_ratio > 0:
            n_val = max(1, n_val)
    n_test = n - n_train - n_val
    if n >= 3 and test_ratio > 0 and n_test <= 0:
        n_train -= 1
        n_test = 1

    splits = {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    # Verify strict disjointness of article IDs across splits.
    train_ids = {str(a.get("id", a.get("article_id"))) for a in splits["train"]}
    val_ids = {str(a.get("id", a.get("article_id"))) for a in splits["validation"]}
    test_ids = {str(a.get("id", a.get("article_id"))) for a in splits["test"]}
    assert train_ids.isdisjoint(val_ids), "Train and validation article IDs overlap!"
    assert train_ids.isdisjoint(test_ids), "Train and test article IDs overlap!"
    assert val_ids.isdisjoint(test_ids), "Validation and test article IDs overlap!"

    return splits


def build_vocabulary(
    train_sentences: list[list[str]],
    vocab_size: int = 10000,
    min_freq: int = 2,
    unk_token: str = DEFAULT_UNK,
    eos_token: str = DEFAULT_EOS,
    bos_token: str = DEFAULT_BOS,
) -> list[str]:
    """Fit prediction vocabulary on training sentences only.

    Reserves 2 slots for ``unk_token`` and ``eos_token`` (``bos_token`` is context-only).
    Ranks lexical types by descending frequency, breaking ties by Unicode order.
    Ensures at least one training occurrence maps to ``unk_token`` when possible.
    """
    if vocab_size < 3:
        raise ValueError("vocab_size must be at least 3 (lexical + UNK + EOS).")
    if min_freq < 1:
        raise ValueError("min_freq must be at least 1.")

    counts: Counter[str] = Counter()
    for sent in train_sentences:
        for tok in sent:
            if tok in {bos_token, eos_token, unk_token}:
                continue
            counts[tok] += 1

    if not counts:
        raise ValueError("Cannot build vocabulary from an empty training corpus.")

    max_lexical_slots = vocab_size - 2
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    eligible = [tok for tok, freq in ranked if freq >= min_freq][:max_lexical_slots]

    # Ensure positive training UNK count: if every training type survived,
    # withhold the lowest-ranked training type (when >1 distinct types exist).
    if len(eligible) == len(ranked) and len(eligible) > 1:
        eligible = eligible[:-1]

    vocabulary = list(eligible) + [unk_token, eos_token]
    assert bos_token not in vocabulary, "BOS must never be in prediction vocabulary."
    return vocabulary


def map_sentences(
    sentences: list[list[str]],
    vocabulary: Iterable[str],
    unk_token: str = DEFAULT_UNK,
    eos_token: str = DEFAULT_EOS,
    bos_token: str = DEFAULT_BOS,
) -> list[list[str]]:
    """Map tokens outside the training lexical vocabulary to ``unk_token``."""
    lexical_vocab = set(vocabulary) - {unk_token, eos_token, bos_token}
    return [
        [tok if tok in lexical_vocab else unk_token for tok in sent]
        for sent in sentences
        if sent
    ]


def _extract_article_record(
    article: dict[str, Any], mapped_sentences: list[list[str]]
) -> dict[str, Any]:
    art_id = str(article.get("id", article.get("article_id", "")))
    return {
        "id": art_id,
        "title": str(article.get("title", "")),
        "source_url": str(article.get("source_url", "")),
        "sentences": mapped_sentences,
    }


def _split_stats(
    records: list[dict[str, Any]], unk_token: str
) -> dict[str, Any]:
    sentence_count = sum(len(r["sentences"]) for r in records)
    word_tokens = sum(len(s) for r in records for s in r["sentences"])
    unk_tokens = sum(
        1 for r in records for s in r["sentences"] for t in s if t == unk_token
    )
    # Prediction targets include 1 EOS per sentence.
    target_tokens = word_tokens + sentence_count
    return {
        "articles": len(records),
        "sentences": sentence_count,
        "word_tokens": word_tokens,
        "target_tokens_with_eos": target_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": round(unk_tokens / word_tokens, 6) if word_tokens > 0 else 0.0,
    }


def prepare(
    articles: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    """Run the full preprocessing pipeline: split -> tokenize -> fit vocab -> map.

    Args:
        articles: List of raw article dicts (must contain ``id`` and ``text``).
        config: Full project configuration dict.

    Returns:
        Dict with keys ``train``, ``validation``, ``test`` (lists of processed
        article dicts with unpadded mapped ``sentences``), ``vocabulary``
        (ordered list of prediction tokens), ``statistics``, and ``split_map``.
    """
    corpus_cfg = config.get("corpus", {})
    tok_cfg = config.get("tokens", {})

    seed = int(corpus_cfg.get("split_seed", 42))
    train_ratio = float(corpus_cfg.get("train_ratio", 0.7))
    val_ratio = float(corpus_cfg.get("val_ratio", 0.1))
    test_ratio = float(corpus_cfg.get("test_ratio", 0.2))
    vocab_size = int(corpus_cfg.get("vocab_size", 10000))
    min_freq = int(corpus_cfg.get("min_freq", 2))

    bos_token = tok_cfg.get("bos", DEFAULT_BOS)
    eos_token = tok_cfg.get("eos", DEFAULT_EOS)
    unk_token = tok_cfg.get("unk", DEFAULT_UNK)

    raw_splits = split_articles(
        articles,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    # Tokenize each split independently.
    tokenized_splits: dict[str, list[tuple[dict[str, Any], list[list[str]]]]] = {}
    for split_name, split_arts in raw_splits.items():
        tokenized_splits[split_name] = [
            (
                art,
                tokenize_text(
                    str(art.get("text", "")),
                    bos_token=bos_token,
                    eos_token=eos_token,
                    unk_token=unk_token,
                ),
            )
            for art in split_arts
        ]

    # Fit vocabulary on training sentences ONLY.
    train_raw_sentences = [
        sent for _, sents in tokenized_splits["train"] for sent in sents
    ]
    vocabulary = build_vocabulary(
        train_raw_sentences,
        vocab_size=vocab_size,
        min_freq=min_freq,
        unk_token=unk_token,
        eos_token=eos_token,
        bos_token=bos_token,
    )

    # Apply the frozen vocabulary mapping identically to all three splits.
    processed: dict[str, list[dict[str, Any]]] = {}
    split_map: dict[str, str] = {}
    for split_name, art_sent_pairs in tokenized_splits.items():
        records: list[dict[str, Any]] = []
        for art, sents in art_sent_pairs:
            mapped = map_sentences(
                sents,
                vocabulary,
                unk_token=unk_token,
                eos_token=eos_token,
                bos_token=bos_token,
            )
            record = _extract_article_record(art, mapped)
            records.append(record)
            split_map[record["id"]] = split_name
        processed[split_name] = records

    stats_by_split = {
        name: _split_stats(records, unk_token=unk_token)
        for name, records in processed.items()
    }
    total_articles = sum(s["articles"] for s in stats_by_split.values())
    total_word_tokens = sum(s["word_tokens"] for s in stats_by_split.values())
    for name, s in stats_by_split.items():
        s["article_pct"] = (
            round(100.0 * s["articles"] / total_articles, 2) if total_articles else 0.0
        )
        s["token_pct"] = (
            round(100.0 * s["word_tokens"] / total_word_tokens, 2)
            if total_word_tokens
            else 0.0
        )

    statistics = {
        "corpus_version": corpus_cfg.get("corpus_version", "unknown"),
        "python_version": sys.version.split()[0],
        "nltk_version": nltk.__version__,
        "split_seed": seed,
        "vocab_size": len(vocabulary),
        "vocab_cap": vocab_size,
        "min_freq": min_freq,
        "tokens": {"bos": bos_token, "eos": eos_token, "unk": unk_token},
        "total_articles": total_articles,
        "total_word_tokens": total_word_tokens,
        "splits": stats_by_split,
    }

    return {
        "train": processed["train"],
        "validation": processed["validation"],
        "test": processed["test"],
        "vocabulary": vocabulary,
        "statistics": statistics,
        "split_map": split_map,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_prepared_bundle(
    prepared: dict[str, Any], config: dict[str, Any]
) -> dict[str, str]:
    """Write processed splits, vocabulary, corpus statistics, and update manifest."""
    paths_cfg = config.get("paths", {})
    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    vocab_path = Path(paths_cfg.get("vocabulary_path", "data/vocabulary.json"))
    results_dir = Path(paths_cfg.get("results_dir", "results"))
    manifest_path = Path(paths_cfg.get("manifest_path", "data/raw/manifest.json"))

    processed_dir.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}
    for split_name in ("train", "validation", "test"):
        out_path = processed_dir / f"{split_name}.json"
        out_path.write_text(
            json.dumps(prepared[split_name], ensure_ascii=False),
            encoding="utf-8",
        )
        checksums[out_path.as_posix()] = _file_sha256(out_path)

    vocab_path.write_text(
        json.dumps(prepared["vocabulary"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    checksums[vocab_path.as_posix()] = _file_sha256(vocab_path)

    stats = dict(prepared["statistics"])
    stats["artifact_sha256"] = checksums
    stats_path = results_dir / "corpus_statistics.json"
    stats_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    checksums[stats_path.as_posix()] = _file_sha256(stats_path)

    # Annotate manifest with split assignments & vocabulary policy if manifest exists.
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_map = prepared.get("split_map", {})
        for art in manifest.get("articles", []):
            art_id = str(art.get("article_id", art.get("id", "")))
            if art_id in split_map:
                art["split"] = split_map[art_id]
        manifest["nltk_version"] = nltk.__version__
        manifest["tokenizer"] = {
            "sentence_splitter": "nltk.sent_tokenize(language='english') [punkt_tab]",
            "word_tokenizer": "nltk.tokenize.TreebankWordTokenizer",
            "lowercase": True,
            "retain_punctuation": True,
        }
        manifest["vocabulary_policy"] = {
            "vocab_cap": config.get("corpus", {}).get("vocab_size", 10000),
            "actual_vocab_size": len(prepared["vocabulary"]),
            "min_freq": config.get("corpus", {}).get("min_freq", 2),
            "tokens": config.get("tokens", {}),
        }
        manifest["artifact_sha256"] = checksums
        rendered_manifest = json.dumps(manifest, indent=2, ensure_ascii=False)
        if manifest_path.read_text(encoding="utf-8") != rendered_manifest:
            manifest_path.write_text(rendered_manifest, encoding="utf-8")

    return checksums


def load_sentences_from_split(split_path: str | Path) -> list[list[str]]:
    """Load flat list of unpadded mapped sentences from a processed split JSON."""
    records = json.loads(Path(split_path).read_text(encoding="utf-8"))
    return [sent for record in records for sent in record.get("sentences", [])]


def load_vocabulary(vocab_path: str | Path) -> list[str]:
    """Load prediction vocabulary list from JSON."""
    data = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "tokens" in data:
        return list(data["tokens"])
    return list(data)
