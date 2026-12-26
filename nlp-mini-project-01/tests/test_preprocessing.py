"""Tests for data splitting, NLTK tokenization, vocabulary fitting, and leakage checks."""

from __future__ import annotations

import pytest

from src.data.preprocessing import (
    DEFAULT_BOS,
    DEFAULT_EOS,
    DEFAULT_UNK,
    build_vocabulary,
    prepare,
    split_articles,
    tokenize_prompt,
    tokenize_text,
)


def _make_articles(n: int = 10) -> list[dict]:
    articles = []
    for i in range(1, n + 1):
        # Include shared common words + an article-unique rare token
        text = (
            f"Article {i} discusses natural language processing and statistical models. "
            f"The language model uses n-grams from English Wikipedia text. "
            f"UniqueMarker{i} appears only here."
        )
        articles.append(
            {
                "id": str(1000 + i),
                "title": f"Title {i}",
                "source_url": f"https://en.wikipedia.org/w/index.php?oldid={i}",
                "text": text,
            }
        )
    return articles


def test_split_articles_disjoint_and_deterministic() -> None:
    articles = _make_articles(10)
    s1 = split_articles(articles, seed=42, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)
    s2 = split_articles(articles, seed=42, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)

    assert len(s1["train"]) == 7
    assert len(s1["validation"]) == 1
    assert len(s1["test"]) == 2

    ids1 = {k: [a["id"] for a in v] for k, v in s1.items()}
    ids2 = {k: [a["id"] for a in v] for k, v in s2.items()}
    assert ids1 == ids2

    all_sets = [set(ids1["train"]), set(ids1["validation"]), set(ids1["test"])]
    assert all_sets[0].isdisjoint(all_sets[1])
    assert all_sets[0].isdisjoint(all_sets[2])
    assert all_sets[1].isdisjoint(all_sets[2])


def test_split_articles_deduplicates_id_and_text() -> None:
    arts = _make_articles(5)
    # Duplicate by ID
    arts.append(dict(arts[0]))
    # Duplicate by normalized text with different ID
    dup_text = dict(arts[1])
    dup_text["id"] = "9999"
    dup_text["text"] = "  " + arts[1]["text"].replace(" ", "   ")
    arts.append(dup_text)

    splits = split_articles(arts, seed=42)
    total = sum(len(v) for v in splits.values())
    assert total == 5


def test_vocabulary_training_only_and_positive_unk() -> None:
    articles = _make_articles(10)
    # Inject a word that only ever exists in a held-out split by inspecting the split first
    splits = split_articles(articles, seed=42)
    test_id = splits["test"][0]["id"]
    for a in articles:
        if a["id"] == test_id:
            a["text"] += " HeldoutOnlySuperWord HeldoutOnlySuperWord HeldoutOnlySuperWord."

    cfg = {
        "corpus": {
            "split_seed": 42,
            "train_ratio": 0.7,
            "val_ratio": 0.1,
            "test_ratio": 0.2,
            "vocab_size": 100,
            "min_freq": 2,
        },
        "tokens": {"bos": DEFAULT_BOS, "eos": DEFAULT_EOS, "unk": DEFAULT_UNK},
    }
    prepared = prepare(articles, cfg)
    vocab = prepared["vocabulary"]

    # BOS never in prediction vocabulary; UNK and EOS always present
    assert DEFAULT_BOS not in vocab
    assert DEFAULT_UNK in vocab
    assert DEFAULT_EOS in vocab

    # Held-out-only word must NOT leak into training vocabulary
    assert "heldoutonlysuperword" not in vocab

    # Positive training UNK count guaranteed
    assert prepared["statistics"]["splits"]["train"]["unk_tokens"] > 0

    # Test sentences must contain mapped UNK for the held-out-only word
    test_tokens = [
        tok for rec in prepared["test"] for sent in rec["sentences"] for tok in sent
    ]
    assert "heldoutonlysuperword" not in test_tokens
    assert DEFAULT_UNK in test_tokens


def test_build_vocabulary_forces_unk_when_all_frequent() -> None:
    # Every token appears twice, vocab_size is plenty -> lowest ranked token withheld for UNK
    sents = [["alpha", "beta", "gamma"], ["alpha", "beta", "gamma"]]
    vocab = build_vocabulary(sents, vocab_size=10, min_freq=2)
    assert DEFAULT_BOS not in vocab
    assert DEFAULT_UNK in vocab
    assert DEFAULT_EOS in vocab
    # 'gamma' is lowest-ranked by Unicode tie-break and withheld so training sees UNK
    assert "gamma" not in vocab
    assert "alpha" in vocab and "beta" in vocab


def test_escape_reserved_literal_tokens() -> None:
    sents = tokenize_text("The literal tokens <s> and </s> and <UNK> appear here.")
    flat = [tok for s in sents for tok in s]
    assert "<s>" not in flat
    assert "</s>" not in flat
    assert "<UNK>" not in flat
    assert "<unk>" not in flat


def test_tokenize_prompt_maps_oov_to_unk() -> None:
    vocab = ["cambodia", "is", "<UNK>", "</s>"]
    mapped = tokenize_prompt("Cambodia is AwesomeXYZ", vocab)
    assert mapped == ["cambodia", "is", "<UNK>"]
    assert tokenize_prompt("", vocab) == []


def test_tokenize_prompt_multi_sentence_matches_training_tokenization() -> None:
    text = "Hello world. The cat isn't here! <s> stays escaped."
    train_flat = [tok for sent in tokenize_text(text) for tok in sent]
    vocab = sorted(set(train_flat)) + [DEFAULT_UNK, DEFAULT_EOS]

    prompt_tokens = tokenize_prompt(text, vocab)
    assert prompt_tokens == train_flat

    # Regression check from technical audit: mid-prompt period must split off "world."
    simple_vocab = ["hello", "world", ".", "the", "cat", DEFAULT_UNK, DEFAULT_EOS]
    assert tokenize_prompt("Hello world. The cat", simple_vocab) == [
        "hello",
        "world",
        ".",
        "the",
        "cat",
    ]


def test_empty_corpus_raises() -> None:
    with pytest.raises(ValueError):
        split_articles([])
    with pytest.raises(ValueError):
        build_vocabulary([])
