"""English Wikipedia corpus collector using the official MediaWiki API.

Collects namespace-0 non-redirect articles with full revision metadata,
deduplicates by page ID and normalized-text SHA-256, saves raw UTF-8 prose,
and writes a reproducible snapshot manifest.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "I5GIC-NLP-MiniProject-01/1.0 "
    "(https://en.wikipedia.org/wiki/Wikipedia:Academic_studies_of_Wikipedia; "
    "academic-nlp-coursework) requests"
)
WIKIPEDIA_LICENSE = (
    "Text is available under the Creative Commons Attribution-ShareAlike 4.0 "
    "License (CC BY-SA 4.0); sourced from English Wikipedia."
)

# Deterministic alphabetical prefixes to gather a broad, diverse set of
# namespace-0 encyclopedic articles via generator=allpages.
_DISAMBIG_PATTERN = re.compile(
    r"\b(may refer to|can refer to|most commonly refers to)\s*:",
    re.IGNORECASE,
)


def normalize_for_hash(text: str) -> str:
    """Normalize text with Unicode NFC and collapsed whitespace for deduplication."""
    nfc = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", nfc).strip()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_eligible_prose(title: str, extract: str, min_chars: int) -> bool:
    """Filter out empty, very short, list-only, or disambiguation articles."""
    if not extract:
        return False
    lower_title = title.lower()
    if "(disambiguation)" in lower_title or lower_title.startswith("list of "):
        return False
    normalized = normalize_for_hash(extract)
    if len(normalized) < min_chars:
        return False
    if _DISAMBIG_PATTERN.search(normalized[:250]):
        return False
    return True


def _fetch_batch(
    session: requests.Session,
    api_url: str,
    apfrom: str,
    batch_limit: int = 20,
    min_byte_size: int = 4000,
    timeout: int = 30,
    max_retries: int = 6,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch one batch of namespace-0 non-redirect Wikipedia articles."""
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "allpages",
        "gapnamespace": 0,
        "gapfilterredir": "nonredirects",
        "gapminsize": min_byte_size,
        "gapfrom": apfrom,
        "gaplimit": batch_limit,
        "prop": "extracts|revisions",
        "explaintext": 1,
        "exintro": 1,
        "exsectionformat": "plain",
        "exlimit": batch_limit,
        "rvprop": "ids|timestamp",
        "rvslots": "main",
    }
    for attempt in range(max_retries):
        resp = session.get(api_url, params=params, timeout=timeout)
        if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 * (2 ** attempt)
            time.sleep(min(wait, 30.0))
            continue
        resp.raise_for_status()
        payload = resp.json()
        pages = payload.get("query", {}).get("pages", [])
        next_from = payload.get("continue", {}).get("gapcontinue")
        return pages, next_from
    return [], None


def load_saved_snapshot(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load articles and raw text from an existing frozen snapshot manifest."""
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Snapshot manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    articles: list[dict[str, Any]] = []
    for entry in manifest["articles"]:
        raw_path = Path(entry["raw_path"])
        raw_text = raw_path.read_text(encoding="utf-8")
        actual_sha = sha256_text(raw_text)
        if actual_sha != entry["raw_sha256"]:
            raise ValueError(
                f"Checksum mismatch for article {entry['article_id']} at {raw_path}"
            )
        articles.append(
            {
                "id": str(entry["article_id"]),
                "article_id": str(entry["article_id"]),
                "title": entry["title"],
                "source_url": entry["source_url"],
                "revision_id": str(entry["revision_id"]),
                "retrieved_at": entry["retrieved_at"],
                "raw_path": entry["raw_path"],
                "raw_sha256": entry["raw_sha256"],
                "normalized_sha256": entry["normalized_sha256"],
                "text": raw_text,
            }
        )
    return articles


def collect(
    config: dict[str, Any],
    force: bool = False,
    sleep_seconds: float = 0.5,
) -> list[dict[str, Any]]:
    """Collect English Wikipedia articles and write raw prose + manifest.

    If a valid frozen snapshot matching ``target_articles`` already exists and
    ``force`` is False, reloads the frozen snapshot without hitting the network.

    Args:
        config: Full project configuration dict (expects ``corpus`` and ``paths``).
        force: If True, re-fetch articles from Wikipedia even if a snapshot exists.
        sleep_seconds: Polite delay between MediaWiki API calls.

    Returns:
        List of article dictionaries sorted by numeric page ID, each containing
        metadata fields and ``text``.
    """
    corpus_cfg = config.get("corpus", {})
    paths_cfg = config.get("paths", {})

    target_articles = int(corpus_cfg.get("target_articles", 1000))
    if target_articles <= 0:
        raise ValueError("corpus.target_articles must be positive.")

    min_chars = int(corpus_cfg.get("min_chars", 500))
    api_url = corpus_cfg.get("api_url", DEFAULT_API_URL)
    raw_dir = Path(paths_cfg.get("raw_dir", "data/raw"))
    manifest_path = Path(paths_cfg.get("manifest_path", "data/raw/manifest.json"))

    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest.get("articles", [])) == target_articles:
            return load_saved_snapshot(manifest_path)

    raw_dir.mkdir(parents=True, exist_ok=True)

    # Spread across 20 deterministic starting prefixes so the 1,000-article corpus
    # spans diverse alphabetical topics rather than only words starting with "A".
    prefixes = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
        "K", "L", "M", "N", "O", "P", "R", "S", "T", "W",
    ]
    per_prefix_quota = max(1, (target_articles + len(prefixes) - 1) // len(prefixes))

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    collected: list[dict[str, Any]] = []

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    batch_calls = 0
    for prefix in prefixes:
        if len(collected) >= target_articles:
            break
        cursor: str | None = prefix
        prefix_count = 0

        while (
            cursor is not None
            and prefix_count < per_prefix_quota
            and len(collected) < target_articles
        ):
            pages, next_cursor = _fetch_batch(session, api_url, cursor, batch_limit=20)
            batch_calls += 1
            retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            for page in pages:
                if len(collected) >= target_articles or prefix_count >= per_prefix_quota:
                    break
                if page.get("missing"):
                    continue
                page_id = str(page["pageid"])
                title = str(page.get("title", "")).strip()
                extract = str(page.get("extract", "")).strip()

                if page_id in seen_ids:
                    continue
                if not _is_eligible_prose(title, extract, min_chars=min_chars):
                    continue

                norm_hash = sha256_text(normalize_for_hash(extract))
                if norm_hash in seen_hashes:
                    continue

                revisions = page.get("revisions") or []
                rev_id = str(revisions[0]["revid"]) if revisions else ""
                if not rev_id:
                    continue

                raw_sha = sha256_text(extract)
                rel_raw_path = (raw_dir / f"{page_id}.txt").as_posix()
                (raw_dir / f"{page_id}.txt").write_text(extract, encoding="utf-8")

                seen_ids.add(page_id)
                seen_hashes.add(norm_hash)
                prefix_count += 1

                collected.append(
                    {
                        "id": page_id,
                        "article_id": page_id,
                        "title": title,
                        "source_url": f"https://en.wikipedia.org/w/index.php?oldid={rev_id}",
                        "revision_id": rev_id,
                        "retrieved_at": retrieved_at,
                        "raw_path": rel_raw_path,
                        "raw_sha256": raw_sha,
                        "normalized_sha256": norm_hash,
                        "text": extract,
                    }
                )
                if len(collected) % 100 == 0:
                    print(
                        f"  [collector] {len(collected)}/{target_articles} articles collected "
                        f"(prefix={prefix}, batches={batch_calls})",
                        flush=True,
                    )

            if next_cursor is None or next_cursor == cursor:
                break
            cursor = next_cursor
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    if len(collected) < target_articles:
        raise RuntimeError(
            f"Collected only {len(collected)} eligible articles; expected {target_articles}."
        )

    # Sort deterministically by numeric page ID per corpus design spec.
    collected.sort(key=lambda item: int(item["id"]))

    manifest_articles = [
        {
            "article_id": a["article_id"],
            "title": a["title"],
            "source_url": a["source_url"],
            "revision_id": a["revision_id"],
            "retrieved_at": a["retrieved_at"],
            "raw_path": a["raw_path"],
            "raw_sha256": a["raw_sha256"],
            "normalized_sha256": a["normalized_sha256"],
        }
        for a in collected
    ]

    manifest_payload = {
        "corpus_version": corpus_cfg.get("corpus_version", "enwiki-api-1000-v1"),
        "source": corpus_cfg.get("source", "enwiki_mediawiki_api"),
        "api_url": api_url,
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": WIKIPEDIA_LICENSE,
        "python_version": sys.version.split()[0],
        "extraction_settings": {
            "namespace": 0,
            "filter_redirects": "nonredirects",
            "gapminsize": 4000,
            "explaintext": True,
            "exintro": True,
            "min_chars": min_chars,
            "prefixes": prefixes,
            "per_prefix_quota": per_prefix_quota,
            "api_batches": batch_calls,
        },
        "split_seed": int(corpus_cfg.get("split_seed", 42)),
        "article_count": len(manifest_articles),
        "articles": manifest_articles,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return collected
