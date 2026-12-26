"""English Wikipedia corpus collector using the official MediaWiki API.

Collects namespace-0 non-redirect articles with full revision metadata,
deduplicates by page ID and normalized-text SHA-256, saves raw UTF-8 prose,
and writes a reproducible snapshot manifest.

Two distinct restoration modes:
1. Strict Byte-Identical Recovery (DEFAULT, offline):
   - Verifies all existing raw files strictly against ``manifest.json``
     ``raw_sha256`` (existing valid files are preserved untouched; corrupted or
     previously reconstructed non-identical files raise ``ValueError``).
   - Restores missing raw files offline from the versioned frozen corpus archive
     (``data/snapshots/corpus-v1.zip``) after verifying the archive's SHA-256
     checksum (``corpus-v1.zip.sha256``), validating all archive entries for
     duplicates/unsafe paths/unexpected files/checksums, and staging writes
     atomically.
   - Never silently accepts non-byte-identical files or hits the network.
2. Revision-Level Network Recovery (EXPLICIT OPT-IN via ``--allow-network-recovery``):
   - Re-fetches missing raw files by their exact recorded ``revision_id`` via
     MediaWiki API (using ``action=parse&oldid=<revid>`` if a page was edited
     since snapshot creation; never silently fetching the latest revision).
   - Clearly logged as revision-level recovery because historical HTML parsing
     may differ slightly in whitespace/templates from original TextExtracts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import zipfile
import zlib
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_ARCHIVE_PATH = "data/snapshots/corpus-v1.zip"
USER_AGENT = (
    "I5GIC-NLP-MiniProject-01/1.0 "
    "(https://en.wikipedia.org/wiki/Wikipedia:Academic_studies_of_Wikipedia; "
    "academic-nlp-coursework) requests"
)
WIKIPEDIA_LICENSE = (
    "Text is available under the Creative Commons Attribution-ShareAlike 4.0 "
    "License (CC BY-SA 4.0); sourced from English Wikipedia."
)
RESTORED_SIDECAR_NAME = ".restored_revisions.json"
ARCHIVE_ATTRIBUTION_FILE = "ATTRIBUTION.txt"

_DISAMBIG_PATTERN = re.compile(
    r"\b(may refer to|can refer to|most commonly refers to)\s*:",
    re.IGNORECASE,
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class _LeadParagraphParser(HTMLParser):
    """Extract clean plain-text lead paragraphs from MediaWiki action=parse HTML."""

    _SKIP_TAGS = {"style", "script", "table", "sup"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_p = False
        self._current: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and tag_l == "p":
            self._in_p = True
            self._current = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and tag_l == "p" and self._in_p:
            self._in_p = False
            para = re.sub(r"[ \t]+", " ", "".join(self._current)).strip()
            if para:
                self.paragraphs.append(para)
            self._current = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p:
            self._current.append(data)

    def get_text(self) -> str:
        return "\n".join(self.paragraphs).strip()


def normalize_for_hash(text: str) -> str:
    """Normalize text with Unicode NFC and collapsed whitespace for deduplication."""
    nfc = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", nfc).strip()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _verify_archive_sha256(archive_path: Path, strict: bool = True) -> None:
    """Verify frozen corpus archive SHA-256 against ``<archive>.sha256``."""
    sha_file = Path(f"{archive_path}.sha256")
    if not sha_file.exists():
        if strict:
            raise FileNotFoundError(
                f"Required frozen archive checksum file not found: {sha_file}. "
                "Strict reproducibility mode requires SHA-256 verification."
            )
        return

    raw_line = sha_file.read_text(encoding="utf-8").strip().splitlines()
    if not raw_line:
        raise ValueError(f"Archive checksum file is empty: {sha_file}")
    parts = raw_line[0].strip().split()
    expected_sha = parts[0].lower() if parts else ""
    if not _SHA256_HEX_RE.match(expected_sha):
        raise ValueError(
            f"Malformed SHA-256 digest in {sha_file}: {raw_line[0]!r}"
        )

    actual_sha = sha256_file(archive_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Frozen archive SHA-256 mismatch for {archive_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )


def _validate_archive_entry_safety(info: zipfile.ZipInfo) -> None:
    """Reject directory entries, symlinks, absolute paths, and path traversal."""
    name = info.filename
    if info.is_dir():
        raise ValueError(f"Unsafe directory entry in frozen corpus archive: {name!r}")
    if not name or "\x00" in name:
        raise ValueError(f"Invalid empty/null entry name in archive: {name!r}")
    if name.startswith(("/", "\\")) or ":" in name:
        raise ValueError(f"Unsafe absolute or drive path in archive: {name!r}")
    if "/" in name or "\\" in name or ".." in Path(name).parts:
        raise ValueError(f"Unsafe nested or traversal path in archive: {name!r}")
    # Reject Unix symlinks (mode 0o120000 in upper 16 bits of external_attr).
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000:
        raise ValueError(f"Unsafe symlink entry in frozen corpus archive: {name!r}")


def _restore_missing_from_archive(
    archive_path: Path,
    all_entries: list[dict[str, Any]],
    missing_entries: list[dict[str, Any]],
    strict: bool = True,
) -> dict[str, str]:
    """Validate and atomically restore missing raw files from a frozen ZIP archive.

    Validates archive checksum, structure, safety, duplicate entries, unexpected
    entries, missing required members, UTF-8 decoding, and per-file ``raw_sha256``
    BEFORE writing any file to disk. Uses staged temp files + ``os.replace`` to
    prevent partial restoration.
    """
    if not archive_path.exists():
        raise FileNotFoundError(f"Frozen corpus archive not found: {archive_path}")

    _verify_archive_sha256(archive_path, strict=strict)

    expected_all_names = {Path(e["raw_path"]).name for e in all_entries}
    allowed_names = expected_all_names | {ARCHIVE_ATTRIBUTION_FILE}

    validated_payloads: list[tuple[str, Path, bytes, str]] = []
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            seen_names: set[str] = set()
            for info in zf.infolist():
                _validate_archive_entry_safety(info)
                if info.filename in seen_names:
                    raise ValueError(
                        f"Duplicate entry in frozen corpus archive: {info.filename!r}"
                    )
                if info.filename not in allowed_names:
                    raise ValueError(
                        f"Unexpected entry in frozen corpus archive: {info.filename!r}"
                    )
                seen_names.add(info.filename)

            # Validate ALL required missing entries BEFORE writing a single byte.
            for entry in missing_entries:
                art_id = str(entry["article_id"])
                raw_path = Path(entry["raw_path"])
                member_name = raw_path.name
                if member_name not in seen_names:
                    raise ValueError(
                        f"Missing required member {member_name!r} for article "
                        f"{art_id} in frozen archive {archive_path}"
                    )
                raw_bytes = zf.read(member_name)
                try:
                    text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(
                        f"Archive member {member_name!r} is not valid UTF-8: {exc}"
                    ) from exc

                actual_sha = sha256_text(text)
                if actual_sha != entry["raw_sha256"]:
                    raise ValueError(
                        f"Checksum mismatch for archive member {member_name!r} "
                        f"(article {art_id}): expected {entry['raw_sha256']}, "
                        f"got {actual_sha}"
                    )
                validated_payloads.append((art_id, raw_path, raw_bytes, text))
    except (zipfile.BadZipFile, zlib.error, OSError) as exc:
        raise ValueError(
            f"Corrupted or unreadable frozen corpus archive {archive_path}: {exc}"
        ) from exc

    # Staged atomic writes: write all temporary files first, then os.replace each.
    staged: list[tuple[Path, Path]] = []
    restored_texts: dict[str, str] = {}
    pid = os.getpid()
    try:
        for idx, (art_id, raw_path, raw_bytes, text) in enumerate(validated_payloads):
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = raw_path.parent / f".staging_{pid}_{idx}_{raw_path.name}.tmp"
            tmp_path.write_bytes(raw_bytes)
            staged.append((tmp_path, raw_path))
            restored_texts[art_id] = text

        for tmp_path, raw_path in staged:
            os.replace(tmp_path, raw_path)
    except Exception:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        raise

    print(
        f"  [collector] Byte-identical offline restoration: restored "
        f"{len(validated_payloads)} missing raw file(s) from {archive_path} "
        "(100% raw_sha256 verified, 0 network calls).",
        flush=True,
    )
    return restored_texts


def _request_json_with_retry(
    session: requests.Session,
    api_url: str,
    params: dict[str, Any],
    timeout: int = 30,
    max_retries: int = 6,
) -> dict[str, Any]:
    """Perform a MediaWiki GET request with polite 429/5xx retry handling."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(api_url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt), 30.0))
                continue
            raise RuntimeError(
                f"MediaWiki API request failed after {max_retries} attempts: {exc}"
            ) from exc

        if resp.status_code in {429, 500, 502, 503, 504}:
            if attempt + 1 < max_retries:
                retry_after = resp.headers.get("Retry-After")
                wait = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 2.0 * (2**attempt)
                )
                time.sleep(min(wait, 30.0))
                continue
            resp.raise_for_status()

        resp.raise_for_status()
        return resp.json()

    raise RuntimeError(f"MediaWiki API request failed: {last_exc}")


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
    payload = _request_json_with_retry(
        session, api_url, params, timeout=timeout, max_retries=max_retries
    )
    pages = payload.get("query", {}).get("pages", [])
    next_from = payload.get("continue", {}).get("gapcontinue")
    return pages, next_from


def _fetch_revisions_batch(
    session: requests.Session,
    api_url: str,
    rev_ids: list[str],
    timeout: int = 30,
    max_retries: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fetch exact recorded revision metadata and extracts by ``revids``."""
    params: dict[str, Any] = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "revids": "|".join(rev_ids),
        "prop": "info|revisions|extracts",
        "rvprop": "ids|timestamp",
        "explaintext": 1,
        "exintro": 1,
        "exsectionformat": "plain",
        "exlimit": len(rev_ids),
    }
    payload = _request_json_with_retry(
        session, api_url, params, timeout=timeout, max_retries=max_retries
    )
    if "error" in payload:
        raise RuntimeError(
            f"MediaWiki API error while fetching revisions: {payload['error']}"
        )

    query = payload.get("query", {})
    bad_revids = query.get("badrevids") or []
    if bad_revids:
        bad_list = (
            [str(item.get("revid", item)) for item in bad_revids]
            if isinstance(bad_revids, list)
            else list(bad_revids.keys())
        )
        raise RuntimeError(
            f"Recorded revision_id(s) not found on Wikipedia: {', '.join(bad_list)}"
        )

    by_revid: dict[str, dict[str, Any]] = {}
    for page in query.get("pages", []):
        if page.get("missing"):
            continue
        revs = page.get("revisions") or []
        for rev in revs:
            rid = str(rev["revid"])
            by_revid[rid] = {
                "pageid": str(page.get("pageid", "")),
                "revid": rid,
                "lastrevid": str(page.get("lastrevid", "")),
                "extract": str(page.get("extract", "")).strip(),
            }
    return by_revid


def _fetch_exact_oldid_lead_text(
    session: requests.Session,
    api_url: str,
    rev_id: str,
    timeout: int = 30,
    max_retries: int = 6,
) -> str:
    """Fetch lead section plain text for an exact historical ``oldid`` via action=parse.

    Never falls back to the latest page revision. Verifies returned ``parse.revid``
    matches ``rev_id`` strictly.
    """
    params: dict[str, Any] = {
        "action": "parse",
        "format": "json",
        "formatversion": 2,
        "oldid": str(rev_id),
        "prop": "text|revid",
        "section": 0,
        "disableeditsection": 1,
    }
    payload = _request_json_with_retry(
        session, api_url, params, timeout=timeout, max_retries=max_retries
    )
    if "error" in payload:
        raise RuntimeError(
            f"Historical revision oldid={rev_id} unavailable from MediaWiki API: {payload['error']}"
        )
    parse_obj = payload.get("parse", {})
    returned_revid = str(parse_obj.get("revid", ""))
    if returned_revid != str(rev_id):
        raise RuntimeError(
            f"Revision mismatch for oldid={rev_id}: API returned revid={returned_revid!r}"
        )
    html_text = parse_obj.get("text", "")
    parser = _LeadParagraphParser()
    parser.feed(html_text)
    parser.close()
    text = parser.get_text()
    if not text:
        raise RuntimeError(
            f"Historical revision oldid={rev_id} returned empty lead-section prose."
        )
    return text


def _load_restored_sidecar(sidecar_path: Path) -> dict[str, dict[str, str]]:
    if not sidecar_path.exists():
        return {}
    try:
        return json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_restored_sidecar(
    sidecar_path: Path, data: dict[str, dict[str, str]]
) -> None:
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_saved_snapshot(
    manifest_path: str | Path,
    api_url: str | None = None,
    archive_path: str | Path | None = None,
    strict: bool = True,
    allow_network_recovery: bool = False,
    sleep_seconds: float = 0.25,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Load articles from a frozen snapshot manifest.

    Default mode (``strict=True, allow_network_recovery=False`` — Byte-Identical):
    - Existing raw files must match ``manifest.json`` ``raw_sha256`` exactly
      (previously reconstructed non-identical files or sidecars are REJECTED).
    - Existing valid files are preserved untouched without rewriting.
    - Missing files are restored atomically offline from ``archive_path`` after
      verifying ``<archive_path>.sha256`` and every required member's SHA-256.
    - Missing archive or any integrity violation raises an explicit error.

    Explicit opt-in mode (``allow_network_recovery=True`` — Revision-Level):
    - If ``archive_path`` is unavailable, re-fetches missing files from Wikipedia
      by exact recorded ``revision_id`` (using ``action=parse&oldid`` if a page
      was edited; never silently fetching latest).
    """
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Snapshot manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    effective_api_url = api_url or manifest.get("api_url", DEFAULT_API_URL)

    sidecar_path = manifest_file.parent / RESTORED_SIDECAR_NAME
    # In strict mode, sidecar records MUST NOT bypass raw_sha256 verification.
    restored_sidecar = (
        {} if strict else _load_restored_sidecar(sidecar_path)
    )
    sidecar_dirty = False

    entries = manifest.get("articles", [])
    texts_by_id: dict[str, str] = {}
    missing_entries: list[dict[str, Any]] = []

    # Pass 1: Verify and preserve all existing local raw files.
    for entry in entries:
        art_id = str(entry["article_id"])
        rev_id = str(entry["revision_id"])
        raw_path = Path(entry["raw_path"])
        if raw_path.exists():
            raw_text = raw_path.read_text(encoding="utf-8")
            actual_sha = sha256_text(raw_text)
            sidecar_rec = restored_sidecar.get(art_id)
            sidecar_valid = (
                (not strict)
                and sidecar_rec is not None
                and str(sidecar_rec.get("revision_id")) == rev_id
                and sidecar_rec.get("sha256") == actual_sha
            )
            if actual_sha != entry["raw_sha256"] and not sidecar_valid:
                raise ValueError(
                    f"Checksum mismatch for article {art_id} at {raw_path}: "
                    f"expected {entry['raw_sha256']}, got {actual_sha} "
                    "(strict mode does not accept non-byte-identical files)"
                )
            texts_by_id[art_id] = raw_text
        else:
            missing_entries.append(entry)

    # Pass 2: Restore missing files — offline frozen archive first, network only on opt-in.
    if missing_entries:
        resolved_archive = Path(archive_path) if archive_path is not None else None
        if resolved_archive is not None and resolved_archive.exists():
            restored = _restore_missing_from_archive(
                archive_path=resolved_archive,
                all_entries=entries,
                missing_entries=missing_entries,
                strict=strict,
            )
            texts_by_id.update(restored)
        elif allow_network_recovery:
            print(
                f"  [collector] WARNING: Using explicit revision-level network recovery "
                f"(--allow-network-recovery) for {len(missing_entries)} missing file(s). "
                "Edited pages restored via historical oldid are revision-accurate but "
                "may not be byte-identical to original TextExtracts.",
                flush=True,
            )
            http = session if session is not None else requests.Session()
            if session is None:
                http.headers.update({"User-Agent": USER_AGENT})

            exact_matches = 0
            oldid_fallbacks = 0
            batch_size = 20

            for idx in range(0, len(missing_entries), batch_size):
                batch = missing_entries[idx : idx + batch_size]
                rev_ids = [str(e["revision_id"]) for e in batch]
                rev_info_map = _fetch_revisions_batch(http, effective_api_url, rev_ids)

                for entry in batch:
                    art_id = str(entry["article_id"])
                    rev_id = str(entry["revision_id"])
                    raw_path = Path(entry["raw_path"])
                    info = rev_info_map.get(rev_id)
                    if info is None:
                        raise RuntimeError(
                            f"Recorded revision_id={rev_id} for article {art_id} "
                            "was not returned by MediaWiki API."
                        )

                    extract = info["extract"]
                    if (
                        info["lastrevid"] == rev_id
                        and extract
                        and sha256_text(extract) == entry["raw_sha256"]
                    ):
                        restored_text = extract
                        exact_matches += 1
                    else:
                        if strict:
                            raise ValueError(
                                f"Strict byte-identical check failed for article {art_id} "
                                f"(revision_id={rev_id}): page changed on Wikipedia "
                                f"(lastrevid={info['lastrevid']}). Use the frozen archive "
                                f"for byte-identical recovery or pass strict=False for "
                                f"revision-level oldid recovery."
                            )
                        restored_text = _fetch_exact_oldid_lead_text(
                            http, effective_api_url, rev_id
                        )
                        oldid_fallbacks += 1
                        restored_sidecar[art_id] = {
                            "revision_id": rev_id,
                            "sha256": sha256_text(restored_text),
                            "method": "action=parse&oldid",
                        }
                        sidecar_dirty = True

                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(restored_text, encoding="utf-8")
                    texts_by_id[art_id] = restored_text

                if sleep_seconds > 0 and idx + batch_size < len(missing_entries):
                    time.sleep(sleep_seconds)

            if sidecar_dirty:
                _save_restored_sidecar(sidecar_path, restored_sidecar)

            print(
                f"  [collector] Revision-level recovery finished for {len(missing_entries)} file(s): "
                f"{exact_matches} exact SHA-256 matches, "
                f"{oldid_fallbacks} historical oldid parses (never used latest revision).",
                flush=True,
            )
        else:
            sample_missing = ", ".join(e["raw_path"] for e in missing_entries[:5])
            archive_hint = (
                f" (frozen archive not found at {resolved_archive})"
                if resolved_archive is not None
                else " (no frozen archive path configured)"
            )
            raise FileNotFoundError(
                f"{len(missing_entries)} raw file(s) referenced in {manifest_file} "
                f"are missing (e.g. {sample_missing}){archive_hint}. "
                "Provide the verified frozen corpus archive for strict byte-identical "
                "recovery, or explicitly pass --allow-network-recovery for "
                "revision-level MediaWiki API recovery."
            )

    articles: list[dict[str, Any]] = []
    for entry in entries:
        art_id = str(entry["article_id"])
        raw_text = texts_by_id[art_id]
        articles.append(
            {
                "id": art_id,
                "article_id": art_id,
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
    allow_network_recovery: bool = False,
    sleep_seconds: float = 0.5,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Collect English Wikipedia articles or load/restore a frozen snapshot.

    When ``manifest_path`` exists with ``target_articles`` entries and ``force=False``:
    - Default (``allow_network_recovery=False``): Strict byte-identical offline mode
      (preserves valid local raw files and restores missing files from
      ``paths.corpus_archive_path`` after SHA-256 verification).
    - Explicit opt-in (``allow_network_recovery=True``): Allows revision-level
      MediaWiki API recovery if the frozen archive is absent.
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
    archive_path = paths_cfg.get("corpus_archive_path", DEFAULT_ARCHIVE_PATH)

    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest.get("articles", [])) == target_articles:
            return load_saved_snapshot(
                manifest_path,
                api_url=api_url,
                archive_path=archive_path,
                strict=not allow_network_recovery,
                allow_network_recovery=allow_network_recovery,
                sleep_seconds=sleep_seconds,
                session=session,
            )

    raw_dir.mkdir(parents=True, exist_ok=True)

    prefixes = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
        "K", "L", "M", "N", "O", "P", "R", "S", "T", "W",
    ]
    per_prefix_quota = max(1, (target_articles + len(prefixes) - 1) // len(prefixes))

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    collected: list[dict[str, Any]] = []

    http = session if session is not None else requests.Session()
    if session is None:
        http.headers.update({"User-Agent": USER_AGENT})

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
            pages, next_cursor = _fetch_batch(http, api_url, cursor, batch_limit=20)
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
