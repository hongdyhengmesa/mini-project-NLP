"""Offline unit tests for src/data/collector.py (strict frozen archive & mocked network recovery).

Zero live network calls are made; all HTTP interactions are simulated cleanly.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import requests

from src.data.collector import (
    RESTORED_SIDECAR_NAME,
    collect,
    load_saved_snapshot,
    normalize_for_hash,
    sha256_file,
    sha256_text,
)


class _FakeResponse:
    def __init__(
        self,
        payload: dict[str, Any],
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _MockSession:
    """Deterministic fake requests.Session recording all API calls."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params: dict[str, Any], timeout: int = 30):
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        return self._handler(params, len(self.calls))


def _make_manifest(tmp_path: Path, texts: dict[str, tuple[str, str]]) -> Path:
    """Write a manifest + raw files for {article_id: (rev_id, text)}."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    articles = []
    for art_id, (rev_id, text) in texts.items():
        raw_path = raw_dir / f"{art_id}.txt"
        raw_path.write_text(text, encoding="utf-8")
        articles.append(
            {
                "article_id": art_id,
                "title": f"Article {art_id}",
                "source_url": f"https://en.wikipedia.org/w/index.php?oldid={rev_id}",
                "revision_id": rev_id,
                "retrieved_at": "2026-12-25T09:00:00Z",
                "raw_path": raw_path.as_posix(),
                "raw_sha256": sha256_text(text),
                "normalized_sha256": sha256_text(normalize_for_hash(text)),
            }
        )
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "corpus_version": "test-snapshot-v1",
                "api_url": "https://mock.wikipedia.org/w/api.php",
                "articles": articles,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def _make_archive(
    tmp_path: Path,
    members: list[tuple[str, bytes]],
    write_sha: bool = True,
    override_sha: str | None = None,
) -> Path:
    """Create a frozen corpus ZIP archive and optional .sha256 file."""
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    zip_path = snap_dir / "corpus-v1.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            zf.writestr(name, data)
    if write_sha:
        digest = override_sha if override_sha is not None else sha256_file(zip_path)
        Path(f"{zip_path}.sha256").write_text(
            f"{digest}  corpus-v1.zip\n", encoding="utf-8"
        )
    return zip_path


# ------------------------------------------------------------------------------
# Strict Byte-Identical Frozen Archive Restoration Tests
# ------------------------------------------------------------------------------


def test_strict_archive_restoration_preserves_existing_files_offline(
    tmp_path: Path,
) -> None:
    text_10 = "Existing valid raw text for article 10."
    text_20 = "Missing raw text for article 20."
    manifest_path = _make_manifest(
        tmp_path, {"10": ("1001", text_10), "20": ("1002", text_20)}
    )
    archive_path = _make_archive(
        tmp_path,
        [
            ("ATTRIBUTION.txt", b"CC BY-SA 4.0"),
            ("10.txt", text_10.encode("utf-8")),
            ("20.txt", text_20.encode("utf-8")),
        ],
    )

    # Remove only article 20; keep article 10 intact and check mtime is preserved.
    existing_path = tmp_path / "data" / "raw" / "10.txt"
    missing_path = tmp_path / "data" / "raw" / "20.txt"
    missing_path.unlink()
    orig_mtime = existing_path.stat().st_mtime_ns

    fail_session = _MockSession(
        lambda p, n: (_ for _ in ()).throw(AssertionError("Network must not be called!"))
    )
    articles = load_saved_snapshot(
        manifest_path,
        archive_path=archive_path,
        strict=True,
        allow_network_recovery=False,
        session=fail_session,
    )
    assert len(fail_session.calls) == 0
    assert existing_path.stat().st_mtime_ns == orig_mtime
    assert missing_path.exists()
    assert missing_path.read_text(encoding="utf-8") == text_20
    assert {a["id"]: a["text"] for a in articles} == {"10": text_10, "20": text_20}


def test_strict_archive_rejects_missing_checksum_file(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    archive_path = _make_archive(
        tmp_path, [("10.txt", b"Prose 10.")], write_sha=False
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(FileNotFoundError, match="checksum file not found"):
        load_saved_snapshot(manifest_path, archive_path=archive_path, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


def test_strict_archive_rejects_archive_sha256_mismatch(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    archive_path = _make_archive(
        tmp_path,
        [("10.txt", b"Prose 10.")],
        write_sha=True,
        override_sha="0" * 64,
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_saved_snapshot(manifest_path, archive_path=archive_path, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


def test_strict_archive_rejects_corrupted_zip_bytes(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    bad_zip = snap_dir / "corpus-v1.zip"
    bad_zip.write_bytes(b"NOT A VALID ZIP ARCHIVE")
    Path(f"{bad_zip}.sha256").write_text(
        f"{sha256_file(bad_zip)}  corpus-v1.zip\n", encoding="utf-8"
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(ValueError, match="Corrupted or unreadable frozen corpus archive"):
        load_saved_snapshot(manifest_path, archive_path=bad_zip, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


def test_strict_archive_rejects_duplicate_zip_entries(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    archive_path = _make_archive(
        tmp_path,
        [("10.txt", b"Prose 10."), ("10.txt", b"Prose 10.")],
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(ValueError, match="Duplicate entry"):
        load_saved_snapshot(manifest_path, archive_path=archive_path, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


@pytest.mark.parametrize(
    "bad_name,expected_msg",
    [
        ("../escape.txt", "Unsafe nested or traversal path"),
        ("/abs.txt", "Unsafe absolute or drive path"),
        ("subdir/10.txt", "Unsafe nested or traversal path"),
        ("unexpected.txt", "Unexpected entry"),
    ],
)
def test_strict_archive_rejects_unsafe_and_unexpected_paths(
    tmp_path: Path, bad_name: str, expected_msg: str
) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    archive_path = _make_archive(
        tmp_path,
        [("10.txt", b"Prose 10."), (bad_name, b"evil")],
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(ValueError, match=expected_msg):
        load_saved_snapshot(manifest_path, archive_path=archive_path, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


def test_strict_archive_rejects_symlink_entry(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Prose 10.")})
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    zip_path = snap_dir / "corpus-v1.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zi = zipfile.ZipInfo("10.txt")
        zi.external_attr = (0o120777 & 0xFFFF) << 16  # Unix symlink mode
        zf.writestr(zi, b"/etc/passwd")
    Path(f"{zip_path}.sha256").write_text(
        f"{sha256_file(zip_path)}  corpus-v1.zip\n", encoding="utf-8"
    )
    (tmp_path / "data" / "raw" / "10.txt").unlink()

    with pytest.raises(ValueError, match="Unsafe symlink entry"):
        load_saved_snapshot(manifest_path, archive_path=zip_path, strict=True)
    assert not (tmp_path / "data" / "raw" / "10.txt").exists()


def test_strict_archive_atomic_restoration_writes_nothing_on_failure(
    tmp_path: Path,
) -> None:
    """If member 20 fails checksum or is missing, valid member 10 must NOT be written."""
    manifest_path = _make_manifest(
        tmp_path, {"10": ("1001", "Valid 10."), "20": ("1002", "Valid 20.")}
    )
    raw_dir = tmp_path / "data" / "raw"
    (raw_dir / "10.txt").unlink()
    (raw_dir / "20.txt").unlink()

    # Case 1: Member 20 has tampered contents -> atomic rejection.
    bad_member_zip = _make_archive(
        tmp_path, [("10.txt", b"Valid 10."), ("20.txt", b"TAMPERED 20!")]
    )
    with pytest.raises(ValueError, match="Checksum mismatch for archive member"):
        load_saved_snapshot(manifest_path, archive_path=bad_member_zip, strict=True)
    assert not (raw_dir / "10.txt").exists()
    assert not (raw_dir / "20.txt").exists()
    assert list(raw_dir.glob("*.tmp")) == []

    # Case 2: Member 20 is missing from archive -> atomic rejection.
    missing_member_zip = _make_archive(tmp_path, [("10.txt", b"Valid 10.")])
    with pytest.raises(ValueError, match="Missing required member"):
        load_saved_snapshot(manifest_path, archive_path=missing_member_zip, strict=True)
    assert not (raw_dir / "10.txt").exists()
    assert not (raw_dir / "20.txt").exists()


def test_strict_mode_rejects_previously_reconstructed_non_identical_file_and_sidecar(
    tmp_path: Path,
) -> None:
    """Previously reconstructed non-identical files + sidecar MUST NOT bypass strict mode."""
    manifest_path = _make_manifest(tmp_path, {"30": ("3001", "Original TextExtracts prose.")})
    raw_path = tmp_path / "data" / "raw" / "30.txt"
    alt_text = "Slightly different historical HTML parse prose."
    raw_path.write_text(alt_text, encoding="utf-8")

    # Write a matching sidecar as revision-level recovery would have done.
    sidecar_path = tmp_path / "data" / "raw" / RESTORED_SIDECAR_NAME
    sidecar_path.write_text(
        json.dumps(
            {
                "30": {
                    "revision_id": "3001",
                    "sha256": sha256_text(alt_text),
                    "method": "action=parse&oldid",
                }
            }
        ),
        encoding="utf-8",
    )

    # Strict mode MUST reject non-identical file despite sidecar.
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_saved_snapshot(manifest_path, strict=True)

    # Explicit non-strict mode accepts the sidecar for the exact same revision_id.
    articles = load_saved_snapshot(manifest_path, strict=False)
    assert articles[0]["text"] == alt_text


def test_strict_mode_refuses_silent_network_fallback_when_archive_missing(
    tmp_path: Path,
) -> None:
    manifest_path = _make_manifest(tmp_path, {"60": ("6001", "Prose.")})
    (tmp_path / "data" / "raw" / "60.txt").unlink()
    missing_archive = tmp_path / "data" / "snapshots" / "does-not-exist.zip"

    fail_session = _MockSession(
        lambda p, n: (_ for _ in ()).throw(AssertionError("Network must not be called!"))
    )
    with pytest.raises(FileNotFoundError, match="--allow-network-recovery"):
        load_saved_snapshot(
            manifest_path,
            archive_path=missing_archive,
            strict=True,
            allow_network_recovery=False,
            session=fail_session,
        )
    assert len(fail_session.calls) == 0


# ------------------------------------------------------------------------------
# Existing Collection & Explicit Revision-Level Network Recovery Tests
# ------------------------------------------------------------------------------


def test_collect_filters_deduplicates_and_writes_manifest(tmp_path: Path) -> None:
    prose_a = "Alpha encyclopedic text about mathematics and statistical language models. " * 10
    prose_b = "Beta encyclopedic text about geography, history, and natural sciences. " * 10

    def handler(params: dict[str, Any], call_no: int):
        pages = [
            {"pageid": 200, "title": "Beta Topic", "extract": prose_b, "revisions": [{"revid": 9200}]},
            {"pageid": 201, "title": "Foo (disambiguation)", "extract": prose_a, "revisions": [{"revid": 9201}]},
            {"pageid": 202, "title": "Short Stub", "extract": "Too short.", "revisions": [{"revid": 9202}]},
            {"pageid": 203, "title": "Duplicate Beta", "extract": "  " + prose_b, "revisions": [{"revid": 9203}]},
            {"pageid": 100, "title": "Alpha Topic", "extract": prose_a, "revisions": [{"revid": 9100}]},
        ]
        return _FakeResponse({"query": {"pages": pages}})

    session = _MockSession(handler)
    cfg = {
        "corpus": {"target_articles": 2, "min_chars": 100, "split_seed": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "manifest_path": str(tmp_path / "raw" / "manifest.json"),
        },
    }
    articles = collect(cfg, force=True, sleep_seconds=0.0, session=session)
    assert [a["id"] for a in articles] == ["100", "200"]
    assert (tmp_path / "raw" / "100.txt").exists()
    assert (tmp_path / "raw" / "200.txt").exists()
    manifest = json.loads((tmp_path / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["article_count"] == 2
    assert manifest["articles"][0]["revision_id"] == "9100"


def test_load_saved_snapshot_preserves_valid_files_with_zero_network_calls(
    tmp_path: Path,
) -> None:
    manifest_path = _make_manifest(
        tmp_path,
        {"10": ("1001", "Valid prose one."), "20": ("1002", "Valid prose two.")},
    )

    session = _MockSession(
        lambda p, n: (_ for _ in ()).throw(AssertionError("Network should not be called!"))
    )
    articles = load_saved_snapshot(manifest_path, session=session, sleep_seconds=0.0)
    assert len(articles) == 2
    assert len(session.calls) == 0
    assert articles[0]["text"] == "Valid prose one."


def test_load_saved_snapshot_raises_on_corrupted_existing_file(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"10": ("1001", "Original valid text.")})
    (tmp_path / "data" / "raw" / "10.txt").write_text("Tampered text!", encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_saved_snapshot(manifest_path, strict=True, sleep_seconds=0.0)


def test_network_recovery_refetches_only_missing_by_exact_revision_id(
    tmp_path: Path,
) -> None:
    text_10 = "Existing valid file content."
    text_20 = "Missing file content to recover by exact revid."
    manifest_path = _make_manifest(
        tmp_path, {"10": ("1001", text_10), "20": ("1002", text_20)}
    )
    missing_path = tmp_path / "data" / "raw" / "20.txt"
    missing_path.unlink()
    existing_path = tmp_path / "data" / "raw" / "10.txt"
    orig_mtime = existing_path.stat().st_mtime_ns

    def handler(params: dict[str, Any], call_no: int):
        assert params["action"] == "query"
        assert params["revids"] == "1002"
        return _FakeResponse(
            {
                "query": {
                    "pages": [
                        {
                            "pageid": 20,
                            "lastrevid": 1002,
                            "revisions": [{"revid": 1002}],
                            "extract": text_20,
                        }
                    ]
                }
            }
        )

    session = _MockSession(handler)
    articles = load_saved_snapshot(
        manifest_path,
        strict=False,
        allow_network_recovery=True,
        session=session,
        sleep_seconds=0.0,
    )
    assert len(session.calls) == 1
    assert existing_path.stat().st_mtime_ns == orig_mtime
    assert missing_path.read_text(encoding="utf-8") == text_20
    assert {a["id"]: a["text"] for a in articles} == {"10": text_10, "20": text_20}


def test_network_recovery_never_silently_uses_newer_revision(tmp_path: Path) -> None:
    original_text = "Exact historical revision prose from 2026."
    manifest_path = _make_manifest(tmp_path, {"30": ("3001", original_text)})
    (tmp_path / "data" / "raw" / "30.txt").unlink()

    def handler(params: dict[str, Any], call_no: int):
        if params["action"] == "query":
            return _FakeResponse(
                {
                    "query": {
                        "pages": [
                            {
                                "pageid": 30,
                                "lastrevid": 9999,
                                "revisions": [{"revid": 3001}],
                                "extract": "BRAND NEW EDITED LATEST REVISION TEXT",
                            }
                        ]
                    }
                }
            )
        if params["action"] == "parse":
            assert params["oldid"] == "3001"
            return _FakeResponse(
                {
                    "parse": {
                        "revid": 3001,
                        "text": "<p>Exact historical revision prose<sup>[1]</sup> from 2026.</p>",
                    }
                }
            )
        raise AssertionError(f"Unexpected action: {params}")

    session = _MockSession(handler)
    articles = load_saved_snapshot(
        manifest_path,
        strict=False,
        allow_network_recovery=True,
        session=session,
        sleep_seconds=0.0,
    )
    assert len(session.calls) == 2
    assert "BRAND NEW EDITED" not in articles[0]["text"]
    assert articles[0]["text"] == original_text


def test_network_recovery_raises_on_missing_revision_id(tmp_path: Path) -> None:
    manifest_path = _make_manifest(tmp_path, {"40": ("4001", "Some prose.")})
    (tmp_path / "data" / "raw" / "40.txt").unlink()

    session = _MockSession(
        lambda params, call_no: _FakeResponse(
            {"query": {"badrevids": [{"revid": 4001}]}}
        )
    )
    with pytest.raises(RuntimeError, match="not found on Wikipedia"):
        load_saved_snapshot(
            manifest_path,
            strict=False,
            allow_network_recovery=True,
            session=session,
            sleep_seconds=0.0,
        )


def test_network_recovery_handles_429_retry_and_persistent_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.data.collector.time.sleep", lambda _: None)
    text_50 = "Recovered after transient rate limit."
    manifest_path = _make_manifest(tmp_path, {"50": ("5001", text_50)})
    (tmp_path / "data" / "raw" / "50.txt").unlink()

    def retry_handler(params, call_no):
        if call_no == 1:
            return _FakeResponse({}, status_code=429, headers={"Retry-After": "1"})
        return _FakeResponse(
            {
                "query": {
                    "pages": [
                        {
                            "pageid": 50,
                            "lastrevid": 5001,
                            "revisions": [{"revid": 5001}],
                            "extract": text_50,
                        }
                    ]
                }
            }
        )

    session = _MockSession(retry_handler)
    articles = load_saved_snapshot(
        manifest_path,
        strict=False,
        allow_network_recovery=True,
        session=session,
        sleep_seconds=0.0,
    )
    assert len(session.calls) == 2
    assert articles[0]["text"] == text_50

    (tmp_path / "data" / "raw" / "50.txt").unlink()
    fail_session = _MockSession(lambda params, call_no: _FakeResponse({}, status_code=503))
    with pytest.raises(requests.HTTPError):
        load_saved_snapshot(
            manifest_path,
            strict=False,
            allow_network_recovery=True,
            session=fail_session,
            sleep_seconds=0.0,
        )
