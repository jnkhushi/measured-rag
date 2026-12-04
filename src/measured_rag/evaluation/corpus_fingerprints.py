"""Deterministic corpus normalization and fingerprinting (P2-D2-E Stage B)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_APPROVED_SOURCE_ID = "nist-csf-2.0-overview"
_SHA256_HEX_LEN = 64


class CorpusFingerprintError(ValueError):
    """Raised for invalid corpus inputs or fingerprint data."""


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    title: str
    source_url: str
    publication_date: str
    version: str
    content: str


def _is_sha256_hex(value: str) -> bool:
    if not isinstance(value, str) or len(value) != _SHA256_HEX_LEN:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def normalize_source_text(raw: str | bytes) -> str:
    """Normalize source text deterministically.

    - Decode UTF-8 (reject invalid).
    - Remove BOM.
    - NFC Unicode normalization.
    - CRLF/CR -> LF.
    - Trim leading/trailing whitespace only.
    - Preserve internal whitespace exactly.
    """
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CorpusFingerprintError(f"invalid UTF-8 source text: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise CorpusFingerprintError("source text must be str or bytes")
    if text.startswith("\ufeff"):
        text = text[1:]
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.strip()
    return text


def source_content_sha256(normalized_text: str) -> str:
    if not isinstance(normalized_text, str):
        raise CorpusFingerprintError("normalized text must be a string")
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def compute_source_content_sha256(raw: str | bytes) -> str:
    return source_content_sha256(normalize_source_text(raw))


def _validate_sources(sources: list[SourceRecord]) -> None:
    if not isinstance(sources, list) or len(sources) == 0:
        raise CorpusFingerprintError("sources must be a non-empty list")
    ids = [s.source_id for s in sources]
    if len(set(ids)) != len(ids):
        raise CorpusFingerprintError("duplicate source IDs")
    for sid in ids:
        if sid != _APPROVED_SOURCE_ID:
            raise CorpusFingerprintError(f"unexpected source ID: {sid}")


def corpus_content_fingerprint(sources: list[SourceRecord]) -> str:
    _validate_sources(sources)
    payload = {
        "sources": sorted(
            [{"id": s.source_id, "content_sha256": compute_source_content_sha256(s.content)} for s in sources],
            key=lambda x: x["id"],
        )
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def manifest_fingerprint(
    manifest_id: str,
    manifest_version: str,
    corpus_id: str,
    corpus_version: str,
    sources: list[SourceRecord],
) -> str:
    _validate_sources(sources)
    payload = {
        "manifest_id": manifest_id,
        "manifest_version": manifest_version,
        "corpus_id": corpus_id,
        "corpus_version": corpus_version,
        "sources": sorted(
            [
                {
                    "id": s.source_id,
                    "title": s.title,
                    "source_url": s.source_url,
                    "publication_date": s.publication_date,
                    "version": s.version,
                }
                for s in sources
            ],
            key=lambda x: x["id"],
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_source_text(path: str | Path) -> str:
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise CorpusFingerprintError(f"source file not found: {p}")
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise CorpusFingerprintError(f"unable to read source file: {exc}") from exc
    return normalize_source_text(raw)


def validate_sha256_hex(value: str) -> None:
    if not _is_sha256_hex(value):
        raise CorpusFingerprintError("invalid SHA-256 hex string")
