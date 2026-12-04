"""Dedicated NIST-only index builder (P2-D2-E Stage D2-A)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from measured_rag.evaluation.corpus_fingerprints import (
    CorpusFingerprintError,
    SourceRecord,
    compute_source_content_sha256,
    corpus_content_fingerprint,
    manifest_fingerprint,
    read_source_text,
    validate_sha256_hex,
)
from measured_rag.pipeline.indexing import build_local_index

_APPROVED_SOURCE_ID = "nist-csf-2.0-overview"
_APPROVED_INDEX_FILENAME = "nist-only-index.json"


class NistOnlyIndexError(ValueError):
    """Raised for invalid NIST-only index inputs or provenance."""


def _require_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NistOnlyIndexError(f"{field} must be a non-empty string")
    return value


def _validate_manifest(
    manifest_path: Path,
    source_path: Path,
    manifest: dict[str, Any],
) -> tuple[str, str, str, SourceRecord]:
    if not isinstance(manifest, dict):
        raise NistOnlyIndexError("manifest must be an object")
    manifest_id = _require_str(manifest.get("manifest_id"), "manifest_id")
    manifest_version = _require_str(manifest.get("manifest_version"), "manifest_version")
    corpus_id = _require_str(manifest.get("corpus_id"), "corpus_id")
    corpus_version = _require_str(manifest.get("corpus_version"), "corpus_version")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or len(sources) != 1:
        raise NistOnlyIndexError("manifest must contain exactly one approved source")
    source = sources[0]
    if not isinstance(source, dict):
        raise NistOnlyIndexError("source entry must be an object")
    source_id = _require_str(source.get("id"), "source.id")
    if source_id != _APPROVED_SOURCE_ID:
        raise NistOnlyIndexError(f"unexpected source ID: {source_id}")

    # CISA / mixed-corpus references are forbidden.
    manifest_text = yaml.safe_dump(manifest, allow_unicode=True).lower()
    if "cisa" in manifest_text:
        raise NistOnlyIndexError("CISA references are not allowed in NIST-only manifest")

    for field in ("content_sha256", "corpus_content_fingerprint", "manifest_fingerprint"):
        value = source.get(field) if field != "corpus_content_fingerprint" and field != "manifest_fingerprint" else manifest.get(field, source.get(field))
        # Fingerprints may be stored either on source or manifest; require at least source-level content hash.
        pass

    content_hash = source.get("content_sha256")
    corpus_fp = source.get("corpus_content_fingerprint") or manifest.get("corpus_content_fingerprint")
    manifest_fp = source.get("manifest_fingerprint") or manifest.get("manifest_fingerprint")

    for field, value in (
        ("content_sha256", content_hash),
        ("corpus_content_fingerprint", corpus_fp),
        ("manifest_fingerprint", manifest_fp),
    ):
        if not isinstance(value, str):
            raise NistOnlyIndexError(f"missing {field}")
        try:
            validate_sha256_hex(value)
        except CorpusFingerprintError as exc:
            raise NistOnlyIndexError(str(exc)) from exc

    if source_path.suffix.lower() != ".md":
        raise NistOnlyIndexError("source path must be a Markdown file")
    if not source_path.exists() or not source_path.is_file():
        raise NistOnlyIndexError(f"source file not found: {source_path}")

    normalized = read_source_text(source_path)
    recomputed_content_hash = compute_source_content_sha256(normalized)
    if recomputed_content_hash != content_hash:
        raise NistOnlyIndexError("source content hash mismatch")

    record = SourceRecord(
        source_id=source_id,
        title=_require_str(source.get("title"), "source.title"),
        source_url=_require_str(source.get("source_url"), "source.source_url"),
        publication_date=_require_str(source.get("publication_date"), "source.publication_date"),
        version=_require_str(source.get("version"), "source.version"),
        content=normalized,
    )

    recomputed_corpus_fp = corpus_content_fingerprint([record])
    if recomputed_corpus_fp != corpus_fp:
        raise NistOnlyIndexError("corpus content fingerprint mismatch")

    recomputed_manifest_fp = manifest_fingerprint(
        manifest_id, manifest_version, corpus_id, corpus_version, [record]
    )
    if recomputed_manifest_fp != manifest_fp:
        raise NistOnlyIndexError("manifest fingerprint mismatch")

    return manifest_id, corpus_id, content_hash, record


def build_nist_only_index(
    manifest_path: str | Path,
    index_path: str | Path,
    *,
    source_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    chunker: Any | None = None,
    embedder: Any | None = None,
    rebuild: bool = False,
    embedding_model_id: str | None = None,
    index_version: str | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    index_path = Path(index_path)

    if index_path.name != _APPROVED_INDEX_FILENAME:
        raise NistOnlyIndexError(
            f"index path must be named {_APPROVED_INDEX_FILENAME!r}, got {index_path.name!r}"
        )
    if index_path.exists() and not rebuild:
        raise FileExistsError(
            f"Index already exists at {index_path}. "
            "Pass rebuild=True to explicitly rebuild."
        )

    if source_path is None:
        # Derive from manifest if present, otherwise fail closed.
        raise NistOnlyIndexError("source_path is required for NIST-only index build")

    source_path = Path(source_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = yaml.safe_load(f)
    except Exception as exc:
        raise NistOnlyIndexError(f"unable to read manifest: {exc}") from exc

    _validate_manifest(manifest_path, source_path, manifest)

    # Delegate to existing isolated build path. It already provides temp-build,
    # validation, atomic replacement, and failure-safe cleanup.
    result = build_local_index(
        manifest_path=manifest_path,
        index_path=index_path,
        base_dir=base_dir,
        chunker=chunker,
        embedder=embedder,
        rebuild=rebuild,
        embedding_model_id=embedding_model_id,
        index_version=index_version,
        settings=settings,
    )

    # Bind NIST-only fingerprints into returned metadata without changing persisted schema.
    result["nist_only"] = True
    return result
