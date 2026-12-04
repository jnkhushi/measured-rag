"""NIST-only snapshot provenance integration (P2-D2-E Stage D2-B)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from measured_rag.indexing.snapshot import (
    SnapshotMetadataError,
    SnapshotVerificationError,
    load_readonly_snapshot,
    load_snapshot_sidecar,
    verify_index_file_sha256,
)

_APPROVED_SOURCE_ID = "nist-csf-2.0-overview"


class NistOnlySnapshotError(ValueError):
    """Raised for invalid NIST-only snapshot provenance."""


def _require(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NistOnlySnapshotError(f"{field} must be a non-empty string")
    return value


def load_nist_only_snapshot(
    index_path: str | Path,
    sidecar: Any,
    *,
    expected_dataset_id: str,
    expected_snapshot_id: str,
    expected_manifest_id: str = "nist-only-corpus",
    expected_manifest_version: str = "1.0.0",
    expected_corpus_id: str = "nist-only",
    expected_corpus_version: str = "1.0.0",
    expected_manifest_fingerprint: str | None = None,
    expected_corpus_content_fingerprint: str | None = None,
    expected_source_content_sha256: str | None = None,
    expected_model_id: str | None = None,
    expected_dimension: int | None = None,
) -> Any:
    if isinstance(sidecar, (str, Path)):
        sidecar_data = load_snapshot_sidecar(sidecar)
    elif isinstance(sidecar, dict):
        sidecar_data = load_snapshot_sidecar if False else sidecar
        # validate minimal required fields by delegating through a temp? Instead basic check.
        for field in ("snapshot_id", "dataset_id"):
            if field not in sidecar_data:
                raise SnapshotMetadataError(f"snapshot sidecar missing required field: {field}")
    else:
        raise SnapshotMetadataError("sidecar must be a mapping or path")

    # If a dict was passed, ensure it has base required fields by attempting conversion via direct validation.
    if isinstance(sidecar, dict):
        # Re-run required-field checks consistent with load_snapshot_sidecar.
        from measured_rag.indexing.snapshot import _REQUIRED_SIDECAR_FIELDS

        for field, expected_type in _REQUIRED_SIDECAR_FIELDS.items():
            if field not in sidecar_data:
                raise SnapshotMetadataError(f"snapshot sidecar missing required field: {field}")
            if not isinstance(sidecar_data[field], expected_type):
                raise SnapshotMetadataError(f"snapshot sidecar field {field!r} has invalid type")

    # 2. expected dataset/snapshot IDs
    if sidecar_data.get("dataset_id") != expected_dataset_id:
        raise NistOnlySnapshotError("unexpected dataset_id")
    if sidecar_data.get("snapshot_id") != expected_snapshot_id:
        raise NistOnlySnapshotError("unexpected snapshot_id")

    # 3. NIST-only manifest/corpus identity and fingerprints
    nist_fields = {
        "nist_only_manifest_id": expected_manifest_id,
        "nist_only_manifest_version": expected_manifest_version,
        "nist_only_corpus_id": expected_corpus_id,
        "nist_only_corpus_version": expected_corpus_version,
    }
    for field, expected in nist_fields.items():
        if sidecar_data.get(field) != expected:
            raise NistOnlySnapshotError(f"invalid {field}")

    manifest_fp = _require(sidecar_data.get("manifest_fingerprint"), "manifest_fingerprint")
    corpus_fp = _require(sidecar_data.get("corpus_content_fingerprint"), "corpus_content_fingerprint")
    if expected_manifest_fingerprint is not None and manifest_fp != expected_manifest_fingerprint:
        raise NistOnlySnapshotError("manifest fingerprint mismatch")
    if expected_corpus_content_fingerprint is not None and corpus_fp != expected_corpus_content_fingerprint:
        raise NistOnlySnapshotError("corpus content fingerprint mismatch")

    source_id = _require(sidecar_data.get("approved_source_id"), "approved_source_id")
    if source_id != _APPROVED_SOURCE_ID:
        raise NistOnlySnapshotError("unexpected approved source ID")
    source_hash = _require(sidecar_data.get("source_content_sha256"), "source_content_sha256")
    if expected_source_content_sha256 is not None and source_hash != expected_source_content_sha256:
        raise NistOnlySnapshotError("source content hash mismatch")

    # 4. reject CISA / mixed corpus provenance
    lowered = str(sidecar_data).lower()
    if "cisa" in lowered or "mixed" in lowered:
        raise NistOnlySnapshotError("CISA or mixed-corpus provenance is not allowed")

    # 5. verify index SHA before loading
    verify_index_file_sha256(index_path, sidecar_data["index_file_sha256"])

    # 6. load via existing safe read-only mechanism
    snapshot = load_readonly_snapshot(
        index_path=index_path,
        sidecar=sidecar_data,
        expected_model_id=expected_model_id,
        expected_dimension=expected_dimension,
    )

    # 7-9. verify internal fingerprint, provenance, embedding/chunking
    meta = snapshot.get_index_metadata()
    if meta.get("index_content_fingerprint") != sidecar_data["index_content_fingerprint"]:
        raise SnapshotVerificationError("internal index fingerprint mismatch")

    source_docs = meta.get("source_documents") or []
    if any(d.get("id") != _APPROVED_SOURCE_ID for d in source_docs):
        raise NistOnlySnapshotError("unexpected source in index provenance")

    # 10. return read-only interface
    return snapshot
