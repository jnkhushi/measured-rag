"""Snapshot metadata validation and hash verification (P2-D2-D Stage A).

Read-only helpers for validating snapshot sidecar metadata and verifying the
SHA-256 of an index file. Does not load, copy, rebuild, or mutate any index.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from measured_rag.domain.entities import RankedResult
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError

_REQUIRED_SIDECAR_FIELDS: dict[str, type | tuple[type, ...]] = {
    "snapshot_id": str,
    "dataset_id": str,
    "dataset_version": str,
    "index_file": str,
    "index_file_sha256": str,
    "index_content_fingerprint": str,
    "schema_version": int,
    "embedding_model_id": (str, type(None)),
    "embedding_dimension": (int, type(None)),
    "embedding_type": (str, type(None)),
    "embedding_normalize": (bool, type(None)),
    "chunking": (dict, type(None)),
    "source_manifest": (dict, type(None)),
    "source_documents": (list, type(None)),
    "created_at_utc": (str, type(None)),
    "index_version": (str, type(None)),
    "snapshot_created_at_utc": str,
    "corpus_manifest_sha256": (str, type(None)),
}

_SHA256_HEX_LEN = 64


class SnapshotMetadataError(ValueError):
    """Raised when snapshot sidecar metadata is missing or malformed."""


class SnapshotVerificationError(ValueError):
    """Raised when snapshot index hash verification fails."""


def _is_sha256_hex(value: str) -> bool:
    if not isinstance(value, str) or len(value) != _SHA256_HEX_LEN:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def load_snapshot_sidecar(path: str | Path) -> dict[str, Any]:
    """Load and validate a snapshot sidecar JSON file.

    Returns the validated mapping. Raises SnapshotMetadataError on any
    missing/malformed field. Does not read or load the index file.
    """
    p = Path(path)
    if not p.exists():
        raise SnapshotMetadataError(f"snapshot sidecar not found: {p}")
    if not p.is_file():
        raise SnapshotMetadataError(f"snapshot sidecar is not a file: {p}")
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise SnapshotMetadataError(f"unable to read snapshot sidecar: {exc}") from exc
    if raw.strip() == "":
        raise SnapshotMetadataError("snapshot sidecar is empty")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SnapshotMetadataError(f"malformed snapshot sidecar JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise SnapshotMetadataError("snapshot sidecar root must be an object")
    for field, expected_type in _REQUIRED_SIDECAR_FIELDS.items():
        if field not in data:
            raise SnapshotMetadataError(f"snapshot sidecar missing required field: {field}")
        value = data[field]
        if not isinstance(value, expected_type):
            raise SnapshotMetadataError(
                f"snapshot sidecar field {field!r} has invalid type: expected {expected_type}, got {type(value).__name__}"
            )
    if not _is_sha256_hex(data["index_file_sha256"]):
        raise SnapshotMetadataError("snapshot sidecar field 'index_file_sha256' must be a 64-character hex SHA-256")
    if data["corpus_manifest_sha256"] is not None and not _is_sha256_hex(data["corpus_manifest_sha256"]):
        raise SnapshotMetadataError("snapshot sidecar field 'corpus_manifest_sha256' must be a 64-character hex SHA-256 or null")
    if not isinstance(data["index_file"], str) or not data["index_file"].strip():
        raise SnapshotMetadataError("snapshot sidecar field 'index_file' must be a non-empty string")
    if not isinstance(data["snapshot_id"], str) or not data["snapshot_id"].strip():
        raise SnapshotMetadataError("snapshot sidecar field 'snapshot_id' must be a non-empty string")
    if not isinstance(data["dataset_id"], str) or not data["dataset_id"].strip():
        raise SnapshotMetadataError("snapshot sidecar field 'dataset_id' must be a non-empty string")
    if not isinstance(data["dataset_version"], str) or not data["dataset_version"].strip():
        raise SnapshotMetadataError("snapshot sidecar field 'dataset_version' must be a non-empty string")
    if not isinstance(data["index_content_fingerprint"], str) or not data["index_content_fingerprint"].strip():
        raise SnapshotMetadataError("snapshot sidecar field 'index_content_fingerprint' must be a non-empty string")
    if isinstance(data["schema_version"], bool) or data["schema_version"] <= 0:
        raise SnapshotMetadataError("snapshot sidecar field 'schema_version' must be a positive integer")
    if data["embedding_dimension"] is not None and (
        isinstance(data["embedding_dimension"], bool) or data["embedding_dimension"] <= 0
    ):
        raise SnapshotMetadataError("snapshot sidecar field 'embedding_dimension' must be a positive integer or null")
    return data


def verify_index_file_sha256(index_path: str | Path, expected: str) -> None:
    """Verify SHA-256 of the index file bytes against expected hex digest.

    Does not parse or load the index. Raises SnapshotVerificationError on mismatch
    or I/O failure.
    """
    if not _is_sha256_hex(expected):
        raise SnapshotMetadataError("expected SHA-256 must be a 64-character hex string")
    p = Path(index_path)
    if not p.exists():
        raise SnapshotVerificationError(f"index file not found: {p}")
    if not p.is_file():
        raise SnapshotVerificationError(f"index path is not a file: {p}")
    h = hashlib.sha256()
    try:
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError as exc:
        raise SnapshotVerificationError(f"unable to read index file: {exc}") from exc
    actual = h.hexdigest()
    if actual != expected:
        raise SnapshotVerificationError(
            f"snapshot index SHA-256 mismatch: expected {expected}, got {actual}"
        )

''


class ReadOnlySnapshot:
    """Read-only view over a verified LocalVectorStore snapshot.

    Uses composition; the underlying store is not exposed. Mutation methods are
    intentionally absent.
    """

    def __init__(self, store: LocalVectorStore) -> None:
        self._store = store

    def search(self, query_vector: Sequence[float], top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        results = self._store.search(query_vector, top_k=top_k, **kwargs)
        return [copy.deepcopy(r) for r in results]

    def chunk_texts(self) -> dict[str, str]:
        return copy.deepcopy(self._store.chunk_texts())

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        rec = self._store.get_chunk(chunk_id)
        return copy.deepcopy(rec) if rec is not None else None

    def get_source(self, document_id: str) -> dict[str, Any] | None:
        rec = self._store.get_source(document_id)
        return copy.deepcopy(rec) if rec is not None else None

    def all_chunks(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(c) for c in self._store.all_chunks()]

    def count_chunks(self) -> int:
        return self._store.count_chunks()

    def has_chunk(self, chunk_id: str) -> bool:
        return self._store.has_chunk(chunk_id)

    def get_index_metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self._store.get_index_metadata())


def load_readonly_snapshot(
    index_path: str | Path,
    sidecar: dict[str, Any] | str | Path,
    expected_model_id: str | None = None,
    expected_dimension: int | None = None,
) -> ReadOnlySnapshot:
    """Verify and load a read-only snapshot (Stage B).

    Verification order:
    1. sidecar metadata validation
    2. index file SHA-256
    3. load index
    4. internal fingerprint match
    5. duplicated metadata match
    6. model/dimension compatibility
    7. reject legacy/missing reproducibility metadata
    """
    if isinstance(sidecar, (str, Path)):
        sidecar_data = load_snapshot_sidecar(sidecar)
    else:
        if not isinstance(sidecar, dict):
            raise SnapshotMetadataError("sidecar must be a mapping or path")
        for field, expected_type in _REQUIRED_SIDECAR_FIELDS.items():
            if field not in sidecar:
                raise SnapshotMetadataError(f"snapshot sidecar missing required field: {field}")
            if not isinstance(sidecar[field], expected_type):
                raise SnapshotMetadataError(f"snapshot sidecar field {field!r} has invalid type")
        sidecar_data = sidecar

    verify_index_file_sha256(index_path, sidecar_data["index_file_sha256"])

    model_id = sidecar_data["embedding_model_id"] if expected_model_id is None else expected_model_id
    dimension = sidecar_data["embedding_dimension"] if expected_dimension is None else expected_dimension

    try:
        store = LocalVectorStore(
            path=index_path,
            embedding_dimension=dimension,
            embedding_model_id=model_id,
            auto_load=True,
        )
    except LocalVectorStoreError as exc:
        raise SnapshotVerificationError(f"failed to load index: {exc}") from exc

    loaded_fp = store.index_content_fingerprint
    if loaded_fp != sidecar_data["index_content_fingerprint"]:
        raise SnapshotVerificationError(
            f"snapshot index content fingerprint mismatch: expected {sidecar_data['index_content_fingerprint']}, got {loaded_fp}"
        )

    loaded_meta = store.get_index_metadata()
    duplicated_fields = [
        "schema_version",
        "embedding_model_id",
        "embedding_dimension",
        "embedding_type",
        "embedding_normalize",
        "chunking",
        "source_manifest",
        "source_documents",
        "created_at_utc",
        "index_version",
    ]
    for field in duplicated_fields:
        if sidecar_data.get(field) != loaded_meta.get(field):
            raise SnapshotVerificationError(f"snapshot metadata mismatch: {field}")

    if loaded_meta.get("index_content_fingerprint") is None:
        raise SnapshotVerificationError("legacy index missing index_content_fingerprint")
    if loaded_meta.get("embedding_type") is None and loaded_meta.get("embedding_model_id") is None:
        raise SnapshotVerificationError("legacy index missing embedding metadata")
    if loaded_meta.get("chunking") is None and loaded_meta.get("source_manifest") is None:
        raise SnapshotVerificationError("legacy index missing chunking/source metadata")

    if expected_model_id is not None and loaded_meta.get("embedding_model_id") != expected_model_id:
        raise SnapshotVerificationError("incompatible embedding model id")
    if expected_dimension is not None and loaded_meta.get("embedding_dimension") != expected_dimension:
        raise SnapshotVerificationError("incompatible embedding dimension")

    return ReadOnlySnapshot(store)
