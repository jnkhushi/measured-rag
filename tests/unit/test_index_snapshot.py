"""Stage A tests for snapshot metadata validation and hash verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from measured_rag.indexing.snapshot import (
    ReadOnlySnapshot,
    SnapshotMetadataError,
    SnapshotVerificationError,
    load_readonly_snapshot,
    load_snapshot_sidecar,
    verify_index_file_sha256,
)


def _valid_sidecar() -> dict:
    return {
        "snapshot_id": "snap-1",
        "dataset_id": "reliability_eval_v1",
        "dataset_version": "1.0.0",
        "index_file": "index.json",
        "index_file_sha256": "a" * 64,
        "index_content_fingerprint": "b" * 64,
        "schema_version": 1,
        "embedding_model_id": "hashing-384",
        "embedding_dimension": 384,
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_version": "1.0",
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
        "corpus_manifest_sha256": "c" * 64,
    }


def test_valid_sidecar(tmp_path: Path):
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(_valid_sidecar()), encoding="utf-8")
    data = load_snapshot_sidecar(p)
    assert data["snapshot_id"] == "snap-1"


def test_missing_sidecar(tmp_path: Path):
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(tmp_path / "missing.json")


def test_malformed_json(tmp_path: Path):
    p = tmp_path / "sidecar.json"
    p.write_text("{bad json", encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_empty_sidecar(tmp_path: Path):
    p = tmp_path / "sidecar.json"
    p.write_text("   ", encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_root_not_object(tmp_path: Path):
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_missing_required_field(tmp_path: Path):
    data = _valid_sidecar()
    del data["snapshot_id"]
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_invalid_field_type(tmp_path: Path):
    data = _valid_sidecar()
    data["schema_version"] = "one"
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_invalid_sha256_format(tmp_path: Path):
    data = _valid_sidecar()
    data["index_file_sha256"] = "zzzz"
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_empty_index_file_field(tmp_path: Path):
    data = _valid_sidecar()
    data["index_file"] = "   "
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotMetadataError):
        load_snapshot_sidecar(p)


def test_null_corpus_manifest_allowed(tmp_path: Path):
    data = _valid_sidecar()
    data["corpus_manifest_sha256"] = None
    p = tmp_path / "sidecar.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    load_snapshot_sidecar(p)


def test_verify_matching_hash(tmp_path: Path):
    p = tmp_path / "index.json"
    content = b'{"hello": "world"}'
    p.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    verify_index_file_sha256(p, expected)  # no exception


def test_verify_mismatched_hash(tmp_path: Path):
    p = tmp_path / "index.json"
    p.write_bytes(b'{"hello": "world"}')
    with pytest.raises(SnapshotVerificationError):
        verify_index_file_sha256(p, "0" * 64)


def test_verify_missing_index_file(tmp_path: Path):
    with pytest.raises(SnapshotVerificationError):
        verify_index_file_sha256(tmp_path / "missing.json", "0" * 64)


def test_verify_invalid_expected_format(tmp_path: Path):
    p = tmp_path / "index.json"
    p.write_bytes(b"{}")
    with pytest.raises(SnapshotMetadataError):
        verify_index_file_sha256(p, "not-a-hash")


def test_verify_directory_path(tmp_path: Path):
    d = tmp_path / "dir"
    d.mkdir()
    with pytest.raises(SnapshotVerificationError):
        verify_index_file_sha256(d, "0" * 64)



def _make_index(tmp_path: Path, meta: dict) -> Path:
    data = {
        "schema_version": 1,
        "embedding_dimension": 2,
        "embedding_model_id": "hashing-2",
        "index_version": "1.0",
        "sources": {},
        "chunks": {"c1": {"id": "c1", "document_id": "d1", "text": "hello", "enriched_text": None, "metadata": {}}},
        "embeddings": {"c1": [1.0, 0.0]},
    }
    data.update(meta)
    # remove placeholder fingerprint key before computing
    data.pop("index_content_fingerprint", None)
    from measured_rag.indexing.local_store import compute_index_content_fingerprint

    data["index_content_fingerprint"] = compute_index_content_fingerprint(data)
    p = tmp_path / "index.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _sidecar(index_path: Path, **overrides) -> dict:
    raw = index_path.read_bytes()
    fp_data = json.loads(raw)
    from measured_rag.indexing.local_store import compute_index_content_fingerprint

    fingerprint = compute_index_content_fingerprint(fp_data)
    sidecar = {
        "snapshot_id": "snap-1",
        "dataset_id": "ds",
        "dataset_version": "1.0.0",
        "index_file": index_path.name,
        "index_file_sha256": hashlib.sha256(raw).hexdigest(),
        "index_content_fingerprint": fingerprint,
        "schema_version": 1,
        "embedding_model_id": "hashing-2",
        "embedding_dimension": 2,
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_version": "1.0",
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
        "corpus_manifest_sha256": "c" * 64,
    }
    sidecar.update(overrides)
    # recompute fingerprint if metadata overridden in sidecar? keep as computed
    return sidecar


def test_valid_snapshot_loading(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    # compute fingerprint from actual file
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    # write sidecar
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    snap = load_readonly_snapshot(index_path, sp)
    assert isinstance(snap, ReadOnlySnapshot)
    assert snap.count_chunks() == 1
    assert snap.has_chunk("c1")
    assert snap.chunk_texts() == {"c1": "hello"}
    assert snap.get_chunk("c1")["text"] == "hello"


def test_fingerprint_mismatch(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sidecar["index_content_fingerprint"] = "0" * 64
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp)


def test_metadata_mismatch(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sidecar["chunking"] = {"strategy": "other"}
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp)


def test_model_mismatch(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp, expected_model_id="other-model")


def test_dimension_mismatch(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp, expected_dimension=999)


def test_missing_reproducibility_metadata(tmp_path: Path):
    # index missing embedding_type/chunking/source_manifest
    data = {
        "schema_version": 1,
        "embedding_dimension": 2,
        "embedding_model_id": "hashing-2",
        "sources": {},
        "chunks": {"c1": {"id": "c1", "document_id": "d1", "text": "hello", "enriched_text": None, "metadata": {}}},
        "embeddings": {"c1": [1.0, 0.0]},
    }
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps(data), encoding="utf-8")
    # sidecar claims metadata present but index lacks; hash will mismatch anyway due to fingerprint, but test legacy path via sidecar with nulls? sidecar requires non-null for some. Instead make sidecar with null metadata and matching fingerprint impossible; expect failure.
    from measured_rag.indexing.snapshot import SnapshotMetadataError

    sidecar = {
        "snapshot_id": "snap-1",
        "dataset_id": "ds",
        "dataset_version": "1.0.0",
        "index_file": index_path.name,
        "index_file_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "index_content_fingerprint": None,
        "schema_version": 1,
        "embedding_model_id": "hashing-2",
        "embedding_dimension": 2,
        "embedding_type": None,
        "embedding_normalize": None,
        "chunking": None,
        "source_manifest": None,
        "source_documents": None,
        "created_at_utc": None,
        "index_version": "1.0",
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
        "corpus_manifest_sha256": None,
    }
    # fingerprint None invalid type for sidecar (must be str) -> metadata error
    with pytest.raises(SnapshotMetadataError):
        load_readonly_snapshot(index_path, sidecar)


def test_readonly_wrapper_no_mutation_methods():
    assert not hasattr(ReadOnlySnapshot, "save")
    assert not hasattr(ReadOnlySnapshot, "upsert")
    assert not hasattr(ReadOnlySnapshot, "upsert_chunk")
    assert not hasattr(ReadOnlySnapshot, "upsert_document")


def test_returned_objects_do_not_mutate_store(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    snap = load_readonly_snapshot(index_path, sp)
    chunks = snap.all_chunks()
    chunks[0]["text"] = "MUTATED"
    assert snap.get_chunk("c1")["text"] == "hello"
    ct = snap.chunk_texts()
    ct["c1"] = "MUTATED"
    assert snap.chunk_texts()["c1"] == "hello"


def test_hash_before_load_failure(tmp_path: Path):
    meta = {
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_content_fingerprint": None,
    }
    index_path = _make_index(tmp_path, meta)
    sidecar = _sidecar(index_path)
    sidecar["index_file_sha256"] = "0" * 64
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp)


def test_missing_index_file(tmp_path: Path):
    index_path = tmp_path / "missing.json"
    sidecar = {
        "snapshot_id": "snap-1",
        "dataset_id": "ds",
        "dataset_version": "1.0.0",
        "index_file": "missing.json",
        "index_file_sha256": "0" * 64,
        "index_content_fingerprint": "0" * 64,
        "schema_version": 1,
        "embedding_model_id": "hashing-2",
        "embedding_dimension": 2,
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "d1"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_version": "1.0",
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
        "corpus_manifest_sha256": "c" * 64,
    }
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sidecar), encoding="utf-8")
    from measured_rag.indexing.snapshot import SnapshotVerificationError

    with pytest.raises(SnapshotVerificationError):
        load_readonly_snapshot(index_path, sp)

