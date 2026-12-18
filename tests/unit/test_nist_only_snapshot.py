from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from measured_rag.indexing.nist_only_snapshot import (
    NistOnlySnapshotError,
    load_nist_only_snapshot,
)
from measured_rag.indexing.snapshot import SnapshotVerificationError


def _make_index(tmp_path: Path) -> Path:
    import json
    data = {
        "schema_version": 1,
        "embedding_dimension": 2,
        "embedding_model_id": "hashing-2",
        "index_version": "1.0",
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "nist-csf-2.0-overview"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "sources": {},
        "chunks": {"c1": {"id": "c1", "document_id": "d1", "text": "hello", "enriched_text": None, "metadata": {}}},
        "embeddings": {"c1": [1.0, 0.0]},
    }
    from measured_rag.indexing.local_store import compute_index_content_fingerprint

    data["index_content_fingerprint"] = compute_index_content_fingerprint(data)
    p = tmp_path / "nist-only-index.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _sidecar(index_path: Path, **overrides) -> dict:
    raw = index_path.read_bytes()
    from measured_rag.indexing.local_store import compute_index_content_fingerprint

    fp = compute_index_content_fingerprint(json.loads(raw))
    sidecar = {
        "snapshot_id": "snap-1",
        "dataset_id": "ds",
        "dataset_version": "1.0.0",
        "index_file": index_path.name,
        "index_file_sha256": hashlib.sha256(raw).hexdigest(),
        "index_content_fingerprint": fp,
        "schema_version": 1,
        "embedding_model_id": "hashing-2",
        "embedding_dimension": 2,
        "embedding_type": "hashing",
        "embedding_normalize": True,
        "chunking": {"strategy": "fixed"},
        "source_manifest": {"id": "m1"},
        "source_documents": [{"id": "nist-csf-2.0-overview"}],
        "created_at_utc": "2026-01-01T00:00:00Z",
        "index_version": "1.0",
        "snapshot_created_at_utc": "2026-01-02T00:00:00Z",
        "corpus_manifest_sha256": "c" * 64,
        "nist_only_manifest_id": "nist-only-corpus",
        "nist_only_manifest_version": "1.0.0",
        "nist_only_corpus_id": "nist-only",
        "nist_only_corpus_version": "1.0.0",
        "manifest_fingerprint": "d" * 64,
        "corpus_content_fingerprint": "e" * 64,
        "approved_source_id": "nist-csf-2.0-overview",
        "source_content_sha256": "f" * 64,
    }
    sidecar.update(overrides)
    return sidecar


def test_valid(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    snap = load_nist_only_snapshot(
        idx,
        sp,
        expected_dataset_id="ds",
        expected_snapshot_id="snap-1",
    )
    assert snap.count_chunks() == 1


def test_wrong_dataset(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(NistOnlySnapshotError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="other", expected_snapshot_id="snap-1")


def test_wrong_manifest_fingerprint(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, manifest_fingerprint="0" * 64)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(NistOnlySnapshotError):
        load_nist_only_snapshot(
            idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1",
            expected_manifest_fingerprint="d" * 64,
        )


def test_wrong_source_id(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, approved_source_id="other")
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(NistOnlySnapshotError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_cisa_rejected(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sc["source_manifest"] = {"id": "cisa"}
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(NistOnlySnapshotError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_sha_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, index_file_sha256="0" * 64)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_internal_fingerprint_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sc["index_content_fingerprint"] = "0" * 64
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_readonly_no_mutation(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    snap = load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")
    assert not hasattr(snap, "save")
    assert not hasattr(snap, "upsert")
def test_duplicated_metadata_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    sc2 = json.loads(sp.read_text(encoding="utf-8"))
    sc2["chunking"] = {"strategy": "other"}
    sp.write_text(json.dumps(sc2), encoding="utf-8")
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_embedding_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    for field, bad in (("embedding_model_id", "other-model"), ("embedding_type", "dense"), ("embedding_normalize", False)):
        sc = _sidecar(idx)
        sc[field] = bad
        sp = tmp_path / "sidecar.json"
        sp.write_text(json.dumps(sc), encoding="utf-8")
        with pytest.raises(SnapshotVerificationError):
            load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_dimension_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, embedding_dimension=999)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_chunking_mismatch(tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, chunking={"strategy": "other", "chunk_size": 999})
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")


def test_sha_checked_before_load(monkeypatch, tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, index_file_sha256="0" * 64)
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")

    called = {"value": False}

    def fake_load(*args, **kwargs):
        called["value"] = True
        raise AssertionError("index loader should not be called")

    monkeypatch.setattr("measured_rag.indexing.nist_only_snapshot.load_readonly_snapshot", fake_load)
    with pytest.raises(SnapshotVerificationError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")
    assert called["value"] is False


def test_invalid_provenance_checked_before_load(monkeypatch, tmp_path: Path):
    idx = _make_index(tmp_path)
    sc = _sidecar(idx, approved_source_id="other")
    sp = tmp_path / "sidecar.json"
    sp.write_text(json.dumps(sc), encoding="utf-8")

    called = {"value": False}

    def fake_load(*args, **kwargs):
        called["value"] = True
        raise AssertionError("index loader should not be called")

    monkeypatch.setattr("measured_rag.indexing.nist_only_snapshot.load_readonly_snapshot", fake_load)
    with pytest.raises(NistOnlySnapshotError):
        load_nist_only_snapshot(idx, sp, expected_dataset_id="ds", expected_snapshot_id="snap-1")
    assert called["value"] is False
