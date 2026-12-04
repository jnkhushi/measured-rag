"""P3.2 tests for DocumentStoreAccessor (coordinated, detached reads).

Verifies: exactly one transaction per public read (no nested acquisition /
deadlock), detached results, registry/index consistency, fail-closed
acquisition, and that the accessor shares the service's lock domain.
Cross-process read-during-write consistency is in test_document_upload_p32.py.
Isolated temp dirs; no protected data; no external providers.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from measured_rag import file_lock
from measured_rag.document_registry import DocumentRecord, DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.file_lock import LockAcquisitionError, LockManager
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.store_accessor import (
    DocumentSnapshot,
    DocumentStoreAccessor,
    RetrievalSnapshot,
)

PUBLIC_READS = [
    ("read_document_management_snapshot", ()),
    ("read_retrieval_snapshot", ()),
    ("read_index_chunks", ()),
    ("read_index_store", ()),
    ("read_source", ("DOC",)),
    ("read_chunk", ("CHUNK",)),
    ("read_registry_record", ("DOC",)),
]


@pytest.fixture
def populated(tmp_path: Path):
    storage = tmp_path / "storage"
    storage.mkdir()
    index_path, registry_path = tmp_path / "index.json", tmp_path / "registry.json"
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    (storage / "a.txt").write_text("alpha document text " * 40, encoding="utf-8")
    (storage / "b.txt").write_text("beta document text " * 40, encoding="utf-8")
    a = svc.upload("a.txt")
    b = svc.upload("b.txt")
    assert a.action == b.action == "new"
    acc = DocumentStoreAccessor(storage, index_path=index_path, registry_path=registry_path, lock_timeout=5)
    return acc, svc, a, b, index_path, registry_path


def _args(args, a, chunk_id):
    return tuple(a.document_id if x == "DOC" else chunk_id if x == "CHUNK" else x for x in args)


@pytest.mark.parametrize("method,args", PUBLIC_READS)
def test_each_public_read_uses_exactly_one_transaction(populated, monkeypatch, method, args):
    acc, _svc, a, _b, index_path, _ = populated
    chunk_id = LocalVectorStore(index_path).all_chunks()[0]["id"]
    real = LockManager.transaction
    calls = []

    def counting(self, storage_root, timeout=file_lock.DEFAULT_LOCK_TIMEOUT):
        calls.append(storage_root)
        return real(self, storage_root, timeout)

    monkeypatch.setattr(LockManager, "transaction", counting)
    getattr(acc, method)(*_args(args, a, chunk_id))
    assert len(calls) == 1


@pytest.mark.parametrize("method,args", PUBLIC_READS)
def test_reads_fail_closed_while_lock_held(populated, method, args):
    acc, _svc, a, _b, _i, _r = populated
    acc.lock_timeout = 0
    entered, release = threading.Event(), threading.Event()

    def holder():
        with LockManager().transaction(acc.storage_root, timeout=5):
            entered.set()
            release.wait(30)

    t = threading.Thread(target=holder)
    t.start()
    try:
        assert entered.wait(30)
        with pytest.raises(LockAcquisitionError):
            getattr(acc, method)(*_args(args, a, "x"))
    finally:
        release.set()
        t.join(30)


def test_document_management_snapshot_matches_persisted_state(populated):
    acc, _svc, a, b, index_path, registry_path = populated
    snap = acc.read_document_management_snapshot()
    assert isinstance(snap, DocumentSnapshot)
    assert set(snap.records) == {a.document_id, b.document_id}
    assert all(isinstance(r, DocumentRecord) for r in snap.records.values())
    assert snap.chunks == LocalVectorStore(index_path).all_chunks()
    for doc_id, rec in snap.records.items():
        assert set(rec.chunk_ids) == {c["id"] for c in snap.chunks if c["document_id"] == doc_id}


def test_retrieval_snapshot_complete_and_consistent(populated):
    acc, _svc, a, b, index_path, _ = populated
    snap = acc.read_retrieval_snapshot()
    assert isinstance(snap, RetrievalSnapshot)
    chunks, embeddings, sources = LocalVectorStore(index_path).snapshot_all()
    assert snap.chunks == [chunks[c] for c in sorted(chunks)]
    assert snap.embeddings == embeddings
    assert snap.sources == sources
    assert set(snap.sources) == {a.document_id, b.document_id}
    assert {c["id"] for c in snap.chunks} == set(snap.embeddings)


def test_results_are_detached_from_persisted_and_live_state(populated):
    acc, svc, a, _b, _i, _r = populated
    snap = acc.read_retrieval_snapshot()
    snap.chunks[0]["text"] = "MUTATED"
    next(iter(snap.embeddings.values()))[0] = 12345.0
    snap.sources[a.document_id]["metadata"]["filename"] = "MUTATED"
    snap.records[a.document_id].chunk_ids.clear()
    dm = acc.read_document_management_snapshot()
    dm.chunks[0]["metadata"]["x"] = 1
    rec = acc.read_registry_record(a.document_id)
    rec.chunk_ids.append("bogus")
    src = acc.read_source(a.document_id)
    src["metadata"]["filename"] = "MUTATED"

    fresh = acc.read_retrieval_snapshot()
    assert "MUTATED" not in {c["text"] for c in fresh.chunks}
    assert 12345.0 not in {v[0] for v in fresh.embeddings.values()}
    assert fresh.sources[a.document_id]["metadata"]["filename"] == "a.txt"
    assert sorted(fresh.records[a.document_id].chunk_ids) == a_chunk_ids(fresh, a.document_id)
    assert "bogus" not in acc.read_registry_record(a.document_id).chunk_ids
    # The service's live in-memory store is untouched too.
    assert "MUTATED" not in {c["text"] for c in svc.index.all_chunks()}


def a_chunk_ids(snap, doc_id):
    return sorted(c["id"] for c in snap.chunks if c["document_id"] == doc_id)


def test_snapshot_objects_are_frozen(populated):
    acc = populated[0]
    snap = acc.read_document_management_snapshot()
    with pytest.raises(AttributeError):
        snap.records = {}  # type: ignore[misc]


def test_reads_see_latest_commit_and_deletion(populated):
    acc, svc, a, b, _i, _r = populated
    svc.delete_document(a.document_id)
    snap = acc.read_document_management_snapshot()
    assert set(snap.records) == {b.document_id}
    assert {c["document_id"] for c in snap.chunks} == {b.document_id}
    assert acc.read_source(a.document_id) is None
    assert acc.read_registry_record(a.document_id) is None


def test_point_lookups(populated):
    acc, _svc, a, _b, index_path, _ = populated
    chunk = LocalVectorStore(index_path).all_chunks()[0]
    assert acc.read_chunk(chunk["id"]) == chunk
    assert acc.read_chunk("missing") is None
    assert acc.read_source(a.document_id)["metadata"]["filename"] == "a.txt"
    assert acc.read_registry_record(a.document_id).version == 1
    assert len(acc.read_index_chunks()) == len(LocalVectorStore(index_path).all_chunks())


def test_empty_stores_read_as_empty(tmp_path):
    storage = tmp_path / "s"
    storage.mkdir()
    acc = DocumentStoreAccessor(storage, index_path=tmp_path / "i.json", registry_path=tmp_path / "r.json")
    snap = acc.read_retrieval_snapshot()
    assert (snap.records, snap.chunks, snap.embeddings, snap.sources) == ({}, [], {}, {})
    assert not (tmp_path / "i.json").exists() and not (tmp_path / "r.json").exists()


def test_missing_storage_root_fails_closed(tmp_path):
    acc = DocumentStoreAccessor(tmp_path / "absent", index_path=tmp_path / "i.json", registry_path=tmp_path / "r.json")
    with pytest.raises(LockAcquisitionError):
        acc.read_index_chunks()


def test_accessor_never_runs_recovery_or_mutates(populated):
    acc, svc, _a, _b, index_path, registry_path = populated
    before = (Path(index_path).read_bytes(), Path(registry_path).read_bytes(), svc.journal.path.read_bytes())
    for method, args in PUBLIC_READS:
        getattr(acc, method)(*("x" for _ in args))
    after = (Path(index_path).read_bytes(), Path(registry_path).read_bytes(), svc.journal.path.read_bytes())
    assert before == after


def test_accessor_requires_explicit_paths(tmp_path):
    with pytest.raises(TypeError):
        DocumentStoreAccessor(tmp_path)  # type: ignore[call-arg]
