"""P3.1 persistence reliability & recovery tests.

Exercises the write-ahead journal, before-state snapshots, recovery, and
rollback-to-previous-committed-state behavior using isolated temporary
storage and fresh service/store/registry objects (simulating restart).
No external providers or protected data are used.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError
from measured_rag.journal import JournalEntry, JournalError, JournalStore


def _make_services(tmp: Path):
    storage = tmp / "storage"
    storage.mkdir()
    index_path = tmp / "index.json"
    registry_path = tmp / "registry.json"
    index = LocalVectorStore(path=index_path)
    registry = DocumentRegistry(registry_path)
    service = DocumentUploadService(storage_root=storage, index=index, registry=registry)
    return service, index, registry, storage


def _put(service, storage, name, text):
    (storage / name).write_text(text, encoding="utf-8")
    return service.upload(name)


def test_journal_schema_validation():
    with TemporaryDirectory() as td:
        path = Path(td) / "journal.json"
        store = JournalStore(path)
        entry = JournalEntry(
            op_id="op-1",
            op_type="upload",
            document_id="doc-1",
            state="prepared",
            timestamp="2026-01-01T00:00:00+00:00",
            previous={},
        )
        store.append(entry)
        loaded = store.load()
        assert len(loaded.entries) == 1
        assert loaded.entries[0].state == "prepared"

        # unsupported schema version rejected
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"schema_version": 99, "entries": []}', encoding="utf-8")
        with pytest.raises(JournalError):
            store.load()

        # malformed JSON rejected
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(JournalError):
            store.load()


def test_journal_append_replace_entries():
    with TemporaryDirectory() as td:
        path = Path(td) / "journal.json"
        store = JournalStore(path)
        e1 = JournalEntry(
            op_id="op-1", op_type="upload", document_id="d1",
            state="prepared", timestamp="2026-01-01T00:00:00+00:00", previous={},
        )
        store.append(e1)
        assert len(store.load().entries) == 1

        e2 = JournalEntry(
            op_id="op-1", op_type="upload", document_id="d1",
            state="committed", timestamp="2026-01-01T00:01:00+00:00", previous={},
        )
        store.append(e2)
        loaded = store.load()
        assert len(loaded.entries) == 2


def test_upload_initial_records_state():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        result = _put(service, storage, "doc_a.txt", "alpha content here")

        assert result.valid is True
        assert result.action == "new"
        assert result.document_id
        assert result.version == 1
        assert result.content_hash
        assert result.chunk_count >= 1

        rec = registry.get(result.document_id)
        assert rec is not None
        assert rec.filename == "doc_a.txt"
        assert rec.version == 1
        assert rec.content_hash == result.content_hash

        chunks = [c for c in index.all_chunks() if c.get("document_id") == result.document_id]
        assert len(chunks) == result.chunk_count
        for c in chunks:
            assert c["metadata"]["document_id"] == result.document_id
            assert c["metadata"]["document_version"] == "1"
            assert c["metadata"]["content_hash"] == result.content_hash

        source = index.get_source(result.document_id)
        assert source is not None
        assert source["content"] == "alpha content here"


def test_retrieval_provenance():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        result = _put(service, storage, "doc_b.txt", "retrievable beta content")

        docs = [c for c in index.all_chunks() if c.get("document_id") == result.document_id]
        assert docs
        retrieved_texts = [c.get("text") for c in docs]
        assert any("retrievable beta content" in t for t in retrieved_texts)

        for c in docs:
            assert c["metadata"]["document_id"] == result.document_id
            assert c["metadata"]["content_hash"] == result.content_hash
            assert c["metadata"]["document_version"] == "1"


def test_duplicate_upload_no_change():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        (storage / "dup.txt").write_text("unique duplicate content")

        r1 = service.upload("dup.txt")
        chunks_before = len(index.all_chunks())

        (storage / "dup2.txt").write_text("unique duplicate content")
        r2 = service.upload("dup2.txt")

        assert r2.valid is True
        assert r2.action == "unchanged"
        assert r2.document_id == r1.document_id
        assert r2.version == r1.version
        assert len(index.all_chunks()) == chunks_before


def test_document_update_version_and_provenance():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        r1 = _put(service, storage, "upd.txt", "version one content")
        assert r1.action == "new"
        assert r1.version == 1

        old_chunks = [c for c in index.all_chunks() if c.get("document_id") == r1.document_id]
        old_texts = {c.get("text") for c in old_chunks}
        assert old_texts

        r2 = _put(service, storage, "upd.txt", "version two changed content")
        assert r2.action == "updated"
        assert r2.document_id == r1.document_id
        assert r2.version == 2

        current_chunks = [c for c in index.all_chunks() if c.get("document_id") == r1.document_id]
        current_texts = {c.get("text") for c in current_chunks}
        assert old_texts.isdisjoint(current_texts)
        assert any("version two changed content" in t for t in current_texts)

        for c in current_chunks:
            assert c["metadata"]["document_version"] == "2"
            assert c["metadata"]["content_hash"] == r2.content_hash

        source = index.get_source(r1.document_id)
        assert source["content"] == "version two changed content"


def test_persistence_and_reload():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index_path = tmp / "index.json"
        registry_path = tmp / "registry.json"

        index = LocalVectorStore(path=index_path)
        registry = DocumentRegistry(registry_path)
        service = DocumentUploadService(storage_root=storage, index=index, registry=registry)
        r = _put(service, storage, "persist.txt", "persist me please")

        # Reload from disk with fresh objects.
        index2 = LocalVectorStore(path=index_path)
        registry2 = DocumentRegistry(registry_path)

        rec = registry2.get(r.document_id)
        assert rec is not None
        assert rec.filename == "persist.txt"
        assert rec.version == 1
        assert rec.content_hash == r.content_hash

        chunks = [c for c in index2.all_chunks() if c.get("document_id") == r.document_id]
        assert len(chunks) == r.chunk_count
        assert any("persist me please" in c.get("text") for c in chunks)
        assert index2.get_source(r.document_id) is not None


def test_deletion():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        ra = _put(service, storage, "x.txt", "x content")
        rb = _put(service, storage, "y.txt", "y content")

        result = service.delete_document(ra.document_id)
        assert result.valid is True
        assert result.action == "deleted"

        assert registry.get(ra.document_id) is None
        assert any(c.get("document_id") == ra.document_id for c in index.all_chunks()) is False
        assert index.get_source(ra.document_id) is None

        assert registry.get(rb.document_id) is not None
        assert any(c.get("document_id") == rb.document_id for c in index.all_chunks())

        index2 = LocalVectorStore(path=tmp / "index.json")
        registry2 = DocumentRegistry(path=tmp / "registry.json")
        assert registry2.get(ra.document_id) is None
        assert any(c.get("document_id") == ra.document_id for c in index2.all_chunks()) is False


def test_repeated_and_missing_deletion():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        r = _put(service, storage, "g.txt", "gone")

        d1 = service.delete_document(r.document_id)
        assert d1.valid is True

        d2 = service.delete_document(r.document_id)
        assert d2.valid is False
        assert "not found" in d2.reason

        d3 = service.delete_document("does-not-exist")
        assert d3.valid is False


def test_multi_document_isolation():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        ra = _put(service, storage, "m1.txt", "first document content")
        rb = _put(service, storage, "m2.txt", "second document content")

        assert ra.document_id != rb.document_id

        (storage / "shared.txt").write_text("shared first")
        r_shared1 = service.upload("shared.txt")
        (storage / "shared.txt").write_text("shared second")
        r_shared2 = service.upload("shared.txt")
        assert r_shared2.action == "updated"
        assert r_shared2.document_id == r_shared1.document_id
        assert r_shared2.version == 2

        r1_upd = _put(service, storage, "m1.txt", "first document updated")
        assert r1_upd.document_id == ra.document_id
        assert r1_upd.version == 2

        rb_chunks = [c for c in index.all_chunks() if c.get("document_id") == rb.document_id]
        assert rb_chunks

        service.delete_document(ra.document_id)
        assert registry.get(rb.document_id) is not None
        assert any(c.get("document_id") == rb.document_id for c in index.all_chunks())
        assert any(c.get("document_id") == ra.document_id for c in index.all_chunks()) is False


def test_validation_failures_leave_registry_empty():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_services(tmp)
        (storage / "bad.pdf").write_text("not supported")
        result = service.upload("bad.pdf")
        assert result.valid is False
        assert registry.all_records() == []

        (storage / "empty.txt").write_text("")
        result = service.upload("empty.txt")
        assert result.valid is False
        assert registry.all_records() == []


def test_journal_prepared_entry_triggers_recovery():
    """A PREPARED entry with no COMMITTED marker is rolled back on recovery."""
    with TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index_path = tmp / "index.json"
        registry_path = tmp / "registry.json"

        index = LocalVectorStore(path=index_path)
        registry = DocumentRegistry(registry_path)
        service = DocumentUploadService(storage_root=storage, index=index, registry=registry)

        # Plant a document and capture its previous state.
        ra = _put(service, storage, "journal.txt", "journal content")
        doc_id = ra.document_id
        prev = service._snapshot_document(doc_id)

        # Simulate an interrupted update: mutate the index and registry directly
        # so they no longer match the snapshot, then plant a PREPARED entry.
        (storage / "journal.txt").write_text("mutated content")
        service.upload("journal.txt")

        # Fresh service to simulate restart; recovery rolls back the PREPARED
        # entry planted against the original snapshot.
        journal = JournalStore(service.journal.path)
        entry = JournalEntry(
            op_id="op-crash",
            op_type="update",
            document_id=doc_id,
            state="prepared",
            timestamp="2026-01-01T00:00:00+00:00",
            previous=prev,
        )
        journal.append(entry)

        index2 = LocalVectorStore(path=index_path)
        registry2 = DocumentRegistry(registry_path)
        DocumentUploadService(storage_root=storage, index=index2, registry=registry2)

        rec = registry2.get(doc_id)
        assert rec is not None
        assert rec.filename == "journal.txt"
        assert rec.content_hash == prev["registry"]["content_hash"]


def test_embedding_validation_rejects_extra_embedding():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index_path = tmp / "index.json"
        index = LocalVectorStore(path=index_path)

        from measured_rag.chunking.fixed import FixedSizeChunker
        from measured_rag.domain.entities import Document
        from measured_rag.embeddings.hashing import HashingEmbedder

        doc = Document(id="doc-x", content="hello world foo bar")
        chunks = FixedSizeChunker().chunk(doc)
        emb = HashingEmbedder()
        embs = emb.embed_texts([chunks[0].text])
        extra = {
            chunks[0].id: embs[0],
            "orphan-chunk": embs[0],
        }
        with pytest.raises(LocalVectorStoreError):
            index.replace_document_state(doc.id, None, chunks, extra)


def test_embedding_validation_rejects_nonfinite():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index_path = tmp / "index.json"
        index = LocalVectorStore(path=index_path)

        from measured_rag.chunking.fixed import FixedSizeChunker
        from measured_rag.domain.entities import Document
        from measured_rag.embeddings.hashing import HashingEmbedder

        chunker = FixedSizeChunker()
        emb = HashingEmbedder()
        doc = Document(id="doc-y", content="hello world foo bar")
        chunks = chunker.chunk(doc)
        embs = emb.embed_texts([chunks[0].text])
        bad = [float("nan")] * len(embs[0])
        extra = {chunks[0].id: bad}
        with pytest.raises(LocalVectorStoreError):
            index.replace_document_state(doc.id, None, chunks, extra)

