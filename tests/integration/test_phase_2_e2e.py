"""End-to-end integration tests for Phase 2 document management (M2.6).

Exercises the complete upload → retrieve → update → delete lifecycle using
isolated temporary registry and index storage. No protected project data and no
external providers are used.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.indexing.local_store import LocalVectorStore


def _make_fs(tmp: Path):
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


def test_a_initial_upload():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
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
            assert c["metadata"]["document_version"] == "1"
            assert c["metadata"]["content_hash"] == result.content_hash

        source = index.get_source(result.document_id)
        assert source is not None
        assert source["content"] == "alpha content here"


def test_b_retrieval():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
        result = _put(service, storage, "doc_b.txt", "retrievable beta content")

        docs = [c for c in index.all_chunks() if c.get("document_id") == result.document_id]
        assert docs
        retrieved_texts = [c.get("text") for c in docs]
        assert any("retrievable beta content" in t for t in retrieved_texts)

        for c in docs:
            assert c["metadata"]["document_id"] == result.document_id
            assert c["metadata"]["content_hash"] == result.content_hash
            assert c["metadata"]["document_version"] == "1"


def test_c_duplicate_upload():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
        (storage / "dup.txt").write_text("unique duplicate content")

        r1 = service.upload("dup.txt")
        chunks_before = len(index.all_chunks())

        # Same content, different filename -> unchanged
        (storage / "dup2.txt").write_text("unique duplicate content")
        r2 = service.upload("dup2.txt")

        assert r2.valid is True
        assert r2.action == "unchanged"
        assert r2.document_id == r1.document_id
        assert r2.version == r1.version
        assert len(index.all_chunks()) == chunks_before  # no duplicate chunks


def test_d_document_update():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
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

        # Old content gone
        current_chunks = [c for c in index.all_chunks() if c.get("document_id") == r1.document_id]
        current_texts = {c.get("text") for c in current_chunks}
        assert old_texts.isdisjoint(current_texts)
        assert any("version two changed content" in t for t in current_texts)

        # Chunk metadata carries current version/hash
        for c in current_chunks:
            assert c["metadata"]["document_version"] == "2"
            assert c["metadata"]["content_hash"] == r2.content_hash

        source = index.get_source(r1.document_id)
        assert source["content"] == "version two changed content"


def test_e_persistence_and_reload():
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

        # Reload from disk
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


def test_f_deletion():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
        ra = _put(service, storage, "x.txt", "x content")
        rb = _put(service, storage, "y.txt", "y content")

        result = service.delete_document(ra.document_id)
        assert result.valid is True
        assert result.action == "deleted"

        assert registry.get(ra.document_id) is None
        assert any(c.get("document_id") == ra.document_id for c in index.all_chunks()) is False
        assert index.get_source(ra.document_id) is None

        # y intact
        assert registry.get(rb.document_id) is not None
        assert any(c.get("document_id") == rb.document_id for c in index.all_chunks())

        # Deleted content absent after reload
        index2 = LocalVectorStore(path=tmp / "index.json")
        registry2 = DocumentRegistry(path=tmp / "registry.json")
        assert registry2.get(ra.document_id) is None
        assert any(c.get("document_id") == ra.document_id for c in index2.all_chunks()) is False


def test_g_repeated_and_missing_deletion():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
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
        service, index, registry, storage = _make_fs(tmp)
        ra = _put(service, storage, "m1.txt", "first document content")
        rb = _put(service, storage, "m2.txt", "second document content")

        assert ra.document_id != rb.document_id

        # Same filename, different content -> update (same identity)
        service.upload("shared.txt") if (storage / "shared.txt").exists() else None
        (storage / "shared.txt").write_text("shared first")
        r_shared1 = service.upload("shared.txt")
        (storage / "shared.txt").write_text("shared second")
        r_shared2 = service.upload("shared.txt")
        assert r_shared2.action == "updated"
        assert r_shared2.document_id == r_shared1.document_id
        assert r_shared2.version == 2

        # Update doc 1 only
        r1_upd = _put(service, storage, "m1.txt", "first document updated")
        assert r1_upd.document_id == ra.document_id
        assert r1_upd.version == 2

        rb_chunks = [c for c in index.all_chunks() if c.get("document_id") == rb.document_id]
        assert rb_chunks  # doc 2 untouched

        # Delete doc 1, doc 2 intact
        service.delete_document(ra.document_id)
        assert registry.get(rb.document_id) is not None
        assert any(c.get("document_id") == rb.document_id for c in index.all_chunks())
        assert any(c.get("document_id") == ra.document_id for c in index.all_chunks()) is False


def test_h_validation_failure():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
        (storage / "bad.pdf").write_text("not supported")
        result = service.upload("bad.pdf")
        assert result.valid is False
        assert registry.all_records() == []


def test_h_empty_file():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        service, index, registry, storage = _make_fs(tmp)
        (storage / "empty.txt").write_text("")
        result = service.upload("empty.txt")
        assert result.valid is False
        assert registry.all_records() == []


def test_h_oversized():
    with TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index = LocalVectorStore(path=tmp / "index.json")
        registry = DocumentRegistry(path=tmp / "registry.json")
        svc = DocumentUploadService(storage_root=storage, index=index, registry=registry, max_file_size=10)
        (storage / "big.txt").write_bytes(b"x" * 100)
        result = svc.upload("big.txt")
        assert result.valid is False
