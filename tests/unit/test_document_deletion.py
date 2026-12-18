"""Tests for document deletion service (M2.4)."""

import tempfile
from pathlib import Path

from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.indexing.local_store import LocalVectorStore


def _make_services(tmp: Path):
    storage = tmp / "storage"
    storage.mkdir()
    index_path = tmp / "index.json"
    registry_path = tmp / "registry.json"
    index = LocalVectorStore(path=index_path)
    registry = DocumentRegistry(registry_path)
    service = DocumentUploadService(storage, index, registry)
    return service, storage


def _put_docs(service, storage):
    (storage / "a.txt").write_text("alpha content for document a")
    (storage / "b.txt").write_text("beta content for document b")
    ra = service.upload("a.txt")
    rb = service.upload("b.txt")
    return ra, rb


def test_delete_existing_document():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, rb = _put_docs(service, storage)
        result = service.delete_document(ra.document_id)
        assert result.valid is True
        assert result.action == "deleted"
        assert result.document_id == ra.document_id


def test_delete_removes_chunks():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, _ = _put_docs(service, storage)
        chunk_ids_before = set(service.index._chunks.keys())
        assert any(cid.startswith(ra.document_id) for cid in chunk_ids_before)
        service.delete_document(ra.document_id)
        remaining = [cid for cid in service.index._chunks if cid.startswith(ra.document_id)]
        assert remaining == []


def test_delete_content_not_retrievable():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, _ = _put_docs(service, storage)
        texts_before = [
            rec.get("text")
            for rec in service.index._chunks.values()
            if rec.get("document_id") == ra.document_id
        ]
        assert texts_before
        service.delete_document(ra.document_id)
        remaining_texts = [
            rec.get("text")
            for rec in service.index._chunks.values()
            if rec.get("document_id") == ra.document_id
        ]
        assert remaining_texts == []


def test_delete_isolates_other_documents():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, rb = _put_docs(service, storage)
        service.delete_document(ra.document_id)
        # Document b remains
        assert service.registry.get(rb.document_id) is not None
        b_chunks = [rec for rec in service.index._chunks.values() if rec.get("document_id") == rb.document_id]
        assert len(b_chunks) >= 1


def test_delete_by_id_not_filename():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        (storage / "same.txt").write_text("content one")
        ra = service.upload("same.txt")
        # upload same filename again with different content -> update, same id
        (storage / "same.txt").write_text("content two")
        service.upload("same.txt")
        assert service.registry.get(ra.document_id) is not None
        service.delete_document(ra.document_id)
        assert service.registry.get(ra.document_id) is None


def test_delete_missing_document():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, _ = _make_services(tmp)
        result = service.delete_document("nonexistent-id")
        assert result.valid is False
        assert result.action == "error"
        assert "not found" in result.reason


def test_delete_repeated_idempotent_failure_reporting():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, _ = _put_docs(service, storage)
        r1 = service.delete_document(ra.document_id)
        assert r1.valid is True
        r2 = service.delete_document(ra.document_id)
        assert r2.valid is False
        assert "not found" in r2.reason


def test_delete_registry_state():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, rb = _put_docs(service, storage)
        assert service.registry.get(ra.document_id) is not None
        service.delete_document(ra.document_id)
        assert service.registry.get(ra.document_id) is None
        assert service.registry.get(rb.document_id) is not None


def test_delete_document_metadata_cleanup():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, _ = _put_docs(service, storage)
        assert service.index.get_source(ra.document_id) is not None
        service.delete_document(ra.document_id)
        assert service.index.get_source(ra.document_id) is None


def test_delete_persistence_after_reload():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        storage = tmp / "storage"
        storage.mkdir()
        index_path = tmp / "index.json"
        registry_path = tmp / "registry.json"
        index = LocalVectorStore(path=index_path)
        registry = DocumentRegistry(registry_path)
        service = DocumentUploadService(storage, index, registry)
        ra, _ = _put_docs(service, storage)
        service.delete_document(ra.document_id)
        # Reload from disk
        index2 = LocalVectorStore(path=index_path)
        registry2 = DocumentRegistry(registry_path)
        assert registry2.get(ra.document_id) is None
        assert any(rec.get("document_id") == ra.document_id for rec in index2._chunks.values()) is False


def test_delete_registry_record_returned():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        service, storage = _make_services(tmp)
        ra, _ = _put_docs(service, storage)
        removed = service.registry.remove(ra.document_id)
        assert removed.document_id == ra.document_id
        assert service.registry.get(ra.document_id) is None
