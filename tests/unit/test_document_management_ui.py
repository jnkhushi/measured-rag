"""M2.5 Document Management UI plumbing tests.

Tests helper functions and service wiring without requiring a Streamlit
runtime, consistent with the existing UI test conventions
(tests/unit/test_ask_documents_ui.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ui.data import app_document_paths
from app.ui.pages.document_management import (
    _abbrev_id,
    _fmt_hash,
    service_for_upload,
)
from measured_rag.config.settings import get_settings
from measured_rag.document_registry import DocumentRecord, DocumentRegistry
from measured_rag.indexing.local_store import LocalVectorStore


def test_fmt_hash_abbreviates_long_hash():
    h = "a" * 64
    assert _fmt_hash(h) == "aaaaaaaaaaaa…aaaaaaaa"
    assert _fmt_hash("") == "—"
    assert _fmt_hash(None) == "—"


def test_fmt_hash_short_hash_returned_as_is():
    assert _fmt_hash("abc123") == "abc123"


def test_abbrev_id():
    assert _abbrev_id("0123456789abcdef") == "01234567…cdef"
    assert _abbrev_id("short") == "short"
    assert _abbrev_id(None) == "—"


# P3.2 storage separation: the UI writer only accepts the application-managed
# index/registry under <DATA_DIR>/app_documents/, so these tests use those paths.


@pytest.fixture(autouse=True)
def _isolated_data_dir(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "data")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _app_stores(tmp_path):
    app = app_document_paths(tmp_path)
    return DocumentRegistry(app.registry_path), LocalVectorStore(app.index_path)


def test_service_for_upload_constructs(tmp_path):
    registry, store = _app_stores(tmp_path)
    paths = SimpleNamespace(repo_root=tmp_path)
    svc = service_for_upload(registry, store, paths)
    assert svc is not None
    assert svc.registry is registry
    assert svc.index is store


def test_index_delete_document_delegates_to_service(tmp_path):
    registry, store = _app_stores(tmp_path)
    paths = SimpleNamespace(repo_root=tmp_path)
    svc = service_for_upload(registry, store, paths)

    # Verify delete_document exists and is callable through the service path.
    assert hasattr(svc, "delete_document")


def test_index_delete_document_returns_upload_result(tmp_path):
    registry, store = _app_stores(tmp_path)
    paths = SimpleNamespace(repo_root=tmp_path)
    svc = service_for_upload(registry, store, paths)
    result = svc.delete_document("nonexistent")
    assert result.valid is False
    assert result.action == "error"
    assert "not found" in result.reason


def test_record_rendering_helpers():
    # A document record has the fields used by the listing UI.
    rec = DocumentRecord(
        document_id="doc-1",
        content_hash="a" * 64,
        filename="report.txt",
        file_type=".txt",
        file_size=123,
        version=2,
        status="indexed",
        chunk_ids=["c1", "c2"],
    )
    assert rec.filename == "report.txt"
    assert rec.version == 2
    assert rec.status == "indexed"
    assert len(rec.chunk_ids) == 2
    assert _abbrev_id(rec.document_id) == "doc-1"
