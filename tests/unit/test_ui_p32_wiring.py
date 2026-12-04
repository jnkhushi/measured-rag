"""P3.2 UI wiring and storage-separation tests.

Interactive document management uses only the application-managed storage
folder <DATA_DIR>/app_documents/ (its own index, journal, registry and lock).
The configured evaluation index is read-only to the UI and must never change.

Every test builds an isolated temp "repo" (DATA_DIR resolved against it) with
its own synthetic evaluation index. Real protected data is never touched.
"""

from __future__ import annotations

import ast
import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ui import data as ui_data
from app.ui.data import AppStorageError, app_document_paths
from app.ui.pages.document_management import (
    app_document_service,
    index_delete_document,
    service_for_upload,
)
from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.config.settings import get_settings
from measured_rag.document_registry import DocumentRegistry
from measured_rag.domain.entities import Document
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.file_lock import LockManager, canonical_lock_path
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError
from measured_rag.store_accessor import DetachedIndexSnapshot

APP_UI = Path(ui_data.__file__).resolve().parent
EVAL_TEXT = "evaluation corpus passage about access control policy " * 20


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """DATA_DIR is relative ('data'), so it resolves inside each temp repo."""
    monkeypatch.setenv("DATA_DIR", "data")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(path: Path) -> dict[str, str]:
    return {str(p.relative_to(path)): _sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def _build_eval_index(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document(id="eval-doc", content=EVAL_TEXT, metadata={"filename": "eval.txt"})
    chunks = FixedSizeChunker().chunk(doc)
    store = LocalVectorStore(path)
    store.upsert(chunks, HashingEmbedder().embed_texts([c.text for c in chunks]), documents=[doc])


@pytest.fixture
def repo(tmp_path: Path):
    eval_index = tmp_path / "data" / "index" / "measured-rag-index.json"
    _build_eval_index(eval_index)
    protected_dir = tmp_path / "data" / "index"
    paths = SimpleNamespace(repo_root=tmp_path, index_path=eval_index)
    app = app_document_paths(tmp_path)
    svc = app_document_service(paths)
    return SimpleNamespace(
        root=tmp_path, paths=paths, app=app, svc=svc, eval_index=eval_index,
        protected_dir=protected_dir, protected_before=_tree(protected_dir),
    )


def _upload(repo, name: str, text: str):
    (repo.app.storage_root / name).write_text(text, encoding="utf-8")
    return repo.svc.upload(name)


def _assert_eval_untouched(repo):
    assert _tree(repo.protected_dir) == repo.protected_before, "protected evaluation data changed"


def _hold_lock(storage: Path):
    entered, release = threading.Event(), threading.Event()

    def run():
        with LockManager().transaction(storage, timeout=5):
            entered.set()
            release.wait(30)

    t = threading.Thread(target=run)
    t.start()
    assert entered.wait(30)
    return t, release


# ------------------------------------------- 1-3: evaluation index never modified


def test_upload_does_not_modify_evaluation_index(repo):
    r = _upload(repo, "u.txt", "uploaded user document text " * 30)
    assert r.valid and r.action == "new"
    _assert_eval_untouched(repo)


def test_update_does_not_modify_evaluation_index(repo):
    first = _upload(repo, "u.txt", "uploaded user document text v1 " * 30)
    second = _upload(repo, "u.txt", "uploaded user document text v2 " * 30)
    assert second.action == "updated" and second.document_id == first.document_id and second.version == 2
    _assert_eval_untouched(repo)


def test_delete_does_not_modify_evaluation_index(repo):
    r = _upload(repo, "u.txt", "uploaded user document text " * 30)
    assert index_delete_document(repo.svc, r.document_id).action == "deleted"
    _assert_eval_untouched(repo)


# ------------------------------------------- 4: UI operations use the app index


def test_ui_operations_use_application_managed_index(repo):
    app = repo.app
    assert app.storage_root == repo.root / "data" / "app_documents"
    assert Path(repo.svc.index.path) == app.index_path
    assert Path(repo.svc.registry.path) == app.registry_path
    assert repo.svc.journal.path == app.index_path.parent / "index.json.journal.json"
    r = _upload(repo, "u.txt", "uploaded user document text " * 30)
    app_docs = {c["document_id"] for c in LocalVectorStore(app.index_path).all_chunks()}
    eval_docs = {c["document_id"] for c in LocalVectorStore(repo.eval_index).all_chunks()}
    assert r.document_id in app_docs and r.document_id not in eval_docs
    assert eval_docs == {"eval-doc"} and "eval-doc" not in app_docs
    assert DocumentRegistry(app.registry_path).get(r.document_id) is not None
    # Staging/temp files are created inside app storage only.
    assert not list((repo.root / "data").glob(".dm_upload_*"))


# ------------------------------------------- 5: evaluation workflows keep their index


def test_evaluation_reads_use_configured_index_read_only(repo):
    _upload(repo, "u.txt", "uploaded user document text " * 30)
    store, err = ui_data.load_store(repo.eval_index)
    assert err is None and isinstance(store, DetachedIndexSnapshot)
    assert Path(store.path) == repo.eval_index
    assert {c["document_id"] for c in store.all_chunks()} == {"eval-doc"}
    with pytest.raises(LocalVectorStoreError):
        store.save()
    assert ui_data.index_status(repo.eval_index)["chunk_count"] == len(store.all_chunks())
    _assert_eval_untouched(repo)


def test_ask_documents_sources_map_to_distinct_indexes(repo):
    from app.ui.pages import ask_documents as page

    eval_path, _, load_eval = page.resolve_query_source(page.SOURCE_EVALUATION, repo.paths)
    app_path, _, load_app = page.resolve_query_source(page.SOURCE_UPLOADS, repo.paths)
    assert eval_path == repo.eval_index and app_path == repo.app.index_path
    _upload(repo, "u.txt", "uploaded user document text " * 30)
    assert {c["document_id"] for c in load_eval()[0].all_chunks()} == {"eval-doc"}
    assert "eval-doc" not in {c["document_id"] for c in load_app()[0].all_chunks()}


def test_benchmark_lab_uses_configured_evaluation_index(repo, monkeypatch):
    import measured_rag.evaluation.benchmark as bench
    import measured_rag.evaluation.dataset as ds
    from app.ui.pages.benchmark_lab import _run_benchmark

    _upload(repo, "u.txt", "uploaded user document text " * 30)
    dataset = repo.root / "dataset.yaml"
    dataset.write_text("x: 1\n", encoding="utf-8")
    captured = {}
    monkeypatch.setattr(ds, "load_evaluation_dataset", lambda p: object())
    monkeypatch.setattr(bench, "run_benchmark", lambda **kw: captured.update(kw) or {"ok": True})
    paths = SimpleNamespace(
        repo_root=repo.root, index_path=repo.eval_index, dataset_path=dataset,
        eval_config_path=repo.root / "missing.yaml", strategies=[{"name": "bm25"}],
        k_values=[1], report_dir=repo.root / "runs", experiment_id="t",
    )
    report, err = _run_benchmark(paths)
    assert err is None and report == {"ok": True}
    assert Path(captured["store"].path) == repo.eval_index
    assert {c["document_id"] for c in captured["store"].all_chunks()} == {"eval-doc"}
    _assert_eval_untouched(repo)


# ------------------------------------------- 6: shared lock domain


def test_ui_reader_and_writer_share_app_lock_domain(repo):
    acc = ui_data.app_store_accessor(repo.app)
    lock = canonical_lock_path(repo.app.storage_root)
    assert canonical_lock_path(acc.storage_root) == lock == canonical_lock_path(repo.svc.storage_root)
    assert lock.parent == canonical_lock_path(repo.app.storage_root).parent
    assert not (repo.protected_dir / "document_management.lock").exists()


def test_held_app_lock_blocks_ui_delete_and_reads(repo, monkeypatch):
    r = _upload(repo, "u.txt", "uploaded user document text " * 30)
    real = ui_data.app_store_accessor

    def zero_timeout(app_paths):
        acc = real(app_paths)
        acc.lock_timeout = 0
        return acc

    monkeypatch.setattr(ui_data, "app_store_accessor", zero_timeout)
    t, release = _hold_lock(repo.app.storage_root)
    try:
        repo.svc.lock_timeout = 0
        assert index_delete_document(repo.svc, r.document_id).valid is False
        store, err = ui_data.load_app_document_store(repo.app)
        assert store is None and "busy" in err
        # Evaluation reads are independent of the app lock.
        assert ui_data.load_store(repo.eval_index)[0] is not None
    finally:
        release.set()
        t.join(30)
    repo.svc.lock_timeout = 5
    assert index_delete_document(repo.svc, r.document_id).action == "deleted"


# ------------------------------------------- 7: invalid configuration fails safely


def test_writer_refuses_evaluation_index_without_redirect(repo):
    reg = DocumentRegistry(repo.app.registry_path)
    with pytest.raises(AppStorageError):
        service_for_upload(reg, LocalVectorStore(repo.eval_index), repo.paths)
    with pytest.raises(AppStorageError):
        service_for_upload(reg, LocalVectorStore(repo.root / "elsewhere.json"), repo.paths)
    with pytest.raises(AppStorageError):
        service_for_upload(DocumentRegistry(repo.root / "r.json"), LocalVectorStore(repo.app.index_path), repo.paths)
    assert not Path(str(repo.eval_index) + ".journal.json").exists()
    assert not (repo.root / "elsewhere.json").exists()
    _assert_eval_untouched(repo)


def test_eval_index_configured_inside_app_storage_is_refused(tmp_path):
    app = app_document_paths(tmp_path)
    paths = SimpleNamespace(repo_root=tmp_path, index_path=app.index_path)
    with pytest.raises(AppStorageError):
        app_document_service(paths)
    assert not app.storage_root.exists()


def test_unusable_data_dir_fails_closed(tmp_path, monkeypatch):
    (tmp_path / "not_a_dir").write_text("x", encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", "not_a_dir")
    get_settings.cache_clear()
    paths = SimpleNamespace(repo_root=tmp_path, index_path=tmp_path / "eval.json")
    with pytest.raises(AppStorageError):
        app_document_service(paths)
    store, err = ui_data.load_app_document_store(app_document_paths(tmp_path))
    assert store is None and err


def test_app_storage_overlapping_protected_data_is_refused(tmp_path):
    bad = ui_data.AppDocumentPaths(
        data_dir=tmp_path / "data",
        storage_root=tmp_path / "data" / "index" / "app",
        index_path=tmp_path / "data" / "index" / "app" / "index.json",
        registry_path=tmp_path / "data" / "index" / "app" / "document_registry.json",
    )
    with pytest.raises(AppStorageError):
        ui_data.prepare_app_storage(bad, None)
    assert not bad.storage_root.exists()


def test_document_management_page_disables_writes_on_invalid_storage(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app.ui.pages.document_management as page

    (tmp_path / "not_a_dir").write_text("x", encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", "not_a_dir")
    get_settings.cache_clear()
    monkeypatch.setattr(page, "load_app_paths", lambda: SimpleNamespace(repo_root=tmp_path, index_path=None))
    at = AppTest.from_string("from app.ui.pages.document_management import render\nrender()\n", default_timeout=60)
    at.run()
    assert not at.exception
    assert any("disabled" in e.value for e in at.error)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["not_a_dir"]


# ------------------------------------------- 8: behaviour remains functional


def test_upload_update_delete_and_retrieval_on_app_index(repo):
    r1 = _upload(repo, "policy.txt", "incident response retention schedule " * 30)
    r2 = _upload(repo, "policy.txt", "incident response retention schedule updated " * 30)
    assert (r1.action, r2.action, r2.version) == ("new", "updated", 2)
    snap, err = ui_data.load_app_document_store(repo.app)
    assert err is None
    hits = snap.search(HashingEmbedder().embed_texts(["incident response retention"])[0], top_k=1)
    assert hits and hits[0].metadata.get("document_id") == r1.document_id
    assert index_delete_document(repo.svc, r1.document_id).action == "deleted"
    snap, _ = ui_data.load_app_document_store(repo.app)
    assert snap.all_chunks() == []
    _assert_eval_untouched(repo)


def test_no_uploads_yet_reads_empty_without_creating_files(tmp_path):
    app = app_document_paths(tmp_path)
    store, err = ui_data.load_app_document_store(app)
    assert store is None and "No uploaded documents" in err
    assert not app.storage_root.exists()


def test_missing_eval_index_never_creates_substitute(tmp_path):
    store, err = ui_data.load_store(tmp_path / "absent.json")
    assert store is None and "missing" in err
    assert not (tmp_path / "absent.json").exists()


# ------------------------------------------- no bypasses left (static)


def _calls(path: Path, name: str) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            called = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if called == name:
                out.append(node.lineno)
    return out


@pytest.mark.parametrize(
    "rel", ["data.py", "pages/ask_documents.py", "pages/benchmark_lab.py", "pages/knowledge_base.py", "pages/dashboard.py"]
)
def test_read_paths_do_not_construct_writable_stores(rel):
    path = APP_UI / rel
    assert _calls(path, "LocalVectorStore") == [], f"{rel} constructs a writable store"
    assert _calls(path, "DocumentRegistry") == [], f"{rel} constructs a registry"
    assert _calls(path, "DocumentUploadService") == [], f"{rel} constructs a writer"


def test_document_management_constructs_store_only_for_app_writer():
    path = APP_UI / "pages" / "document_management.py"
    src = path.read_text(encoding="utf-8")
    assert len(_calls(path, "LocalVectorStore")) == 1
    assert "LocalVectorStore(app_paths.index_path)" in src
    assert "LocalVectorStore(paths.index_path)" not in src
    assert 'storage_root=Path(".")' not in src


def test_ask_documents_queries_snapshot_not_live_index():
    path = APP_UI / "pages" / "ask_documents.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_local_query"]
    assert len(calls) == 1
    kw = {k.arg for k in calls[0].keywords}
    assert "store" in kw and "index_path" not in kw


@pytest.mark.parametrize("source", ["Evaluation corpus (read-only)", "My uploaded documents"])
def test_ask_documents_page_queries_selected_source_snapshot(repo, monkeypatch, source):
    """Drive the real page with Streamlit's AppTest; capture what retrieval receives."""
    from streamlit.testing.v1 import AppTest

    import app.ui.pages.ask_documents as page
    import measured_rag.pipeline.local as local

    _upload(repo, "u.txt", "uploaded user document text " * 30)
    captured = {}

    def fake_query(question, **kwargs):
        captured.update(kwargs)
        return {"answer": "ok", "citations": [], "evidence": [], "measurements": {}}

    monkeypatch.setattr(page, "load_app_paths", lambda: repo.paths)
    monkeypatch.setattr(page, "validate_app_configuration", lambda **k: SimpleNamespace(ok=True, issues=[], messages=[]))
    monkeypatch.setattr(local, "run_local_query", fake_query)

    at = AppTest.from_string("from app.ui.pages.ask_documents import render\nrender()\n", default_timeout=60)
    at.run()
    at.radio(key="ask_source").set_value(source).run()
    assert not at.exception
    at.text_area[0].input("What does the document say?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception, at.exception
    store = captured.get("store")
    assert isinstance(store, DetachedIndexSnapshot) and "index_path" not in captured
    expected = repo.eval_index if source.startswith("Evaluation") else repo.app.index_path
    assert Path(store.path) == expected
    _assert_eval_untouched(repo)
