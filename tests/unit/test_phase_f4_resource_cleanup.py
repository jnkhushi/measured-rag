from unittest.mock import MagicMock

import pytest

from measured_rag.pipeline.local import run_local_query


def _patch_common(monkeypatch, store, retriever):
    monkeypatch.setattr("measured_rag.pipeline.local.load_local_store", lambda path: store)
    monkeypatch.setattr("measured_rag.pipeline.local.resolve_query_embedder", lambda store, embedder: None)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)


def test_owned_store_closed_after_success(monkeypatch):
    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    _patch_common(monkeypatch, store, retriever)
    run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    store.close.assert_called_once()


def test_owned_store_closed_after_retrieval_failure(monkeypatch):
    store = MagicMock()

    class FailingRetriever:
        def retrieve(self, *a, **k):
            raise RuntimeError("retrieval boom")

    _patch_common(monkeypatch, store, FailingRetriever())
    with pytest.raises(RuntimeError, match="retrieval boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    store.close.assert_called_once()


def test_owned_store_closed_after_generation_failure(monkeypatch):
    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    generator = MagicMock()
    generator.generate.side_effect = RuntimeError("generation boom")
    _patch_common(monkeypatch, store, retriever)
    with pytest.raises(RuntimeError, match="generation boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1, generator=generator)
    store.close.assert_called_once()


def test_owned_store_closed_after_unexpected_exception(monkeypatch):
    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    _patch_common(monkeypatch, store, retriever)
    monkeypatch.setattr("measured_rag.pipeline.local.apply_reliability_policy", lambda **k: (_ for _ in ()).throw(RuntimeError("unexpected boom")))
    with pytest.raises(RuntimeError, match="unexpected boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    store.close.assert_called_once()


def test_store_loading_failure_does_not_close_missing_store(monkeypatch):
    def fail_load(path):
        raise RuntimeError("load boom")

    monkeypatch.setattr("measured_rag.pipeline.local.load_local_store", fail_load)
    with pytest.raises(RuntimeError, match="load boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)


def test_store_created_then_build_failure_closes_store(monkeypatch):
    store = MagicMock()

    def fail_build(*a, **k):
        raise RuntimeError("build boom")

    monkeypatch.setattr("measured_rag.pipeline.local.load_local_store", lambda path: store)
    monkeypatch.setattr("measured_rag.pipeline.local.resolve_query_embedder", lambda store, embedder: None)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", fail_build)
    with pytest.raises(RuntimeError, match="build boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    store.close.assert_called_once()


def test_cleanup_failure_preserves_original_exception(monkeypatch):
    store = MagicMock()
    store.close.side_effect = RuntimeError("cleanup boom")

    class FailingRetriever:
        def retrieve(self, *a, **k):
            raise RuntimeError("original boom")

    _patch_common(monkeypatch, store, FailingRetriever())
    with pytest.raises(RuntimeError, match="original boom"):
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)


def test_borrowed_store_is_not_closed(monkeypatch):
    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    monkeypatch.setattr("measured_rag.pipeline.local.resolve_query_embedder", lambda store, embedder: None)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    run_local_query("question", strategy="bm25", store=store, top_k=1)
    store.close.assert_not_called()


def test_idempotent_close():
    import tempfile
    from pathlib import Path

    from measured_rag.indexing.local_store import LocalVectorStore

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.json"
        path.write_text("{}", encoding="utf-8")
        store = LocalVectorStore(path)
        store.close()
        store.close()
        assert getattr(store, "_closed", False) is True


def test_context_reset_occurs_exactly_once(monkeypatch):
    resets = []
    monkeypatch.setattr("measured_rag.pipeline.local.reset_request_context", lambda token: resets.append(token))

    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    _patch_common(monkeypatch, store, retriever)
    run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    assert len(resets) == 1

    resets.clear()
    store = MagicMock()

    class FailingRetriever:
        def retrieve(self, *a, **k):
            raise RuntimeError("boom")

    _patch_common(monkeypatch, store, FailingRetriever())
    try:
        run_local_query("question", strategy="bm25", index_path="x", top_k=1)
    except RuntimeError:
        pass
    assert len(resets) == 1