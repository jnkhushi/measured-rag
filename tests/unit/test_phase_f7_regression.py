import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from measured_rag.startup import validate_index


def test_validate_index_valid_json(tmp_path):
    import json
    p = tmp_path / "idx.json"
    data = {
        "schema_version": 1,
        "embedding_dimension": 4,
        "embedding_model_id": "hashing-4",
        "chunks": {},
        "sources": {},
    }
    p.write_text(json.dumps(data), encoding="utf-8")
    checks = validate_index(p)
    assert all(c.status in {"PASS", "WARNING"} for c in checks)


def test_startup_gate_blocks_index_status(monkeypatch):
    from pathlib import Path

    import app.streamlit_app as sa

    monkeypatch.setattr(sa, "load_app_paths", lambda: MagicMock(index_path=Path("x")))
    fail = MagicMock(status="FAIL", message="boom")
    fail.name = "dep"
    monkeypatch.setattr(sa, "run_startup_checks", lambda: [fail])
    idx_calls = {"n": 0}
    monkeypatch.setattr(sa, "index_status", lambda *a, **k: idx_calls.__setitem__("n", idx_calls["n"] + 1))
    with patch("streamlit.error"):
        sa.main()
    assert idx_calls["n"] == 0



def test_resource_cleanup_owned_store(monkeypatch):
    from unittest.mock import MagicMock

    from measured_rag.pipeline.local import run_local_query

    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    monkeypatch.setattr("measured_rag.pipeline.local.load_local_store", lambda path: store)
    monkeypatch.setattr("measured_rag.pipeline.local.resolve_query_embedder", lambda store, embedder: None)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    run_local_query("q", strategy="bm25", index_path="x", top_k=1)
    store.close.assert_called_once()


def test_validate_index_malformed_json():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        checks = validate_index(p)
        names = [c.name for c in checks]
        assert "index_json" in names
        assert any(c.status == "FAIL" for c in checks)


def test_validate_index_missing_required_fields():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "idx.json"
        p.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
        checks = validate_index(p)
        assert any(c.status == "FAIL" and "missing required fields" in c.message for c in checks)


def test_validate_index_fingerprint_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "idx.json"
        data = {
            "schema_version": 1,
            "embedding_dimension": 4,
            "embedding_model_id": "hashing-4",
            "chunks": {},
            "sources": {},
            "index_content_fingerprint": "0" * 64,
        }
        p.write_text(json.dumps(data), encoding="utf-8")
        checks = validate_index(p)
        assert any(c.name == "index_fingerprint" and c.status == "FAIL" for c in checks)


def test_validate_index_embedding_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "idx.json"
        data = {
            "schema_version": 1,
            "embedding_dimension": 4,
            "embedding_model_id": "hashing-999",
            "chunks": {},
            "sources": {},
        }
        p.write_text(json.dumps(data), encoding="utf-8")
        checks = validate_index(p)
        assert any(c.name == "embedding_compatibility" and c.status == "FAIL" for c in checks)


def test_startup_gate_blocks_on_failure(monkeypatch):
    import app.streamlit_app as sa

    monkeypatch.setattr(sa, "load_app_paths", lambda: MagicMock(index_path=Path("x")))
    fake_check = MagicMock(name="StartupCheck", status="FAIL", message="boom")
    fake_check.name = "dependency:x"
    monkeypatch.setattr(sa, "run_startup_checks", lambda: [fake_check])
    called = {"index_status": 0}
    monkeypatch.setattr(sa, "index_status", lambda *a, **k: called.__setitem__("index_status", called["index_status"] + 1))
    with patch("streamlit.error") as err:
        sa.main()
        err.assert_called()
    assert called["index_status"] == 0


def test_startup_gate_allows_success(monkeypatch):
    import app.streamlit_app as sa

    monkeypatch.setattr(sa, "load_app_paths", lambda: MagicMock(index_path=Path("x"), read_only=False))
    fake_check = MagicMock(status="PASS", message="ok")
    fake_check.name = "python_version"
    monkeypatch.setattr(sa, "run_startup_checks", lambda: [fake_check])
    monkeypatch.setattr(sa, "index_status", lambda *a, **k: {"loadable": True, "error": None})
    with patch("streamlit.set_page_config"), patch("streamlit.error") as err:
        # avoid rendering side effects
        monkeypatch.setattr(sa.st, "radio", lambda *a, **k: list(sa.PAGE_OPTIONS.keys())[0])
        monkeypatch.setattr(sa.st, "button", lambda *a, **k: False)
        monkeypatch.setattr(sa, "PAGE_RENDERERS", {k: (lambda *a, **k: None) for k in sa.PAGE_OPTIONS.values()})
        monkeypatch.setattr(sa, "st", sa.st)
        sa.main()
        err.assert_not_called()
