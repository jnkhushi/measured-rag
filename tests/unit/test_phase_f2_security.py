import logging
from unittest.mock import MagicMock, patch

import pytest

from measured_rag.ingestion.loader import load_manifest_documents
from measured_rag.security import redact_sensitive_text, safe_path_within


def test_load_manifest_rejects_path_traversal(tmp_path):
    base = tmp_path
    manifest_dir = base / "data" / "raw"
    manifest_dir.mkdir(parents=True)
    manifest = manifest_dir / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - id: x\n"
        "    title: t\n"
        "    source_url: u\n"
        "    publication_date: 2024-01-01\n"
        "    license_or_terms: terms\n"
        "    local_path: ../../outside.txt\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_manifest_documents(manifest, base_dir=base)


def test_redacts_secret_values_and_markers():
    assert redact_sensitive_text("token=abc123", ("abc123",)) == "[REDACTED]"
    assert redact_sensitive_text("password hunter2") == "[REDACTED]"
    assert redact_sensitive_text("Authorization: Bearer x") == "[REDACTED]"


def test_redacts_api_key_and_token_strings():
    assert redact_sensitive_text("api_key=secret123", ("secret123",)) == "[REDACTED]"
    assert redact_sensitive_text("token: abc", ()) == "[REDACTED]"


def test_safe_path_rejects_traversal(tmp_path):
    base = tmp_path / "storage"
    base.mkdir()
    (base / "doc.txt").write_text("x", encoding="utf-8")
    assert safe_path_within(base, "doc.txt") == (base / "doc.txt").resolve()
    with pytest.raises(ValueError):
        safe_path_within(base, "../outside.txt")


def test_safe_path_rejects_absolute_escape(tmp_path):
    base = tmp_path / "storage"
    base.mkdir()
    with pytest.raises(ValueError):
        safe_path_within(base, tmp_path / "outside.txt")


def test_config_validation_does_not_leak_secret(monkeypatch):
    from measured_rag.config.settings import get_settings
    from measured_rag.config.validation import validate_app_configuration

    s = get_settings()
    monkeypatch.setattr(s, "openai_compat_api_key", "supersecret123", raising=False)
    res = validate_app_configuration(settings=s, index_path=None, strategy="hybrid_rrf", top_k=5)
    text = " ".join(res.messages) if hasattr(res, "messages") else str(res)
    assert "supersecret123" not in text


def test_run_local_query_provider_error_does_not_leak_secret(monkeypatch, caplog):
    from unittest.mock import MagicMock

    from measured_rag.pipeline.local import run_local_query

    store = MagicMock()
    retriever = MagicMock(retrieve=lambda *a, **k: [])
    generator = MagicMock()
    generator.generate.side_effect = RuntimeError("provider boom api_key=secret999")

    monkeypatch.setattr("measured_rag.pipeline.local.load_local_store", lambda path: store)
    monkeypatch.setattr("measured_rag.pipeline.local.resolve_query_embedder", lambda store, embedder: None)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)

    with caplog.at_level(logging.ERROR):
        try:
            run_local_query("q", strategy="bm25", index_path="x", top_k=1, generator=generator)
        except RuntimeError:
            pass
    assert "secret999" not in caplog.text


def test_logging_boundary_redacts_secret(caplog):
    from measured_rag.observability import emit_event, get_logger

    logger = get_logger("test_logging_boundary")
    with caplog.at_level(logging.INFO):
        emit_event(logger, "test_event", request_id="req1", secret_value="supersecrettoken")
    assert "supersecrettoken" not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_streamlit_error_boundary_does_not_render_secret(monkeypatch):
    from pathlib import Path

    import app.streamlit_app as sa

    monkeypatch.setattr(sa, "load_app_paths", lambda: MagicMock(index_path=Path("x")))
    fail = MagicMock(status="FAIL", message="api_key=streamsecret")
    fail.name = "dep"
    monkeypatch.setattr(sa, "run_startup_checks", lambda: [fail])
    with patch("streamlit.error") as err:
        sa.main()
        for call in err.call_args_list:
            assert "streamsecret" not in str(call)
