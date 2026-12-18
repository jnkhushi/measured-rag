"""Public read-only demo mode (MEASURED_RAG_MODE=public_demo).

Checks that the demo serves only the pinned NIST-only snapshot, that every
persistent write is refused server-side (not just hidden in the UI), that
startup does not import torch / sentence-transformers, that no CISA content or
server path is shown, and that local mode is unchanged. All writes target
pytest temp folders; protected data is only read.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from measured_rag import deployment
from measured_rag.config.settings import get_settings
from measured_rag.deployment import (
    DeploymentConfigError,
    DeploymentModeError,
    ReadOnlyModeError,
    load_public_demo_config,
)

REPO = Path(__file__).resolve().parents[2]
NIST_INDEX = REPO / "data/index/snapshots/nist-only-reliability-v1/nist-only-index.json"
NIST_MANIFEST = REPO / "data/raw/nist_only_source_manifest.yaml"
DEPLOY_CONFIG = REPO / "configs/deploy/public_demo.yaml"
PUBLIC_ENTRY = REPO / "app/streamlit_public.py"


@pytest.fixture
def public(monkeypatch, tmp_path):
    monkeypatch.setenv("MEASURED_RAG_MODE", "public_demo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_dir"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


@pytest.fixture
def local(monkeypatch):
    monkeypatch.delenv("MEASURED_RAG_MODE", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _tree(p: Path) -> list[str]:
    return sorted(str(x.relative_to(p)) for x in p.rglob("*")) if p.exists() else []


# ------------------------------------------------------------------ mode


@pytest.mark.parametrize("value,mode", [(None, "local"), ("", "local"), ("local", "local"),
                                        ("public_demo", "public_demo"), (" PUBLIC_DEMO ", "public_demo")])
def test_mode_selection(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv("MEASURED_RAG_MODE", raising=False)
    else:
        monkeypatch.setenv("MEASURED_RAG_MODE", value)
    assert deployment.current_mode() == mode
    assert deployment.writes_blocked() is (mode == "public_demo")


def test_invalid_mode_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("MEASURED_RAG_MODE", "publicdemo")
    with pytest.raises(DeploymentModeError):
        deployment.current_mode()
    assert deployment.writes_blocked() is True
    with pytest.raises(ReadOnlyModeError):
        deployment.ensure_writable("anything")
    from measured_rag.startup import run_startup_checks

    checks = run_startup_checks()
    assert [c.name for c in checks if c.status == "FAIL"] == ["deployment_mode"]


# ------------------------------------------------------------------ config


def test_public_config_points_to_pinned_nist_snapshot():
    cfg = load_public_demo_config()
    assert cfg.index_path.resolve() == NIST_INDEX.resolve()
    assert cfg.manifest_path.resolve() == NIST_MANIFEST.resolve()
    assert cfg.approved_source_ids == ("nist-csf-2.0-overview",)


def _fake_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel in (DEPLOY_CONFIG, NIST_INDEX, NIST_MANIFEST):
        dst = root / rel.relative_to(REPO)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, dst)
    return root


@pytest.mark.parametrize("damage", ["missing_index", "missing_manifest", "missing_config",
                                    "tampered_index", "extra_manifest_source"])
def test_public_config_fails_safely(tmp_path, damage):
    root = _fake_repo(tmp_path)
    index = root / NIST_INDEX.relative_to(REPO)
    manifest = root / NIST_MANIFEST.relative_to(REPO)
    if damage == "missing_index":
        index.unlink()
    elif damage == "missing_manifest":
        manifest.unlink()
    elif damage == "missing_config":
        (root / DEPLOY_CONFIG.relative_to(REPO)).unlink()
    elif damage == "tampered_index":
        index.write_bytes(index.read_bytes() + b"\n")
    else:
        manifest.write_text(manifest.read_text(encoding="utf-8") + "- id: other-source\n", encoding="utf-8")
    with pytest.raises(DeploymentConfigError) as exc:
        load_public_demo_config(repo_root=root)
    # Messages name repository-relative files only, never server paths.
    assert str(tmp_path) not in str(exc.value) and str(REPO) not in str(exc.value)


def test_public_app_paths_fail_safely_without_fallback(public, monkeypatch):
    from app.ui import data as ui_data

    real = deployment.load_public_demo_config
    monkeypatch.setattr(deployment, "load_public_demo_config",
                        lambda *a, **k: real(repo_root=public / "empty"))
    with pytest.raises(DeploymentConfigError):
        ui_data.load_app_paths()


# ------------------------------------------------------------------ server-side write refusal


def test_every_write_path_is_refused_in_public_mode(public):
    from app.ui import data as ui_data
    from measured_rag.document_registry import DocumentRegistry
    from measured_rag.document_upload import DocumentUploadService
    from measured_rag.evaluation import benchmark, reliability_report
    from measured_rag.file_lock import LockManager
    from measured_rag.indexing.local_store import LocalVectorStore
    from measured_rag.journal import _atomic_json_write
    from measured_rag.pipeline.query import persist_run_artifact

    target = public / "writes"
    target.mkdir()
    store = LocalVectorStore(path=target / "index.json")
    attempts = {
        "index save": lambda: store.save(),
        "registry save": lambda: DocumentRegistry(target / "registry.json").save({}),
        "journal write": lambda: _atomic_json_write(target / "journal.json", {}),
        "lock file": lambda: LockManager().transaction(target, timeout=1).__enter__(),
        "upload service": lambda: DocumentUploadService(storage_root=target, index=store,
                                                        registry=DocumentRegistry(target / "r.json")),
        "app storage": lambda: ui_data.prepare_app_storage(ui_data.app_document_paths(), None),
        "benchmark run": lambda: benchmark.run_benchmark(dataset=None, store=store, strategies=[],
                                                         k_values=[1], output_dir=target / "runs"),
        "benchmark report": lambda: benchmark.write_json_report({}, target / "runs" / "r.json"),
        "reliability report": lambda: reliability_report._ensure_dir(target / "rel"),
        "run artifact": lambda: persist_run_artifact(None, target / "artifacts"),
    }
    from measured_rag.file_lock import LockAcquisitionError

    for name, attempt in attempts.items():
        with pytest.raises((ReadOnlyModeError, LockAcquisitionError)) as exc:
            attempt()
        # The lock manager wraps OS-level open failures; the cause is the read-only refusal.
        err = exc.value
        assert isinstance(err, ReadOnlyModeError) or isinstance(err.__cause__, ReadOnlyModeError), name
        assert _tree(target) == [], f"{name} wrote to disk"
    assert not (public / "data_dir").exists()


def test_index_build_and_performance_writes_refused(public):
    from measured_rag import performance
    from measured_rag.pipeline.indexing import build_local_index

    with pytest.raises(ReadOnlyModeError):
        build_local_index(manifest_path=NIST_MANIFEST, index_path=public / "idx" / "i.json")
    with pytest.raises(ReadOnlyModeError):
        performance.run_performance_measurement(NIST_INDEX, ["q"], ["bm25"], output_dir=public / "perf")
    assert _tree(public) == []


def test_benchmark_page_helper_refuses(public):
    from app.ui import data as ui_data
    from app.ui.pages import benchmark_lab

    report, err = benchmark_lab._run_benchmark(ui_data.load_app_paths())
    assert report is None and "read-only" in err


def test_no_uploaded_documents_are_read_or_shared(public):
    from app.ui import data as ui_data
    from app.ui.pages import ask_documents

    paths = ui_data.load_app_paths()
    assert paths.read_only
    store, err = ui_data.load_app_document_store(ui_data.app_document_paths())
    assert store is None and "disabled" in err
    # Asking for the uploads corpus still resolves to the NIST snapshot only.
    index_path, _, _ = ask_documents.resolve_query_source(ask_documents.SOURCE_UPLOADS, paths)
    assert index_path == paths.index_path == load_public_demo_config().index_path
    assert ui_data.list_benchmark_reports(ui_data.DEFAULT_REPORT_DIR) == []
    assert not (public / "data_dir").exists()


# ------------------------------------------------------------------ startup without torch


def test_public_startup_does_not_import_local_model_stack():
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"  # any import attempt raises ImportError
        "sys.modules['sentence_transformers'] = None\n"
        "from measured_rag.startup import run_startup_checks\n"
        "import app.ui.pages.ask_documents, app.ui.pages.benchmark_lab, app.ui.pages.dashboard\n"
        "import app.ui.pages.document_management, app.ui.pages.knowledge_base\n"
        "from measured_rag.pipeline.local import run_local_query\n"
        "from app.ui.data import load_store, load_app_paths\n"
        "checks = run_startup_checks()\n"
        "fails = [(c.name, c.message) for c in checks if c.status == 'FAIL']\n"
        "na = sorted(c.name for c in checks if c.status == 'NOT APPLICABLE')\n"
        "store, err = load_store(load_app_paths().index_path)\n"
        "r = run_local_query('What are the CSF 2.0 Functions?', strategy='hybrid_rrf', store=store, top_k=5)\n"
        "print(fails, na, bool(r.get('answer')))\n"
    )
    env = {**os.environ, "MEASURED_RAG_MODE": "public_demo", "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == (
        "[] ['dependency:sentence-transformers', 'dependency:torch', 'provider_credentials'] True"
    )


def test_local_startup_still_checks_local_model_stack(local):
    from measured_rag import startup

    assert ("torch", "torch") in startup._REQUIRED_DEPENDENCIES
    names = {c.name: c.status for c in startup._check_dependencies()}
    assert names["dependency:torch"] in {"PASS", "FAIL"}  # checked, not skipped


# ------------------------------------------------------------------ local mode unchanged


def test_local_mode_defaults_unchanged(local):
    from app.ui import data as ui_data

    paths = ui_data.load_app_paths()
    assert paths.read_only is False
    assert paths.eval_config_path == ui_data.DEFAULT_EVAL_CONFIG
    assert paths.manifest_path == ui_data.DEFAULT_MANIFEST
    assert paths.index_path == REPO / "data/index/measured-rag-index.json"
    assert ui_data.display_path(paths.index_path) == str(paths.index_path)
    assert deployment.writes_blocked() is False


# ------------------------------------------------------------------ content: NIST only, no CISA


def test_public_corpus_has_no_cisa_content_or_metadata():
    cfg = load_public_demo_config()
    for path in (DEPLOY_CONFIG, cfg.index_path, cfg.manifest_path):
        assert "cisa" not in path.read_text(encoding="utf-8").lower(), path.name
    index = json.loads(cfg.index_path.read_text(encoding="utf-8"))
    assert set(index["sources"]) == {"nist-csf-2.0-overview"}
    assert {c["document_id"] for c in index["chunks"].values()} == {"nist-csf-2.0-overview"}


# ------------------------------------------------------------------ end to end (Streamlit AppTest)


def _all_text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "error", "warning", "success", "code", "json", "text", "metric"):
        for el in getattr(at, kind, []):
            parts.append(str(getattr(el, "value", "")))
            parts.append(str(getattr(el, "label", "")))
    for el in at.expander:
        parts.append(str(el.label))
    return "\n".join(parts)


def test_public_app_end_to_end(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(PUBLIC_ENTRY), default_timeout=120)
    at.run()
    assert not at.exception and not at.error
    nav = at.radio(key="mr_nav")
    pages = ("Home", "AI Workspace", "Explore Reliability", "NIST corpus")
    assert list(nav.options) == list(pages)
    assert not at.sidebar.radio  # the public demo uses a top navigation bar
    # The local-only write tools are not offered in the public demo.
    assert not any("Document Management" in o or "Benchmark Lab" in o for o in nav.options)
    seen = {}
    for label in nav.options:
        at.radio(key="mr_nav").set_value(label).run()  # a fresh handle: elements are rebuilt per run
        assert not at.exception, label
        assert not at.error, (label, [e.value for e in at.error])
        text = _all_text(at)
        seen[next(p for p in pages if p in label)] = text
        low = text.lower()
        assert "cisa" not in low, label
        assert "local_path" not in low and "local path" not in low, label
        for root in {str(REPO), REPO.as_posix(), str(Path.home())}:
            assert root.lower() not in low, (label, root)
        if "AI Workspace" in label:
            # The only uploader: the visitor-isolated temporary workspace.
            assert len(at.get("file_uploader")) == 1, label
        else:
            assert not at.get("file_uploader"), label
        assert not [b for b in at.button if b.label == "Run Benchmark"], label

    assert len(seen) == 4
    assert "Measure the evidence behind them" in seen["Home"]
    # Published, hash-verified NIST-only reports; never the historical mixed-corpus report.
    assert "nist-only-snapshot-v1" in seen["Explore Reliability"]
    assert "starter_nist" not in seen["Explore Reliability"]
    assert "temporary" in seen["AI Workspace"] and "confidential" in seen["AI Workspace"]
    assert "historical" in seen["NIST corpus"].lower()  # index-health tab
    assert "Local path" not in seen["NIST corpus"]  # documents tab

    # The home page's entry buttons navigate to the two journeys.
    at.radio(key="mr_nav").set_value(nav.options[0]).run()
    next(b for b in at.button if b.label == "Explore Reliability").click().run()
    assert "Explore Reliability" in at.radio(key="mr_nav").value and at.radio(key="er_section")
    at.radio(key="mr_nav").set_value(nav.options[0]).run()
    next(b for b in at.button if b.label == "Try the AI Workspace").click().run()
    assert "AI Workspace" in at.radio(key="mr_nav").value and len(at.get("file_uploader")) == 1

    at.radio(key="mr_nav").set_value("NIST corpus").run()
    assert not any(getattr(r, "key", None) == "ask_source" for r in at.radio)
    at.text_area[0].input("What are the core functions of the NIST Cybersecurity Framework?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception and not at.error
    text = _all_text(at)
    assert "Grounded answer" in text and "nist-csf-2.0-overview::chunk-" in text
    assert "local_path" not in text and "cisa" not in text.lower()
    assert not (public / "data_dir").exists()
