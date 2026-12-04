"""Read-only data access helpers for the Streamlit UI."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_CONFIG = REPO_ROOT / "configs" / "eval" / "default_eval.yaml"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "raw" / "source_manifest.yaml"
DEFAULT_REPORT_DIR = REPO_ROOT / "data" / "eval" / "runs"

# --------------------------------------------------------------------------
# Application-managed document storage (P3.2 storage separation).
#
# Interactive uploads/updates/deletes never touch evaluation indexes. They use
# one dedicated folder, <DATA_DIR>/app_documents/, derived from the existing
# AppSettings.data_dir setting (env DATA_DIR, default ./data; a relative value
# resolves against the repository root, like configs/eval/default_eval.yaml
# paths). That folder is the single lock domain for all app-managed reads and
# writes (<root>/document_management.lock) and holds the app index, its
# journal, the document registry and temporary upload staging files.
# --------------------------------------------------------------------------
APP_DOCUMENTS_DIRNAME = "app_documents"
APP_INDEX_FILENAME = "index.json"
DOCUMENT_REGISTRY_FILENAME = "document_registry.json"
# Sub-folders of DATA_DIR holding evaluation artifacts; never app-writable.
PROTECTED_DATA_SUBDIRS = ("index", "eval", "raw", "processed", "performance")


class AppStorageError(ValueError):
    """Application document storage is missing, invalid or unsafe; writes are refused."""


@dataclass(frozen=True)
class AppDocumentPaths:
    data_dir: Path
    storage_root: Path
    index_path: Path
    registry_path: Path
    # Repository whose data/{index,eval,raw,processed,performance} folders are
    # protected regardless of DATA_DIR. None means this repository (REPO_ROOT).
    repo_root: Path | None = None


def resolve_data_dir(repo_root: Path = REPO_ROOT, data_dir: str | Path | None = None) -> Path:
    if data_dir is None:
        from measured_rag.config.settings import get_settings

        data_dir = get_settings().data_dir
    p = Path(data_dir)
    return p if p.is_absolute() else (repo_root / p)


def app_document_paths(repo_root: Path = REPO_ROOT, data_dir: str | Path | None = None) -> AppDocumentPaths:
    base = resolve_data_dir(repo_root, data_dir)
    root = base / APP_DOCUMENTS_DIRNAME
    return AppDocumentPaths(
        data_dir=base,
        storage_root=root,
        index_path=root / APP_INDEX_FILENAME,
        registry_path=root / DOCUMENT_REGISTRY_FILENAME,
        repo_root=repo_root,
    )


def _real(p: Path) -> Path:
    return Path(os.path.normcase(os.path.realpath(os.path.abspath(p))))


def _is_within(child: Path, parent: Path) -> bool:
    c, p = _real(child), _real(parent)
    return c == p or p in c.parents


# Audit R1: realpath() keeps the \\?\ prefix and does not map loopback admin
# shares (\\localhost\C$\...) back to the local drive, so string comparison
# alone let alternate spellings of a protected folder through. App storage
# must be an ordinary local-drive path; these forms are refused outright.
_NT_UNSUPPORTED_PREFIXES = ("\\\\?\\", "\\\\.\\", "\\??\\")


def _unsupported_path_form(path: Path) -> str | None:
    """Describe why *path* is not an ordinary local-drive path, or None."""
    if os.name != "nt":
        return None
    for candidate in (os.fspath(path), os.path.realpath(os.path.abspath(path))):
        s = candidate.replace("/", "\\")
        if s.startswith(_NT_UNSUPPORTED_PREFIXES):
            return "extended-length (\\\\?\\) or device (\\\\.\\) paths are not supported"
        if s.startswith("\\\\"):
            return "UNC, network-share and administrative-share paths are not supported"
    return None


def _existing_ancestors(path: Path) -> list[Path]:
    p = Path(os.path.abspath(path))
    return [q for q in (p, *p.parents) if q.exists()]


def _same_location(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError as exc:
        raise AppStorageError(
            f"cannot verify application document storage location ({type(exc).__name__})"
        ) from exc


def _identity_overlap(root: Path, protected: Path) -> bool:
    """Filesystem-identity overlap (equal, inside or containing), by file ID.

    Catches spellings that path normalisation misses (subst drives, share
    and drive spellings of one folder). Only existing folders have an
    identity; a storage root that does not exist yet cannot contain an
    existing protected folder, and its existing ancestors are compared.
    """
    if protected.exists():
        for ancestor in _existing_ancestors(root):
            if _same_location(ancestor, protected):
                return True
    if root.exists():
        for ancestor in _existing_ancestors(protected):
            if _same_location(ancestor, root):
                return True
    return False


def check_app_write_target(
    index_path: Path, app_paths: AppDocumentPaths, eval_index_path: Path | None
) -> None:
    """Fail closed unless *index_path* is the app-managed index.

    Never redirects: an unsafe target raises :class:`AppStorageError`.
    """
    if _real(index_path) != _real(app_paths.index_path):
        raise AppStorageError("document writes are only allowed to the application-managed index")
    if eval_index_path is not None and _real(index_path) == _real(eval_index_path):
        raise AppStorageError("refusing to write to the configured evaluation index")
    check_app_storage_root(app_paths, eval_index_path)


def _protected_areas(app_paths: AppDocumentPaths, eval_index_path: Path | None) -> list[tuple[str, Path]]:
    """Folders app-managed storage must never equal, enter or contain.

    The repository's own data/<sub> folders are protected whatever DATA_DIR
    says (audit M1: DATA_DIR=data/index previously put app storage inside
    data/index/). The DATA_DIR-relative folders and the folder holding the
    configured evaluation index are protected as well.
    """
    repo_root = app_paths.repo_root if app_paths.repo_root is not None else REPO_ROOT
    areas = [(f"data/{sub}", repo_root / "data" / sub) for sub in PROTECTED_DATA_SUBDIRS]
    areas += [(f"<DATA_DIR>/{sub}", app_paths.data_dir / sub) for sub in PROTECTED_DATA_SUBDIRS]
    if eval_index_path is not None:
        areas.append(("the configured evaluation index folder", Path(eval_index_path).parent))
    return areas


def check_app_storage_root(app_paths: AppDocumentPaths, eval_index_path: Path | None) -> None:
    """Fail closed unless the app storage root is a dedicated, unprotected folder.

    Containment is decided on canonical paths (absolute, symlinks and
    junctions resolved, case-normalised), compared component-wise via
    ``Path.parents``, never by string prefix. Nothing is created here.
    """
    root = app_paths.storage_root
    for candidate in (app_paths.data_dir, root):
        reason = _unsupported_path_form(candidate)
        if reason:
            raise AppStorageError(
                f"application document storage must be an ordinary local-drive path: {reason}; "
                "set DATA_DIR to a local folder such as C:\\path\\to\\folder"
            )
    if _real(root) == _real(app_paths.data_dir) or (
        root.exists() and app_paths.data_dir.exists() and _same_location(root, app_paths.data_dir)
    ):
        raise AppStorageError("application document storage must be a dedicated folder")
    for label, protected in _protected_areas(app_paths, eval_index_path):
        if _is_within(root, protected) or _is_within(protected, root) or _identity_overlap(root, protected):
            raise AppStorageError(
                f"application document storage overlaps protected evaluation data ({label}); "
                "set DATA_DIR to a folder outside data/index, data/eval, data/raw, "
                "data/processed and data/performance"
            )
    if eval_index_path is not None and _is_within(eval_index_path, root):
        raise AppStorageError("configured evaluation index lies inside application document storage")


def prepare_app_storage(app_paths: AppDocumentPaths, eval_index_path: Path | None) -> None:
    """Validate the app storage layout and create its folder. Raises AppStorageError.

    In the public read-only demo this raises ReadOnlyModeError before
    anything is created.
    """
    from measured_rag.deployment import ensure_writable

    ensure_writable("uploading, updating and deleting documents")
    check_app_write_target(app_paths.index_path, app_paths, eval_index_path)
    try:
        app_paths.storage_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AppStorageError(f"application document storage is not usable ({type(exc).__name__})") from exc
    if not app_paths.storage_root.is_dir():
        raise AppStorageError("application document storage path is not a directory")


def app_store_accessor(app_paths: AppDocumentPaths):
    """Coordinated read accessor in the app-managed lock domain.

    Validates the storage root first: taking the lock creates the lock file,
    which must never happen inside protected data. Raises AppStorageError.
    """
    from measured_rag.store_accessor import DocumentStoreAccessor

    check_app_storage_root(app_paths, None)
    return DocumentStoreAccessor(
        app_paths.storage_root,
        index_path=app_paths.index_path,
        registry_path=app_paths.registry_path,
    )

STRATEGY_LABELS = {
    "dense": "Dense",
    "dense_vector": "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid RRF",
    "hybrid_rrf": "Hybrid RRF",
}


@dataclass
class AppPaths:
    repo_root: Path
    eval_config_path: Path
    dataset_path: Path | None
    index_path: Path | None
    report_dir: Path
    manifest_path: Path
    k_values: list[int]
    strategies: list[dict[str, Any]]
    experiment_id: str | None
    # Public read-only demo (MEASURED_RAG_MODE=public_demo). Local runs: False / None.
    read_only: bool = False
    corpus_label: str | None = None
    historical_reports_note: str | None = None


def is_read_only(paths: Any) -> bool:
    """Whether *paths* describe the public read-only demo (False for any other paths object)."""
    return bool(getattr(paths, "read_only", False))


def corpus_label(paths: Any) -> str:
    return getattr(paths, "corpus_label", None) or "NIST-only corpus"


def historical_reports_note(paths: Any) -> str:
    return getattr(paths, "historical_reports_note", None) or ""


def public_demo_active() -> bool:
    """True in the public read-only demo. An invalid mode raises DeploymentModeError."""
    from measured_rag.deployment import is_public_demo

    return is_public_demo()


def display_path(path: Path | str | None) -> str:
    """Path text for the UI: unchanged locally, file name only in the public demo."""
    if path is None or str(path) == "":
        return "—"
    from measured_rag.deployment import writes_blocked

    return Path(str(path)).name if writes_blocked() else str(path)


def public_safe_text(text: str | None) -> str:
    """Remove server filesystem locations from *text* in the public demo (no-op locally)."""
    if not text:
        return ""
    from measured_rag.deployment import writes_blocked

    if not writes_blocked():
        return text
    out = text
    roots = {str(REPO_ROOT), str(REPO_ROOT.resolve()), REPO_ROOT.as_posix(), str(Path.home())}
    for root in sorted((r for r in roots if r and len(r) > 1), key=len, reverse=True):
        out = out.replace(root, "<app>")
    return out


def display_strategy(name: str | None) -> str:
    if not name:
        return "—"
    return STRATEGY_LABELS.get(str(name), str(name))


def best_strategy(rows: list[dict[str, Any]], metric: str, k: int | None = None) -> tuple[str | None, float | None]:
    """Return (strategy_name, value) with highest metric from actual report rows."""
    best_name: str | None = None
    best_val: float | None = None
    for r in rows:
        try:
            rk = int(float(r.get("k", -1)))
        except Exception:
            continue
        if k is not None and rk != k:
            continue
        raw = r.get(metric)
        if raw in (None, "", "None"):
            continue
        try:
            val = float(raw)
        except Exception:
            continue
        if best_val is None or val > best_val:
            best_val = val
            best_name = str(r.get("strategy")) if r.get("strategy") is not None else None
    return best_name, best_val


def _resolve(path_str: str | None, base: Path) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else (base / p)


def load_eval_config(config_path: Path = DEFAULT_EVAL_CONFIG) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _public_demo_app_paths() -> AppPaths:
    """AppPaths for the public read-only demo; raises DeploymentConfigError if unusable."""
    from measured_rag.deployment import load_public_demo_config

    demo = load_public_demo_config()
    return AppPaths(
        repo_root=REPO_ROOT,
        eval_config_path=demo.config_path,
        dataset_path=None,
        index_path=demo.index_path,
        report_dir=DEFAULT_REPORT_DIR,  # never listed or written in the public demo
        manifest_path=demo.manifest_path,
        k_values=list(demo.k_values),
        strategies=[
            {"name": "dense_vector"},
            {"name": "bm25"},
            {"name": "hybrid_rrf", "params": {"rrf_k": 60}},
        ],
        experiment_id=demo.experiment_id,
        read_only=True,
        corpus_label=demo.corpus_label,
        historical_reports_note=demo.historical_reports_note,
    )


def load_app_paths(config_path: Path = DEFAULT_EVAL_CONFIG) -> AppPaths:
    """Paths for the UI. The public demo always uses configs/deploy/public_demo.yaml."""
    if public_demo_active():
        return _public_demo_app_paths()
    cfg = load_eval_config(config_path)
    dataset_path = _resolve((cfg.get("dataset") or {}).get("path"), REPO_ROOT)
    index_path = _resolve((cfg.get("index") or {}).get("path"), REPO_ROOT)
    report_dir = _resolve((cfg.get("reporting") or {}).get("output_dir"), REPO_ROOT) or DEFAULT_REPORT_DIR
    k_values = [int(k) for k in (cfg.get("retrieval") or {}).get("k_values") or [1, 3, 5]]
    strategies = cfg.get("strategies") or [
        {"name": "dense_vector"},
        {"name": "bm25"},
        {"name": "hybrid_rrf", "params": {"rrf_k": 60}},
    ]
    return AppPaths(
        repo_root=REPO_ROOT,
        eval_config_path=config_path,
        dataset_path=dataset_path,
        index_path=index_path,
        report_dir=report_dir,
        manifest_path=DEFAULT_MANIFEST,
        k_values=k_values,
        strategies=strategies,
        experiment_id=cfg.get("experiment_id"),
    )


def load_store(index_path: Path | None):
    """Load the configured *evaluation* index as a detached, read-only copy.

    Returns (store, error_message). Never creates a substitute index. The
    returned ``DetachedIndexSnapshot`` cannot be saved back, so evaluation
    access through the UI cannot become writable. No app lock is taken: the
    app has no writer for evaluation indexes (P3.2 storage separation), and
    index builders replace the file atomically.
    """
    if index_path is None or str(index_path).strip() == "":
        return None, "No index path configured (configs/eval/default_eval.yaml: index.path)."
    if not index_path.exists():
        return None, (
            f"Configured index is missing: {display_path(index_path)}. "
            "Build it explicitly with scripts/index.py (the app does not create or rebuild indexes)."
        )
    try:
        from measured_rag.store_accessor import DetachedIndexSnapshot
    except Exception as exc:
        return None, public_safe_text(f"Failed to import index loader: {exc}")
    try:
        return DetachedIndexSnapshot(index_path), None
    except Exception as exc:
        return None, public_safe_text(f"Index is unavailable or incompatible: {exc}")


def load_app_document_store(app_paths: AppDocumentPaths):
    """Load the application-managed index as a detached copy under its lock.

    Returns (store, error_message). An app index that does not exist yet
    (no uploads) loads as an empty store; nothing is created on disk.
    """
    from measured_rag.deployment import writes_blocked

    if writes_blocked():
        # Public demo: no uploaded documents exist or are read (no shared visitor state).
        return None, "Uploaded documents are disabled in this public read-only demo."
    try:
        from measured_rag.file_lock import LockAcquisitionError
    except Exception as exc:
        return None, f"Failed to import index accessor: {exc}"
    if not app_paths.storage_root.is_dir():
        return None, "No uploaded documents yet (application document storage not created)."
    try:
        return app_store_accessor(app_paths).read_index_store(), None
    except LockAcquisitionError:
        return None, "Uploaded-documents index is busy (update in progress). Try again."
    except Exception as exc:
        return None, f"Uploaded-documents index is unavailable: {exc}"


def _status_from_store(status: dict[str, Any], store, err: str | None) -> dict[str, Any]:
    status["error"] = err
    if store is not None:
        status["loadable"] = True
        status["embedding_model_id"] = store.embedding_model_id
        status["embedding_dimension"] = store.embedding_dimension
        status["chunk_count"] = store.count_chunks()
        try:
            status["document_count"] = len(store._sources)  # type: ignore[attr-defined]
        except Exception:
            status["document_count"] = None
    return status


def app_index_status(app_paths: AppDocumentPaths) -> dict[str, Any]:
    status: dict[str, Any] = {
        "configured_path": str(app_paths.index_path),
        "exists": app_paths.index_path.exists(),
        "is_temp_path": False,
        "loadable": False,
        "error": None,
    }
    store, err = load_app_document_store(app_paths)
    return _status_from_store(status, store, err)


def index_status(index_path: Path | None) -> dict[str, Any]:
    status: dict[str, Any] = {
        "configured_path": display_path(index_path) if index_path else None,
        "exists": bool(index_path and index_path.exists()),
        "is_temp_path": False,
        "loadable": False,
        "error": None,
    }
    if index_path:
        p = str(index_path).lower()
        status["is_temp_path"] = ("\\temp\\" in p) or ("/temp/" in p) or p.startswith(str(Path.home() / "appdata/local/temp").lower())
    store, err = load_store(index_path)
    return _status_from_store(status, store, err)


def list_benchmark_reports(report_dir: Path) -> list[Path]:
    from measured_rag.deployment import writes_blocked

    # Public demo: historical reports (earlier, mixed corpus) are never presented.
    if writes_blocked():
        return []
    if not report_dir.exists():
        return []
    files = sorted(report_dir.glob("*_benchmark.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def load_benchmark_report(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def load_manifest_sources(manifest_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not manifest_path.exists():
        return [], f"Manifest not found: {display_path(manifest_path)}"
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        sources = data.get("sources") or []
        if not isinstance(sources, list):
            return [], "Manifest 'sources' must be a list."
        return [s for s in sources if isinstance(s, dict)], None
    except Exception as exc:
        return [], public_safe_text(f"Failed to read manifest: {exc}")


def clear_caches() -> None:
    try:
        import streamlit as st

        st.cache_data.clear()
        st.cache_resource.clear()
    except Exception:
        pass

