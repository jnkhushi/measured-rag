"""P3.2 audit M1: DATA_DIR must never place app storage in protected data.

Each test builds an isolated temp "repo" with its own data/{index,eval,raw,
processed,performance} folders and a synthetic evaluation index. The real
repository's data/ is never written: the one check against it (default
repo_root) only validates and never creates anything.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ui import data as ui_data
from app.ui.data import (
    PROTECTED_DATA_SUBDIRS,
    AppDocumentPaths,
    AppStorageError,
    app_document_paths,
    check_app_write_target,
)
from app.ui.pages.document_management import app_document_service
from measured_rag.config.settings import get_settings

IS_WINDOWS = os.name == "nt"


@pytest.fixture(autouse=True)
def _clear_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _set_data_dir(monkeypatch, value) -> None:
    monkeypatch.setenv("DATA_DIR", str(value))
    get_settings.cache_clear()


def _state(root: Path) -> dict[str, str]:
    """Every file (with hash) and directory under *root*."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "<dir>"
    return out


@pytest.fixture
def repo(tmp_path: Path):
    root = tmp_path / "repo"
    for sub in PROTECTED_DATA_SUBDIRS:
        (root / "data" / sub).mkdir(parents=True)
        (root / "data" / sub / "keep.txt").write_text(f"protected {sub}\n", encoding="utf-8")
    eval_index = root / "data" / "index" / "measured-rag-index.json"
    eval_index.write_bytes(b'{"synthetic": "evaluation index"}\n')
    return SimpleNamespace(
        root=root,
        tmp=tmp_path,
        eval_index=eval_index,
        eval_bytes=eval_index.read_bytes(),
        paths=SimpleNamespace(repo_root=root, index_path=eval_index),
        protected_before=_state(root / "data"),
    )


def _assert_rejected_and_untouched(repo, monkeypatch, data_dir) -> None:
    _set_data_dir(monkeypatch, data_dir)
    with pytest.raises(AppStorageError, match="protected evaluation data|dedicated folder"):
        app_document_service(repo.paths)
    # Read path too: no lock file, no store, nothing created.
    store, err = ui_data.load_app_document_store(app_document_paths(repo.root))
    assert store is None and err
    assert _state(repo.root / "data") == repo.protected_before, "protected data changed"
    assert repo.eval_index.read_bytes() == repo.eval_bytes


def _make_junction(link: Path, target: Path) -> None:
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("cannot create junction")


def _make_dir_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create directory symlinks here")


# ---------------------------------------------------------- unsafe DATA_DIR values


@pytest.mark.parametrize("sub", PROTECTED_DATA_SUBDIRS)
def test_data_dir_inside_protected_folder_is_rejected(repo, monkeypatch, sub):
    _assert_rejected_and_untouched(repo, monkeypatch, f"data/{sub}")
    assert not (repo.root / "data" / sub / "app_documents").exists()


@pytest.mark.parametrize("sub", PROTECTED_DATA_SUBDIRS)
def test_absolute_data_dir_inside_protected_folder_is_rejected(repo, monkeypatch, sub):
    _assert_rejected_and_untouched(repo, monkeypatch, repo.root / "data" / sub / "nested")
    assert not (repo.root / "data" / sub / "nested").exists()


def test_existing_app_folder_inside_protected_data_is_not_read_or_locked(repo, monkeypatch):
    # Even if the folder already exists, the reader must not create its lock file there.
    planted = repo.root / "data" / "index" / "app_documents"
    planted.mkdir()
    before = _state(repo.root / "data")
    _set_data_dir(monkeypatch, "data/index")
    store, err = ui_data.load_app_document_store(app_document_paths(repo.root))
    assert store is None and "protected evaluation data" in err
    assert not (planted / "document_management.lock").exists()
    assert _state(repo.root / "data") == before


# ---------------------------------------------------------- storage containing protected data


def test_storage_root_containing_protected_folders_is_rejected(repo):
    bad = AppDocumentPaths(
        data_dir=repo.root / "other",
        storage_root=repo.root / "data",  # contains data/index, data/eval, ...
        index_path=repo.root / "data" / "index.json",
        registry_path=repo.root / "data" / "document_registry.json",
        repo_root=repo.root,
    )
    with pytest.raises(AppStorageError, match="protected evaluation data"):
        ui_data.prepare_app_storage(bad, repo.eval_index)
    assert not (repo.root / "other").exists()
    assert _state(repo.root / "data") == repo.protected_before


def test_storage_root_at_repository_root_is_rejected(repo):
    bad = AppDocumentPaths(
        data_dir=repo.tmp,
        storage_root=repo.root,
        index_path=repo.root / "index.json",
        registry_path=repo.root / "document_registry.json",
        repo_root=repo.root,
    )
    with pytest.raises(AppStorageError):
        ui_data.prepare_app_storage(bad, None)
    assert not (repo.root / "index.json").exists()


@pytest.mark.skipif(not IS_WINDOWS, reason="junctions are Windows-only")
def test_junction_app_folder_to_data_parent_is_rejected(repo, monkeypatch):
    (repo.root / "custom").mkdir()
    _make_junction(repo.root / "custom" / "app_documents", repo.root / "data")
    _assert_rejected_and_untouched(repo, monkeypatch, "custom")


# ---------------------------------------------------------- aliases


@pytest.mark.parametrize("value", ["other/../data/index", "data/eval/../raw", "./data/./processed", "data/index/../performance/."])
def test_dotdot_and_dot_aliases_are_rejected(repo, monkeypatch, value):
    _assert_rejected_and_untouched(repo, monkeypatch, value)
    assert not (repo.root / "other").exists()


@pytest.mark.skipif(not IS_WINDOWS, reason="case-insensitive paths are Windows behaviour")
@pytest.mark.parametrize("value", ["DATA/INDEX", "Data/Eval", "data/RAW"])
def test_case_aliases_are_rejected(repo, monkeypatch, value):
    _assert_rejected_and_untouched(repo, monkeypatch, value)


@pytest.mark.skipif(not IS_WINDOWS, reason="trailing-dot stripping is Win32 behaviour")
def test_trailing_dot_alias_is_rejected(repo, monkeypatch):
    _assert_rejected_and_untouched(repo, monkeypatch, str(repo.root / "data" / "index") + ".")


@pytest.mark.skipif(not IS_WINDOWS, reason="8.3 short names are Windows-only")
def test_short_name_alias_is_rejected(repo, monkeypatch):
    target = repo.root / "data" / "performance"
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(target), buf, 1024)
    if not n or buf.value.lower() == str(target).lower():
        pytest.skip("8.3 short names unavailable on this volume")
    _assert_rejected_and_untouched(repo, monkeypatch, buf.value)


@pytest.mark.skipif(not IS_WINDOWS, reason="junctions are Windows-only")
@pytest.mark.parametrize("sub", ["index", "eval", "raw"])
def test_junction_alias_to_protected_folder_is_rejected(repo, monkeypatch, sub):
    _make_junction(repo.root / "innocent", repo.root / "data" / sub)
    _assert_rejected_and_untouched(repo, monkeypatch, "innocent")


@pytest.mark.parametrize("sub", ["processed", "performance"])
def test_symlink_alias_to_protected_folder_is_rejected(repo, monkeypatch, sub):
    _make_dir_symlink(repo.root / "innocent", repo.root / "data" / sub)
    _assert_rejected_and_untouched(repo, monkeypatch, "innocent")


# ---------------------------------------------------------- evaluation index folder


def test_storage_inside_configured_eval_index_folder_is_rejected(repo, monkeypatch):
    custom_eval = repo.root / "evalstore" / "idx.json"
    custom_eval.parent.mkdir()
    custom_eval.write_bytes(b"{}")
    before = _state(repo.root)
    _set_data_dir(monkeypatch, "evalstore")
    paths = SimpleNamespace(repo_root=repo.root, index_path=custom_eval)
    with pytest.raises(AppStorageError, match="evaluation index folder"):
        app_document_service(paths)
    assert _state(repo.root) == before
    assert custom_eval.read_bytes() == b"{}"


# ---------------------------------------------------------- valid custom locations


def test_valid_relative_custom_data_dir_works(repo, monkeypatch):
    _set_data_dir(monkeypatch, "var/appdata")
    svc = app_document_service(repo.paths)
    app = app_document_paths(repo.root)
    (app.storage_root / "u.txt").write_text("user document text " * 30, encoding="utf-8")
    assert svc.upload("u.txt").action == "new"
    store, err = ui_data.load_app_document_store(app)
    assert err is None and store.count_chunks() > 0
    assert _state(repo.root / "data") == repo.protected_before
    assert repo.eval_index.read_bytes() == repo.eval_bytes


def test_valid_absolute_custom_data_dir_outside_repo_works(repo, monkeypatch):
    outside = repo.tmp / "elsewhere" / "app-data"
    _set_data_dir(monkeypatch, outside)
    svc = app_document_service(repo.paths)
    assert Path(svc.storage_root) == outside / "app_documents"
    assert (outside / "app_documents").is_dir()
    assert _state(repo.root / "data") == repo.protected_before


def test_default_data_dir_still_works(repo, monkeypatch):
    _set_data_dir(monkeypatch, "data")
    svc = app_document_service(repo.paths)
    assert Path(svc.storage_root) == repo.root / "data" / "app_documents"
    # app_documents is a sibling of the protected folders; none of them changed.
    after = {k: v for k, v in _state(repo.root / "data").items() if not k.startswith("app_documents")}
    assert after == repo.protected_before
    assert repo.eval_index.read_bytes() == repo.eval_bytes


# ---------------------------------------------------------- real repository (validation only)


@pytest.mark.parametrize("sub", PROTECTED_DATA_SUBDIRS)
def test_real_repository_protected_folders_are_guarded_by_default(sub):
    # repo_root omitted -> this repository. check_app_write_target never creates anything.
    root = ui_data.REPO_ROOT / "data" / sub / "app_documents"
    bad = AppDocumentPaths(
        data_dir=ui_data.REPO_ROOT / "data" / sub,
        storage_root=root,
        index_path=root / "index.json",
        registry_path=root / "document_registry.json",
    )
    with pytest.raises(AppStorageError, match="protected evaluation data"):
        check_app_write_target(bad.index_path, bad, None)
    assert not root.exists()
