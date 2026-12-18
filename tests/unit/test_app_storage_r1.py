"""P3.2 audit R1: alternate Windows spellings of protected folders are refused.

Before the fix, DATA_DIR given as an extended-length path (\\\\?\\C:\\...) or a
loopback administrative share (\\\\localhost\\C$\\...) passed the guard and a real
upload wrote app files inside data/index or data/eval. Every test uses a
throwaway temp repo; the real repository's data/ is never touched.

The subst-drive test maps a temporary drive letter and is opt-in
(MEASURED_RAG_TEST_SUBST=1) because it changes the user's drive mappings
for its duration.
"""

from __future__ import annotations

import hashlib
import os
import string
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ui import data as ui_data
from app.ui.data import PROTECTED_DATA_SUBDIRS, AppStorageError, app_document_paths
from app.ui.pages.document_management import app_document_service
from measured_rag.config.settings import get_settings

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows path forms")


@pytest.fixture(autouse=True)
def _clear_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _state(root: Path) -> dict[str, str]:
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
        before=_state(tmp_path),
    )


def _admin_share(path: Path) -> str:
    drive, rest = os.path.splitdrive(str(path))
    return f"\\\\localhost\\{drive[0]}$" + rest


def _assert_refused_end_to_end(repo, monkeypatch, data_dir: str, match: str) -> None:
    """Writer setup and reader both refuse; nothing is created anywhere."""
    monkeypatch.setenv("DATA_DIR", data_dir)
    get_settings.cache_clear()
    with pytest.raises(AppStorageError, match=match):
        app_document_service(repo.paths)
    store, err = ui_data.load_app_document_store(app_document_paths(repo.root))
    assert store is None and err
    assert _state(repo.tmp) == repo.before, "files or folders were created"
    assert repo.eval_index.read_bytes() == repo.eval_bytes


# ------------------------------------------------- previously successful bypasses


@pytest.mark.parametrize("sub", ["index", "eval", "raw", "processed", "performance"])
def test_extended_length_alias_is_refused(repo, monkeypatch, sub):
    _assert_refused_end_to_end(repo, monkeypatch, "\\\\?\\" + str(repo.root / "data" / sub), "extended-length")


@pytest.mark.parametrize("sub", ["index", "eval"])
def test_admin_share_alias_is_refused(repo, monkeypatch, sub):
    _assert_refused_end_to_end(repo, monkeypatch, _admin_share(repo.root / "data" / sub), "UNC")


def test_extended_unc_alias_is_refused(repo, monkeypatch):
    target = "\\\\?\\UNC\\" + _admin_share(repo.root / "data" / "index")[2:]
    _assert_refused_end_to_end(repo, monkeypatch, target, "extended-length")


def test_device_path_alias_is_refused(repo, monkeypatch):
    _assert_refused_end_to_end(repo, monkeypatch, "\\\\.\\" + str(repo.root / "data" / "eval"), "device")


def test_forward_slash_spellings_are_refused(repo, monkeypatch):
    _assert_refused_end_to_end(repo, monkeypatch, "//?/" + str(repo.root / "data" / "raw").replace("\\", "/"), "extended-length")
    _assert_refused_end_to_end(repo, monkeypatch, _admin_share(repo.root / "data" / "raw").replace("\\", "/"), "UNC")


def test_unc_outside_protected_data_is_also_refused(repo, monkeypatch):
    # Network/UNC storage is unsupported even when it is not protected data.
    _assert_refused_end_to_end(repo, monkeypatch, _admin_share(repo.tmp / "elsewhere"), "UNC")
    assert not (repo.tmp / "elsewhere").exists()


def test_existing_planted_folder_behind_extended_alias_is_not_locked(repo, monkeypatch):
    planted = repo.root / "data" / "index" / "app_documents"
    planted.mkdir()
    before = _state(repo.tmp)
    monkeypatch.setenv("DATA_DIR", "\\\\?\\" + str(repo.root / "data" / "index"))
    get_settings.cache_clear()
    store, err = ui_data.load_app_document_store(app_document_paths(repo.root))
    assert store is None and "local-drive" in err
    assert not (planted / "document_management.lock").exists()
    assert _state(repo.tmp) == before


# ------------------------------------------------- identity layer (defence in depth)


def test_identity_check_alone_catches_share_and_drive_equivalence(repo, monkeypatch):
    share = Path(_admin_share(repo.root / "data" / "eval"))
    if not share.exists():
        pytest.skip("administrative share not reachable")
    assert os.path.samefile(share, repo.root / "data" / "eval")
    # Disable the path-form rule: filesystem identity must still refuse it.
    monkeypatch.setattr(ui_data, "_unsupported_path_form", lambda p: None)
    _assert_refused_end_to_end(repo, monkeypatch, str(share), "protected evaluation data")


def test_identity_check_alone_catches_extended_length_alias(repo, monkeypatch):
    monkeypatch.setattr(ui_data, "_unsupported_path_form", lambda p: None)
    _assert_refused_end_to_end(
        repo, monkeypatch, "\\\\?\\" + str(repo.root / "data" / "index"), "protected evaluation data"
    )


def _free_drive_letter() -> str | None:
    used = {d[0].upper() for d in os.listdrives()} if hasattr(os, "listdrives") else set()
    for letter in reversed(string.ascii_uppercase[3:]):
        if letter not in used and not os.path.exists(f"{letter}:\\"):
            return letter
    return None


@pytest.mark.skipif(os.environ.get("MEASURED_RAG_TEST_SUBST") != "1", reason="opt-in: maps a temporary drive letter")
def test_subst_drive_alias_is_refused(repo, monkeypatch):
    letter = _free_drive_letter()
    if letter is None:
        pytest.skip("no free drive letter")
    r = subprocess.run(["subst", f"{letter}:", str(repo.root)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("subst unavailable")
    try:
        assert os.path.samefile(f"{letter}:\\data\\index", repo.root / "data" / "index")
        _assert_refused_end_to_end(repo, monkeypatch, f"{letter}:\\data\\index", "protected evaluation data")
        _assert_refused_end_to_end(repo, monkeypatch, f"{letter}:\\data\\eval\\..\\raw", "protected evaluation data")
    finally:
        subprocess.run(["subst", f"{letter}:", "/D"], capture_output=True)
    assert not os.path.exists(f"{letter}:\\")


# ------------------------------------------------- links still refused


def test_junction_alias_is_refused(repo, monkeypatch):
    link = repo.tmp / "junction_alias"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(repo.root / "data" / "eval")], capture_output=True)
    if r.returncode != 0:
        pytest.skip("cannot create junction")
    repo.before = _state(repo.tmp)
    _assert_refused_end_to_end(repo, monkeypatch, str(link), "protected evaluation data")


def test_symlink_alias_is_refused(repo, monkeypatch):
    link = repo.tmp / "symlink_alias"
    try:
        os.symlink(repo.root / "data" / "index", link, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create directory symlinks here")
    repo.before = _state(repo.tmp)
    _assert_refused_end_to_end(repo, monkeypatch, str(link), "protected evaluation data")


# ------------------------------------------------- ordinary local paths still work


@pytest.mark.parametrize("kind", ["relative", "absolute"])
def test_ordinary_local_custom_storage_works(repo, monkeypatch, kind):
    target = "var/appdata" if kind == "relative" else str(repo.tmp / "outside" / "appdata")
    monkeypatch.setenv("DATA_DIR", target)
    get_settings.cache_clear()
    svc = app_document_service(repo.paths)
    (Path(svc.storage_root) / "u.txt").write_text("user document text " * 30, encoding="utf-8")
    assert svc.upload("u.txt").action == "new"
    store, err = ui_data.load_app_document_store(app_document_paths(repo.root))
    assert err is None and store.count_chunks() > 0
    assert _state(repo.root / "data") == {
        k[len("repo\\data\\"):]: v for k, v in repo.before.items() if k.startswith("repo\\data\\")
    }
    assert repo.eval_index.read_bytes() == repo.eval_bytes


def test_default_data_dir_still_works(repo, monkeypatch):
    monkeypatch.setenv("DATA_DIR", "data")
    get_settings.cache_clear()
    svc = app_document_service(repo.paths)
    assert Path(svc.storage_root) == repo.root / "data" / "app_documents"
