"""P3.2 in-process tests for measured_rag.file_lock semantics.

Covers acquisition/release order, cleanup-failure precedence, fail-closed
acquisition, platform selection and process-wide entry sharing. Failures are
injected by replacing the module-level OS primitives; injected failures call
the real primitive first so no OS handle or lock is leaked. Cross-process
behaviour is covered separately in test_document_upload_p32.py.
"""

from __future__ import annotations

import errno
import inspect
import os
import threading
from pathlib import Path

import pytest

from measured_rag import file_lock
from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.file_lock import (
    LockAcquisitionError,
    LockCleanupError,
    LockManager,
    canonical_lock_path,
)
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.journal import JournalStore


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    root = tmp_path / "storage"
    root.mkdir()
    return root


def _entry(root):
    return LockManager()._get_entry(root)


class Recorder:
    """Wrap OS primitives, record call order and optionally inject failures."""

    def __init__(self, monkeypatch, root, fail_unlock=False, fail_close=False):
        self.calls: list[str] = []
        self.root = root
        real_unlock, real_close, real_lock = file_lock._os_unlock, file_lock._os_close, file_lock._os_try_lock

        def lock(fd):
            real_lock(fd)
            self.calls.append("lock")

        def unlock(fd):
            self.calls.append(f"unlock(mutex_held={_entry(root).mutex.locked()})")
            real_unlock(fd)
            if fail_unlock:
                raise OSError(errno.EIO, "injected unlock failure")

        def close(fd):
            self.calls.append(f"close(mutex_held={_entry(root).mutex.locked()})")
            real_close(fd)
            if fail_close:
                raise OSError(errno.EIO, "injected close failure")

        monkeypatch.setattr(file_lock, "_os_try_lock", lock)
        monkeypatch.setattr(file_lock, "_os_unlock", unlock)
        monkeypatch.setattr(file_lock, "_os_close", close)


# ------------------------------------------------------------ platform (A)


def test_platform_selected_with_os_name_not_o_nonblock():
    assert file_lock._IS_WINDOWS is (os.name == "nt")
    source = inspect.getsource(file_lock)
    assert "O_NONBLOCK" not in source
    assert 'os.name == "nt"' in source


# ------------------------------------------------------------ ordering


def test_success_releases_in_order_and_mutex_last(storage, monkeypatch):
    rec = Recorder(monkeypatch, storage)
    with LockManager().transaction(storage, timeout=1) as entry:
        rec.calls.append("body")
        assert entry.mutex.locked()
    assert rec.calls == ["lock", "body", "unlock(mutex_held=True)", "close(mutex_held=True)"]
    assert not _entry(storage).mutex.locked()


def test_no_os_handle_retained_between_transactions(storage):
    entry = _entry(storage)
    assert set(vars(entry)) == {"path", "mutex"}


# ------------------------------------------------------------ cleanup (C)


def test_success_but_unlock_fails_reports_failure_and_still_closes(storage, monkeypatch):
    rec = Recorder(monkeypatch, storage, fail_unlock=True)
    with pytest.raises(LockCleanupError) as info:
        with LockManager().transaction(storage, timeout=1):
            rec.calls.append("body")
    assert [type(e) for e in info.value.failures] == [OSError]
    assert "unlock" in info.value.message
    assert rec.calls[-1].startswith("close(")  # close attempted after failed unlock
    assert not _entry(storage).mutex.locked()


def test_success_but_close_fails_reports_failure(storage, monkeypatch):
    Recorder(monkeypatch, storage, fail_close=True)
    with pytest.raises(LockCleanupError) as info:
        with LockManager().transaction(storage, timeout=1):
            pass
    assert "close" in info.value.message
    assert not _entry(storage).mutex.locked()


def test_success_but_both_cleanup_steps_fail(storage, monkeypatch):
    rec = Recorder(monkeypatch, storage, fail_unlock=True, fail_close=True)
    with pytest.raises(LockCleanupError) as info:
        with LockManager().transaction(storage, timeout=1):
            pass
    assert len(info.value.failures) == 2
    assert info.value.__cause__ is info.value.failures[0]
    assert rec.calls[-2].startswith("unlock(") and rec.calls[-1].startswith("close(")
    assert not _entry(storage).mutex.locked()


def test_operation_failure_stays_primary_when_cleanup_fails(storage, monkeypatch):
    Recorder(monkeypatch, storage, fail_unlock=True, fail_close=True)
    with pytest.raises(ValueError, match="primary") as info:
        with LockManager().transaction(storage, timeout=1):
            raise ValueError("primary")
    notes = " ".join(getattr(info.value, "__notes__", []))
    assert "unlock" in notes and "close" in notes
    assert str(storage) not in notes  # redacted: no directory path
    assert not _entry(storage).mutex.locked()


def test_operation_failure_with_clean_cleanup_is_unchanged(storage):
    with pytest.raises(KeyError):
        with LockManager().transaction(storage, timeout=1):
            raise KeyError("x")
    assert not _entry(storage).mutex.locked()
    with LockManager().transaction(storage, timeout=0):
        pass


# ------------------------------------------------------------ fail closed


def test_missing_storage_root_fails_closed_without_running_body(tmp_path):
    ran = []
    with pytest.raises(LockAcquisitionError) as info:
        with LockManager().transaction(tmp_path / "absent", timeout=1):
            ran.append(True)
    assert ran == []
    assert str(tmp_path) not in info.value.message
    assert not (tmp_path / "absent").exists()
    assert not _entry(tmp_path / "absent").mutex.locked()


def test_non_contention_lock_error_fails_closed_and_closes_handle(storage, monkeypatch):
    closed = []
    real_close = file_lock._os_close

    def broken_lock(fd):
        raise OSError(errno.EIO, "device error")

    def close(fd):
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(file_lock, "_os_try_lock", broken_lock)
    monkeypatch.setattr(file_lock, "_os_close", close)
    with pytest.raises(LockAcquisitionError, match="cannot acquire OS lock"):
        with LockManager().transaction(storage, timeout=5):
            pytest.fail("body must not run")
    assert len(closed) == 1
    assert not _entry(storage).mutex.locked()


def test_same_process_contention_times_out_on_mutex(storage):
    entered, release = threading.Event(), threading.Event()

    def holder():
        with LockManager().transaction(storage, timeout=5):
            entered.set()
            release.wait(30)

    t = threading.Thread(target=holder)
    t.start()
    try:
        assert entered.wait(30)
        with pytest.raises(LockAcquisitionError, match="in-process transaction mutex"):
            with LockManager().transaction(storage, timeout=0):
                pass
    finally:
        release.set()
        t.join(30)
    with LockManager().transaction(storage, timeout=0):
        pass


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_timeouts_rejected(storage, bad):
    with pytest.raises((ValueError, TypeError)):
        with LockManager().transaction(storage, timeout=bad):
            pass


# ------------------------------------------------------------ shared entries


def test_entries_shared_across_manager_instances_and_path_spellings(storage, monkeypatch):
    monkeypatch.chdir(storage.parent)
    a = LockManager()._get_entry(storage)
    b = LockManager()._get_entry(str(storage))
    c = LockManager()._get_entry(Path("storage"))
    d = LockManager()._get_entry(storage / "." )
    assert a is b is c is d
    assert a.path == canonical_lock_path(storage)
    assert LockManager()._get_entry(storage.parent) is not a


def test_two_service_instances_share_lock_and_see_each_others_commits(storage, tmp_path):
    index_path, registry_path = tmp_path / "index.json", tmp_path / "registry.json"
    s1 = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    s2 = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    (storage / "a.txt").write_text("alpha " * 50, encoding="utf-8")
    (storage / "b.txt").write_text("beta " * 50, encoding="utf-8")
    ra = s1.upload("a.txt")
    rb = s2.upload("b.txt")  # s2's in-memory index predates ra; must reload under the lock
    assert ra.action == rb.action == "new"
    persisted = LocalVectorStore(index_path)
    docs = {c["document_id"] for c in persisted.all_chunks()}
    assert docs == {ra.document_id, rb.document_id}

    # Both services resolve to the one process-wide entry for this root.
    assert s1._lock_manager._get_entry(storage) is s2._lock_manager._get_entry(storage)


# ------------------------------------------------------------ service surfacing


def test_upload_reports_failure_when_cleanup_fails_after_commit(storage, tmp_path, monkeypatch):
    index_path = tmp_path / "index.json"
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(tmp_path / "r.json"))
    (storage / "c.txt").write_text("gamma " * 50, encoding="utf-8")
    Recorder(monkeypatch, storage, fail_unlock=True)
    result = svc.upload("c.txt")
    assert result.valid is False and result.action == "error"
    assert "lock cleanup failed" in result.reason
    # The data change itself committed before cleanup ran (documented semantics).
    states = [e.state for e in JournalStore(Path(str(index_path) + ".journal.json")).load().entries]
    assert states == ["prepared", "committed"]


def test_delete_raises_when_cleanup_fails(storage, tmp_path, monkeypatch):
    svc = DocumentUploadService(storage, LocalVectorStore(tmp_path / "i.json"), DocumentRegistry(tmp_path / "r.json"))
    (storage / "d.txt").write_text("delta " * 50, encoding="utf-8")
    doc = svc.upload("d.txt")
    Recorder(monkeypatch, storage, fail_close=True)
    with pytest.raises(LockCleanupError):
        svc.delete_document(doc.document_id)


def test_recovery_does_not_roll_back_an_already_rolled_back_op_again(storage, tmp_path):
    """Regression: rolled_back ops were re-rolled-back on every recovery pass,
    which would overwrite later committed changes to the same document."""
    from measured_rag.journal import JournalEntry

    index_path, registry_path = tmp_path / "index.json", tmp_path / "registry.json"
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    (storage / "e.txt").write_text("version one aa " * 30, encoding="utf-8")
    v1 = svc.upload("e.txt")
    svc.journal.append(
        JournalEntry(op_id="old-crash", op_type="update", document_id=v1.document_id, state="prepared",
                     timestamp="2026-01-01T00:00:00+00:00", previous=svc._snapshot_document(v1.document_id))
    )
    svc.recover()  # rolls back old-crash (no-op content-wise)
    (storage / "e.txt").write_text("version two bb " * 30, encoding="utf-8")
    v2 = svc.upload("e.txt")
    assert v2.version == 2

    DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    svc.recover()
    rec = DocumentRegistry(registry_path).get(v1.document_id)
    assert rec.version == 2 and rec.content_hash == v2.content_hash
    states = [e.state for e in svc.journal.load().entries if e.op_id == "old-crash"]
    assert states == ["prepared", "rolled_back"]
