"""P3.2 cross-process concurrency tests (real separate OS processes).

Every test here starts child processes with the ``spawn`` start method, so the
OS file lock (``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX) is what
provides mutual exclusion between them -- not in-process thread locks.
Ordering is forced with ``multiprocessing`` Events/Barriers/Queues; no test
relies on a sleep for correctness. Isolated temp directories, deterministic
HashingEmbedder, no protected data, no external providers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_mod
from pathlib import Path

import _p32_workers as w
import pytest

from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService
from measured_rag.file_lock import LockAcquisitionError, LockManager
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.journal import JournalStore

CTX = mp.get_context("spawn")
WAIT = w.WAIT


# ------------------------------------------------------------------ helpers


class Procs:
    """Start/join helper that never leaves orphan processes behind."""

    def __init__(self) -> None:
        self.procs: list[mp.Process] = []

    def start(self, target, *args) -> mp.Process:
        p = CTX.Process(target=target, args=args, daemon=True)
        p.start()
        self.procs.append(p)
        return p

    def join_all(self) -> None:
        for p in self.procs:
            p.join(WAIT)
        alive = [p for p in self.procs if p.is_alive()]
        for p in alive:
            p.kill()
            p.join(WAIT)
        assert not alive, "child process did not finish (possible deadlock)"
        for p in self.procs:
            assert p.exitcode == 0, f"child exited with {p.exitcode}"

    def kill_all(self) -> None:
        for p in self.procs:
            if p.is_alive():
                p.kill()
                p.join(WAIT)


@pytest.fixture
def procs():
    helper = Procs()
    yield helper
    helper.kill_all()


def get(q, timeout: float = WAIT):
    try:
        return q.get(timeout=timeout)
    except queue_mod.Empty:  # pragma: no cover - failure path
        pytest.fail("timed out waiting for child process result")


def layout(tmp_path: Path) -> tuple[str, str, str]:
    storage = tmp_path / "storage"
    storage.mkdir()
    return str(storage), str(tmp_path / "index.json"), str(tmp_path / "registry.json")


def try_lock_in_child(procs: Procs, storage: str, timeout: float):
    q = CTX.Queue()
    p = procs.start(w.try_lock, storage, timeout, q)
    result = get(q)
    p.join(WAIT)
    return result


def start_holder(procs: Procs, storage: str, raise_inside: bool = False):
    locked, release, exit_evt = CTX.Event(), CTX.Event(), CTX.Event()
    q = CTX.Queue()
    p = procs.start(w.hold_lock, storage, locked, release, exit_evt, raise_inside, q)
    assert locked.wait(WAIT), "holder never acquired the lock"
    assert get(q)[0] == "locked"
    return p, release, exit_evt, q


# ------------------------------------------------------- raw lock behaviour


def test_cross_process_lock_excludes_other_process_and_releases_on_success(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    holder, release, exit_evt, q = start_holder(procs, storage)

    # Holder is inside its transaction: a different process must be refused.
    status, elapsed, _msg = try_lock_in_child(procs, storage, timeout=0)
    assert status == "LockAcquisitionError"
    # ...and the parent process too (separate OS handle, separate process mutex).
    with pytest.raises(LockAcquisitionError):
        with LockManager().transaction(storage, timeout=0):
            pass

    release.set()
    assert get(q) == ("released", "ok")
    # Holder is still alive: the release came from transaction cleanup, not exit.
    assert holder.is_alive()
    assert try_lock_in_child(procs, storage, timeout=0)[0] == "acquired"
    with LockManager().transaction(storage, timeout=0):
        pass
    exit_evt.set()
    procs.join_all()


def test_cross_process_lock_released_after_exception(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    holder, release, exit_evt, q = start_holder(procs, storage, raise_inside=True)
    assert try_lock_in_child(procs, storage, timeout=0)[0] == "LockAcquisitionError"

    release.set()
    status, detail = get(q)
    assert status == "released" and detail.startswith("raised:")
    assert holder.is_alive()
    assert try_lock_in_child(procs, storage, timeout=0)[0] == "acquired"
    exit_evt.set()
    procs.join_all()


def test_cross_process_acquisition_timeout_fails_closed(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    _holder, release, exit_evt, q = start_holder(procs, storage)

    status, elapsed, msg = try_lock_in_child(procs, storage, timeout=0.5)
    assert status == "LockAcquisitionError"
    assert elapsed >= 0.5
    assert "timed out" in msg
    # Redacted diagnostic: lock file name only, never the directory path.
    assert storage not in msg

    release.set()
    get(q)
    exit_evt.set()
    procs.join_all()


def test_os_releases_lock_when_holder_process_is_killed(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    holder, _release, _exit, _q = start_holder(procs, storage)
    holder.kill()
    holder.join(WAIT)
    assert not holder.is_alive()
    # The OS drops the lock with the process; release timing after termination
    # is OS-managed, so wait (bounded) rather than try once.
    with LockManager().transaction(storage, timeout=30):
        pass


def test_separate_storage_roots_do_not_block_each_other(tmp_path, procs):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    _holder, release, exit_evt, q = start_holder(procs, str(root_a))

    assert try_lock_in_child(procs, str(root_b), timeout=0)[0] == "acquired"
    with LockManager().transaction(root_b, timeout=0):
        pass
    assert try_lock_in_child(procs, str(root_a), timeout=0)[0] == "LockAcquisitionError"

    release.set()
    get(q)
    exit_evt.set()
    procs.join_all()


def test_cross_process_mutual_exclusion_no_lost_updates_no_interleaving(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    counter = tmp_path / "counter.txt"
    log = tmp_path / "log.txt"
    counter.write_text("0", encoding="utf-8")
    log.write_text("", encoding="utf-8")
    n_procs, iterations = 4, 25
    barrier = CTX.Barrier(n_procs)
    q = CTX.Queue()
    for _ in range(n_procs):
        procs.start(w.counter_worker, storage, str(counter), str(log), iterations, barrier, q)
    pids = {get(q)[1] for _ in range(n_procs)}
    procs.join_all()

    assert int(counter.read_text(encoding="utf-8")) == n_procs * iterations
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * n_procs * iterations
    # Critical sections must strictly alternate enter/exit by the same pid.
    for i in range(0, len(lines), 2):
        enter, exit_ = lines[i].split(), lines[i + 1].split()
        assert enter[0] == "enter" and exit_[0] == "exit" and enter[1] == exit_[1], lines[i : i + 2]
    assert {line.split()[1] for line in lines} == {str(p) for p in pids}
    assert len(pids) == n_procs


def test_cleanup_failure_semantics_in_separate_process(tmp_path, procs):
    storage, _, _ = layout(tmp_path)
    q = CTX.Queue()
    procs.start(w.cleanup_failure_worker, storage, q)
    results = get(q)
    procs.join_all()
    assert results["success_path"] == "LockCleanupError:['OSError']"
    assert results["failure_path"] == "ValueError:primary:notes=1:True"
    # The injected failure ran after a real unlock + close, so the lock is free.
    with LockManager().transaction(storage, timeout=0):
        pass


# ---------------------------------------------------- service-level races


def _final_state(index_path: str, registry_path: str, journal_path: Path):
    index = LocalVectorStore(index_path)
    registry = DocumentRegistry(registry_path)
    journal = JournalStore(journal_path).load()
    return index, registry, journal


def _assert_index_matches_registry(index: LocalVectorStore, registry: DocumentRegistry):
    chunks_by_doc: dict[str, set[str]] = {}
    for c in index.all_chunks():
        chunks_by_doc.setdefault(c["document_id"], set()).add(c["id"])
    records = {r.document_id: r for r in registry.all_records()}
    assert set(chunks_by_doc) == set(records), "orphan chunks or chunkless records"
    for doc_id, rec in records.items():
        assert set(rec.chunk_ids) == chunks_by_doc[doc_id]
        assert index.get_source(doc_id) is not None


def _assert_journal_resolved(journal):
    states: dict[str, set[str]] = {}
    for e in journal.entries:
        states.setdefault(e.op_id, set()).add(e.state)
    unresolved = [op for op, s in states.items() if s == {"prepared"}]
    assert not unresolved, f"unresolved prepared entries: {unresolved}"


def test_two_processes_upload_different_documents_no_lost_update(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    for i in range(6):
        Path(storage, f"doc{i}.txt").write_text(f"distinct document number {i} " * 30, encoding="utf-8")
    barrier = CTX.Barrier(2)
    q = CTX.Queue()
    procs.start(w.upload_worker, storage, index_path, registry_path, ["doc0.txt", "doc2.txt", "doc4.txt"], barrier, q)
    procs.start(w.upload_worker, storage, index_path, registry_path, ["doc1.txt", "doc3.txt", "doc5.txt"], barrier, q)
    results = get(q) + get(q)
    procs.join_all()

    assert all(valid and action == "new" for _, valid, action, *_ in results), results
    index, registry, journal = _final_state(index_path, registry_path, Path(index_path + ".journal.json"))
    assert len(registry.all_records()) == 6
    _assert_index_matches_registry(index, registry)
    _assert_journal_resolved(journal)


def test_two_processes_upload_identical_content_single_record(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    Path(storage, "same_a.txt").write_text("identical body " * 30, encoding="utf-8")
    Path(storage, "same_b.txt").write_text("identical body " * 30, encoding="utf-8")
    barrier = CTX.Barrier(2)
    q = CTX.Queue()
    procs.start(w.upload_worker, storage, index_path, registry_path, ["same_a.txt"], barrier, q)
    procs.start(w.upload_worker, storage, index_path, registry_path, ["same_b.txt"], barrier, q)
    results = get(q) + get(q)
    procs.join_all()

    actions = sorted(r[2] for r in results)
    assert actions == ["new", "unchanged"], results
    assert results[0][3] == results[1][3], "both must resolve to one document ID"
    index, registry, journal = _final_state(index_path, registry_path, Path(index_path + ".journal.json"))
    assert len(registry.all_records()) == 1
    _assert_index_matches_registry(index, registry)
    _assert_journal_resolved(journal)


def test_concurrent_updates_same_document_no_lost_versions(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    # Same length as every update so chunk counts never shrink (see report:
    # pre-existing M2.3 behaviour leaves stale chunks when an update shrinks).
    Path(storage, "shared.txt").write_text("content from xx round 0 " * 20, encoding="utf-8")
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    first = svc.upload("shared.txt")
    assert first.action == "new"

    n_procs, rounds = 3, 4
    barrier = CTX.Barrier(n_procs)
    q = CTX.Queue()
    for i in range(n_procs):
        procs.start(w.update_worker, storage, index_path, registry_path, "shared.txt", f"p{i}", rounds, barrier, q)
    results = [r for _ in range(n_procs) for r in get(q)]
    procs.join_all()

    updated = [r for r in results if r[0] and r[1] == "updated"]
    assert updated, results
    index, registry, journal = _final_state(index_path, registry_path, Path(index_path + ".journal.json"))
    records = registry.all_records()
    assert len(records) == 1 and records[0].document_id == first.document_id
    # Every committed update bumped the version exactly once: none were lost.
    assert records[0].version == 1 + len(updated)
    assert sorted(r[2] for r in updated) == list(range(2, 2 + len(updated)))
    _assert_index_matches_registry(index, registry)
    _assert_journal_resolved(journal)


def test_concurrent_startup_recovery_two_processes(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    Path(storage, "r.txt").write_text("recoverable doc " * 30, encoding="utf-8")
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    committed = svc.upload("r.txt")
    # Simulate a crashed update: PREPARED entry whose before-state is the committed doc,
    # with the index left in a mutated state.
    from measured_rag.journal import JournalEntry

    prev = svc._snapshot_document(committed.document_id)
    svc.index.replace_document_state(committed.document_id, None, [], {})
    svc.journal.append(
        JournalEntry(op_id="crashed-op", op_type="update", document_id=committed.document_id,
                     state="prepared", timestamp="2026-01-01T00:00:00+00:00", previous=prev)
    )

    barrier = CTX.Barrier(2)
    q = CTX.Queue()
    procs.start(w.construct_service_worker, storage, index_path, registry_path, barrier, q)
    procs.start(w.construct_service_worker, storage, index_path, registry_path, barrier, q)
    outcomes = [get(q), get(q)]
    procs.join_all()

    assert outcomes == [("ok", ""), ("ok", "")], outcomes
    index, registry, journal = _final_state(index_path, registry_path, Path(index_path + ".journal.json"))
    rolled = [e for e in journal.entries if e.op_id == "crashed-op" and e.state == "rolled_back"]
    assert len(rolled) == 1, "exactly one process may roll back; the other must see it resolved"
    _assert_index_matches_registry(index, registry)
    assert registry.get(committed.document_id).content_hash == committed.content_hash


def test_long_lived_service_recovers_peer_killed_mid_upload(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    Path(storage, "keep.txt").write_text("document that must survive " * 20, encoding="utf-8")
    Path(storage, "crash.txt").write_text("document whose upload is interrupted " * 20, encoding="utf-8")
    Path(storage, "after.txt").write_text("document uploaded after the crash " * 20, encoding="utf-8")

    # Long-lived service in this process, created before the peer crashes.
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    keep = svc.upload("keep.txt")

    index_written = CTX.Event()
    peer = procs.start(w.crash_mid_upload_worker, storage, index_path, registry_path, "crash.txt", index_written)
    assert index_written.wait(WAIT), "peer never reached the post-index crash point"
    peer.kill()
    peer.join(WAIT)

    # Peer left partial index state and a PREPARED entry on disk.
    on_disk = LocalVectorStore(index_path)
    crashed_ids = {c["document_id"] for c in on_disk.all_chunks()} - {keep.document_id}
    assert len(crashed_ids) == 1

    after = svc.upload("after.txt")  # waits for the OS to drop the dead peer's lock
    assert after.valid and after.action == "new", after

    index, registry, journal = _final_state(index_path, registry_path, Path(index_path + ".journal.json"))
    assert {r.document_id for r in registry.all_records()} == {keep.document_id, after.document_id}
    _assert_index_matches_registry(index, registry)
    _assert_journal_resolved(journal)
    assert any(e.state == "rolled_back" and e.document_id in crashed_ids for e in journal.entries)


def test_retrieval_snapshots_consistent_while_other_process_writes(tmp_path, procs):
    storage, index_path, registry_path = layout(tmp_path)
    Path(storage, "live.txt").write_text("writer version x " * 40, encoding="utf-8")
    svc = DocumentUploadService(storage, LocalVectorStore(index_path), DocumentRegistry(registry_path))
    assert svc.upload("live.txt").action == "new"

    start, stop = CTX.Event(), CTX.Event()
    rq, wq = CTX.Queue(), CTX.Queue()
    procs.start(w.snapshot_reader_worker, storage, index_path, registry_path, start, stop, rq)
    procs.start(w.snapshot_writer_worker, storage, index_path, registry_path, "live.txt", 8, start, stop, wq)
    writes = get(wq)
    count, violations = get(rq)
    procs.join_all()

    assert all(valid for valid, _a, _v in writes), writes
    assert count >= 1
    assert violations == [], violations


def test_child_processes_use_spawn_and_real_os_lock():
    """Record what this run actually exercised (reported in the P3.2 report)."""
    from measured_rag import file_lock

    assert CTX.get_start_method() == "spawn"
    assert file_lock._IS_WINDOWS is (os.name == "nt")
