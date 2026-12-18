"""Child-process entry points for the P3.2 multiprocessing tests.

These run in separate OS processes started with the ``spawn`` method, so they
must be importable top-level functions. Each reports results through a
``multiprocessing`` queue; ordering is controlled with Events/Barriers, never
with sleeps. Not collected by pytest (no ``test_`` prefix).
"""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path

WAIT = 60.0  # upper bound on any single wait; a hang fails the test instead of blocking CI


def _service(storage: str, index_path: str, registry_path: str, **kwargs):
    from measured_rag.document_registry import DocumentRegistry
    from measured_rag.document_upload import DocumentUploadService
    from measured_rag.indexing.local_store import LocalVectorStore

    return DocumentUploadService(
        storage_root=storage,
        index=LocalVectorStore(index_path),
        registry=DocumentRegistry(registry_path),
        **kwargs,
    )


def hold_lock(storage, locked_evt, release_evt, exit_evt, raise_inside, q):
    """Hold the transaction lock until told to release; stay alive afterwards.

    Staying alive proves that a later acquisition by another process succeeds
    because the transaction released the OS lock, not because the process exited.
    """
    from measured_rag.file_lock import LockManager

    try:
        with LockManager().transaction(storage, timeout=WAIT):
            q.put(("locked", os.getpid()))
            locked_evt.set()
            release_evt.wait(WAIT)
            if raise_inside:
                raise RuntimeError("deliberate failure inside transaction")
        q.put(("released", "ok"))
    except RuntimeError as exc:
        q.put(("released", f"raised:{exc}"))
    exit_evt.wait(WAIT)


def try_lock(storage, timeout, q):
    from measured_rag.file_lock import LockAcquisitionError, LockManager

    start = time.monotonic()
    try:
        with LockManager().transaction(storage, timeout=timeout):
            q.put(("acquired", time.monotonic() - start))
    except LockAcquisitionError as exc:
        q.put(("LockAcquisitionError", time.monotonic() - start, exc.message))


def counter_worker(storage, counter_path, log_path, iterations, barrier, q):
    """Non-atomic read-modify-write of a shared counter inside the lock.

    Lost updates or interleaved enter/exit log lines would expose a failure of
    cross-process mutual exclusion.
    """
    from measured_rag.file_lock import LockManager

    pid = os.getpid()
    lm = LockManager()
    barrier.wait(WAIT)
    for _ in range(iterations):
        with lm.transaction(storage, timeout=WAIT):
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"enter {pid}\n")
            value = int(Path(counter_path).read_text(encoding="utf-8"))
            Path(counter_path).write_text(str(value + 1), encoding="utf-8")
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"exit {pid}\n")
    q.put(("done", pid))


def cleanup_failure_worker(storage, q):
    """Exercise cleanup-failure semantics inside a real separate process."""
    from measured_rag import file_lock
    from measured_rag.file_lock import LockCleanupError, LockManager

    real_unlock = file_lock._os_unlock

    def failing_unlock(fd):
        real_unlock(fd)  # really unlock, then report a failure
        raise OSError(errno.EIO, "injected unlock failure")

    file_lock._os_unlock = failing_unlock
    results = {}
    try:
        with LockManager().transaction(storage, timeout=WAIT):
            pass
        results["success_path"] = "no error (WRONG)"
    except LockCleanupError as exc:
        results["success_path"] = f"LockCleanupError:{[type(f).__name__ for f in exc.failures]}"

    try:
        with LockManager().transaction(storage, timeout=WAIT):
            raise ValueError("primary")
    except ValueError as exc:
        notes = getattr(exc, "__notes__", [])
        results["failure_path"] = f"ValueError:{str(exc)}:notes={len(notes)}:{'unlock' in ' '.join(notes)}"
    except Exception as exc:  # pragma: no cover - reported to parent
        results["failure_path"] = f"WRONG:{type(exc).__name__}"
    finally:
        file_lock._os_unlock = real_unlock
    q.put(results)


def upload_worker(storage, index_path, registry_path, filenames, barrier, q):
    """Construct a service (startup recovery under the lock), then upload files."""
    svc = _service(storage, index_path, registry_path)
    barrier.wait(WAIT)
    out = []
    for name in filenames:
        r = svc.upload(name)
        out.append((name, r.valid, r.action, r.document_id, r.version, r.reason))
    q.put(out)


def update_worker(storage, index_path, registry_path, filename, tag, rounds, barrier, q):
    """Repeatedly rewrite one shared file and upload it (same document identity)."""
    svc = _service(storage, index_path, registry_path)
    barrier.wait(WAIT)
    out = []
    for i in range(rounds):
        Path(storage, filename).write_text(f"content from {tag} round {i} " * 20, encoding="utf-8")
        r = svc.upload(filename)
        out.append((r.valid, r.action, r.version, r.reason))
    q.put(out)


def construct_service_worker(storage, index_path, registry_path, barrier, q):
    """Race startup recovery against another process."""
    barrier.wait(WAIT)
    try:
        _service(storage, index_path, registry_path)
        q.put(("ok", ""))
    except Exception as exc:  # pragma: no cover - reported to parent
        q.put(("error", f"{type(exc).__name__}: {exc}"))


def crash_mid_upload_worker(storage, index_path, registry_path, filename, index_written_evt):
    """Upload that stops after the index is persisted but before the registry commit.

    The registry write blocks forever; the parent terminates this process while
    it holds the lock, leaving a PREPARED journal entry and partial index state.
    """
    from measured_rag.document_registry import DocumentRegistry

    def blocked_add(self, record):
        index_written_evt.set()
        while True:  # parent kills the process here
            time.sleep(1)

    DocumentRegistry.add = blocked_add
    svc = _service(storage, index_path, registry_path)
    svc.upload(filename)


def snapshot_reader_worker(storage, index_path, registry_path, start_evt, stop_evt, q):
    """Take retrieval snapshots while a writer runs; validate each one."""
    from measured_rag.store_accessor import DocumentStoreAccessor

    acc = DocumentStoreAccessor(storage, index_path=index_path, registry_path=registry_path)
    start_evt.wait(WAIT)
    count = 0
    violations: list[str] = []
    while True:
        finished = stop_evt.is_set()
        snap = acc.read_retrieval_snapshot()
        count += 1
        violations.extend(check_snapshot_consistency(snap))
        if finished:
            break
    q.put((count, violations[:10]))


def snapshot_writer_worker(storage, index_path, registry_path, filename, rounds, start_evt, stop_evt, q):
    svc = _service(storage, index_path, registry_path)
    start_evt.set()
    out = []
    for i in range(rounds):
        Path(storage, filename).write_text(f"writer version {i} " * 40, encoding="utf-8")
        r = svc.upload(filename)
        out.append((r.valid, r.action, r.version))
    stop_evt.set()
    q.put(out)


def check_snapshot_consistency(snap) -> list[str]:
    """Registry and index must describe the same committed state."""
    problems = []
    chunk_ids_by_doc: dict[str, set[str]] = {}
    for c in snap.chunks:
        chunk_ids_by_doc.setdefault(c["document_id"], set()).add(c["id"])
        if c["id"] not in snap.embeddings:
            problems.append(f"chunk {c['id']} has no embedding")
    for doc_id, rec in snap.records.items():
        if set(rec.chunk_ids) != chunk_ids_by_doc.get(doc_id, set()):
            problems.append(f"doc {doc_id} v{rec.version}: registry chunk_ids != index chunks")
        if doc_id not in snap.sources:
            problems.append(f"doc {doc_id} has no source metadata")
        for c in snap.chunks:
            if c["document_id"] == doc_id and c["metadata"].get("document_version") != str(rec.version):
                problems.append(f"doc {doc_id}: chunk version {c['metadata'].get('document_version')} != v{rec.version}")
                break
    for doc_id in chunk_ids_by_doc:
        if doc_id not in snap.records:
            problems.append(f"orphan chunks for unregistered doc {doc_id}")
    return problems
