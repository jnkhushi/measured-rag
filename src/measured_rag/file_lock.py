"""Process-wide document-management lock manager (Phase 3, P3.2).

Implements the approved design in ``docs/PHASE_3_P3_2_CONCURRENCY_DESIGN.md``:

* One process-wide registry of lock entries keyed by the canonical lock-file
  path ``<storage_root>/document_management.lock``. Every :class:`LockManager`
  instance shares that registry, so all services and accessors in a process
  that target the same storage root share one transaction mutex.
* Acquisition order: manager lock (briefly, only to look up the entry) ->
  process-wide transaction mutex -> open lock file -> exclusive OS lock.
* Release order: OS unlock -> file-handle close (attempted even if unlock
  failed) -> release process-wide mutex (always, after both attempts).
* No OS lock handle is retained between transactions.
* Reads and writes both use the same exclusive lock.
* Fail closed: any acquisition failure raises :class:`LockAcquisitionError`
  before the protected operation runs.
* Cleanup failures are never silently ignored. If the protected operation
  succeeded but cleanup failed, :class:`LockCleanupError` is raised (the
  transaction is reported as failed). If the operation itself raised, that
  exception stays primary and redacted cleanup diagnostics are attached as
  exception notes and logged.

Platform mechanism (selected explicitly with ``os.name``):

* Windows (``os.name == "nt"``): :func:`msvcrt.locking` with ``LK_NBLCK`` on
  byte 0 of the lock file.
* POSIX: :func:`fcntl.flock` with ``LOCK_EX | LOCK_NB``.

Both are OS-level locks scoped to the open handle; the OS drops them when the
handle is closed or the process exits, so a crashed process leaves no stale
lock (the lock *file* may remain on disk, which is harmless). Local
filesystems only; network filesystems are out of scope.
"""

from __future__ import annotations

import errno
import logging
import math
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

LOCK_FILE_NAME = "document_management.lock"
DEFAULT_LOCK_TIMEOUT = 30.0
_POLL_INTERVAL = 0.05

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    import msvcrt
else:
    import fcntl

_logger = logging.getLogger(__name__)

# errno values meaning "another holder has the lock" (retryable until deadline).
_CONTENTION_ERRNOS = frozenset(
    {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLK", errno.EAGAIN)}
)


class LockAcquisitionError(TimeoutError):
    """The transaction lock could not be acquired; the operation did not run."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LockCleanupError(RuntimeError):
    """The protected operation completed but lock cleanup failed.

    The transaction must be treated as failed. ``failures`` holds the
    underlying exceptions in the order the cleanup steps were attempted.
    """

    def __init__(self, message: str, failures: list[BaseException]) -> None:
        super().__init__(message)
        self.message = message
        self.failures = list(failures)


@dataclass
class _LockEntry:
    """Per-storage-root entry. Holds no OS handle between transactions."""

    path: Path
    mutex: threading.Lock = field(default_factory=threading.Lock)


# Process-wide state shared by every LockManager instance.
_MANAGER_LOCK = threading.Lock()
_ENTRIES: dict[str, _LockEntry] = {}


def canonical_lock_path(storage_root: str | Path) -> Path:
    """Return the canonical absolute lock-file path for *storage_root*."""
    joined = os.path.join(os.fspath(storage_root), LOCK_FILE_NAME)
    return Path(os.path.abspath(os.path.realpath(joined)))


def _validate_timeout(timeout: float | None) -> float | None:
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("lock timeout must be a number or None")
    if not math.isfinite(float(timeout)) or timeout < 0:
        raise ValueError("lock timeout must be a finite, non-negative number")
    return float(timeout)


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _describe(exc: BaseException) -> str:
    """Redacted one-line description: exception type and errno/strerror only.

    ``str(OSError)`` can embed file paths, so it is deliberately not used.
    """
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}(errno={exc.errno}, {exc.strerror or 'no detail'})"
    return type(exc).__name__


# ---------------------------------------------------------------- OS primitives
# Kept as module-level functions so tests can inject failures deterministically.


def _os_open(path: Path) -> int:
    from measured_rag.deployment import ensure_writable

    # Taking the lock creates the lock file: a write to document storage.
    ensure_writable("document storage")
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o644)


def _os_try_lock(fd: int) -> None:
    """Attempt a non-blocking exclusive lock; raise OSError on contention/failure."""
    if _IS_WINDOWS:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _os_unlock(fd: int) -> None:
    if _IS_WINDOWS:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _os_close(fd: int) -> None:
    os.close(fd)


def _is_contention(exc: OSError) -> bool:
    return isinstance(exc, BlockingIOError) or exc.errno in _CONTENTION_ERRNOS


class LockManager:
    """Process-wide manager for per-storage-root transaction locks.

    Instances are cheap and stateless: all lock entries live in a module-level
    registry, so ``LockManager()`` objects created by different services or
    accessors in the same process share the same entries.
    """

    def _get_entry(self, storage_root: str | Path) -> _LockEntry:
        path = canonical_lock_path(storage_root)
        key = os.path.normcase(str(path))
        # Manager lock is held only for the lookup, never while waiting.
        with _MANAGER_LOCK:
            entry = _ENTRIES.get(key)
            if entry is None:
                entry = _LockEntry(path=path)
                _ENTRIES[key] = entry
            return entry

    def lock_path(self, storage_root: str | Path) -> Path:
        return canonical_lock_path(storage_root)

    @contextmanager
    def transaction(
        self, storage_root: str | Path, timeout: float | None = DEFAULT_LOCK_TIMEOUT
    ) -> Iterator[_LockEntry]:
        """Hold the process mutex and the exclusive OS lock for one operation.

        ``timeout`` bounds the total wait for both locks (``0`` = try once,
        ``None`` = wait indefinitely). Raises :class:`LockAcquisitionError`
        without running the body if either lock cannot be acquired.
        """
        timeout = _validate_timeout(timeout)
        entry = self._get_entry(storage_root)
        name = entry.path.name
        deadline = None if timeout is None else time.monotonic() + timeout

        acquired = (
            entry.mutex.acquire() if timeout is None else entry.mutex.acquire(timeout=timeout)
        )
        if not acquired:
            raise LockAcquisitionError(
                f"timed out waiting for in-process transaction mutex ({name})"
            )
        try:
            fd = self._open_and_lock(name, entry.path, deadline)
            body_exc: BaseException | None = None
            try:
                yield entry
            except BaseException as exc:
                body_exc = exc
                raise
            finally:
                failures = self._release_fd(fd)
                if failures:
                    detail = "; ".join(f"{step}: {_describe(e)}" for step, e in failures)
                    if body_exc is not None:
                        note = f"lock cleanup also failed for {name}: {detail}"
                        body_exc.add_note(note)
                        _logger.warning(note)
                    else:
                        _logger.error("lock cleanup failed for %s: %s", name, detail)
                        errors = [e for _, e in failures]
                        raise LockCleanupError(
                            f"operation completed but lock cleanup failed ({name}): {detail}",
                            errors,
                        ) from errors[0]
        finally:
            entry.mutex.release()

    # ----------------------------------------------------------- internals

    def _open_and_lock(self, name: str, path: Path, deadline: float | None) -> int:
        try:
            fd = _os_open(path)
        except OSError as exc:
            raise LockAcquisitionError(
                f"cannot open lock file {name}: {_describe(exc)}"
            ) from exc

        try:
            while True:
                try:
                    _os_try_lock(fd)
                    return fd
                except OSError as exc:
                    if not _is_contention(exc):
                        raise LockAcquisitionError(
                            f"cannot acquire OS lock on {name}: {_describe(exc)}"
                        ) from exc
                    remaining = _remaining(deadline)
                    if remaining is not None and remaining <= 0:
                        raise LockAcquisitionError(
                            f"timed out waiting for OS lock on {name}"
                        ) from exc
                    time.sleep(_POLL_INTERVAL if remaining is None else min(_POLL_INTERVAL, remaining))
        except BaseException as exc:
            # Acquisition failed: the handle must still be closed. A close
            # failure here is attached to (not substituted for) the error.
            try:
                _os_close(fd)
            except OSError as close_exc:
                exc.add_note(f"lock file close after failed acquisition also failed: {_describe(close_exc)}")
                _logger.warning("lock file close failed for %s: %s", name, _describe(close_exc))
            raise

    @staticmethod
    def _release_fd(fd: int) -> list[tuple[str, BaseException]]:
        """Unlock then close; both are always attempted. Returns failures in order."""
        failures: list[tuple[str, BaseException]] = []
        try:
            _os_unlock(fd)
        except OSError as exc:
            failures.append(("unlock", exc))
        try:
            _os_close(fd)
        except OSError as exc:
            failures.append(("close", exc))
        return failures
