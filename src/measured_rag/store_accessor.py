"""Coordinated read accessor for managed document state (Phase 3, P3.2).

Every public read runs inside exactly one
:meth:`measured_rag.file_lock.LockManager.transaction` for the storage root
(process-wide mutex + exclusive OS file lock), the same lock used by
:class:`measured_rag.document_upload.DocumentUploadService`. Inside that single
transaction the accessor loads fresh registry and index state from disk,
copies what it returns, and releases the lock. Results are detached: mutating
them never affects persisted or live state, and they reflect one committed
point in time.

The accessor never constructs a ``DocumentUploadService``, never runs
recovery and never mutates state. There is no nested lock acquisition: the
mutex is not re-entrant, so a public method must never call another public
method.

Paths: ``DocumentUploadService`` receives its index and registry objects from
the caller (the Streamlit app uses the configured index path and
``<repo>/data/document_registry.json`` with storage root ``<repo>/data``), so
no path can be derived from the storage root alone. The accessor therefore
takes ``index_path`` and ``registry_path`` explicitly; callers must pass the
same paths and storage root the service uses.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from measured_rag.document_registry import DocumentRecord, DocumentRegistry
from measured_rag.file_lock import DEFAULT_LOCK_TIMEOUT, LockManager
from measured_rag.indexing.local_store import LocalVectorStore, LocalVectorStoreError


class DetachedIndexSnapshot(LocalVectorStore):
    """Read-only, fully loaded copy of the index captured under one lock.

    ``LocalVectorStore`` holds the whole index in memory after loading, so an
    instance loaded inside the transaction is a complete detached snapshot,
    including embedding model/dimension metadata that existing retrieval,
    evidence assembly and benchmarking code read. It is never written back:
    ``save`` and ``load`` raise once construction finishes.
    """

    def __init__(self, path: str | Path) -> None:
        self._detached = False
        super().__init__(path)
        self._detached = True

    def save(self) -> None:
        if getattr(self, "_detached", False):
            raise LocalVectorStoreError("detached index snapshot is read-only")
        super().save()

    def load(self) -> None:
        if getattr(self, "_detached", False):
            raise LocalVectorStoreError("detached index snapshot cannot be reloaded")
        super().load()


@dataclass(frozen=True)
class DocumentSnapshot:
    """Detached registry records (by document ID) and index chunks (sorted by ID)."""

    records: dict[str, DocumentRecord]
    chunks: list[dict[str, Any]]


@dataclass(frozen=True)
class RetrievalSnapshot:
    """Detached copy of everything retrieval needs, captured under one lock."""

    records: dict[str, DocumentRecord]
    chunks: list[dict[str, Any]]
    embeddings: dict[str, list[float]]
    sources: dict[str, dict[str, Any]]


class DocumentStoreAccessor:
    """Read-only accessor serialized with writers by the shared lock manager."""

    def __init__(
        self,
        storage_root: str | Path,
        *,
        index_path: str | Path,
        registry_path: str | Path,
        lock_timeout: float | None = DEFAULT_LOCK_TIMEOUT,
    ) -> None:
        self.storage_root = Path(storage_root)
        self.index_path = Path(index_path)
        self.registry_path = Path(registry_path)
        self.lock_timeout = lock_timeout
        self._lock_manager = LockManager()

    # ------------------------------------------------------------ internals

    def _transaction(self):
        return self._lock_manager.transaction(self.storage_root, timeout=self.lock_timeout)

    def _open_index(self) -> LocalVectorStore:
        # Constructed inside the transaction so it loads committed state.
        return LocalVectorStore(self.index_path)

    def _open_registry(self) -> DocumentRegistry:
        return DocumentRegistry(self.registry_path)

    @staticmethod
    def _records_by_id(registry: DocumentRegistry) -> dict[str, DocumentRecord]:
        # DocumentRegistry.load() parses the file into new objects on every
        # call; deepcopy additionally guards against future caching.
        return copy.deepcopy(registry.load())

    # ------------------------------------------------------------ public API

    def read_document_management_snapshot(self) -> DocumentSnapshot:
        """Registry records and index chunks from one locked point in time."""
        with self._transaction():
            records = self._records_by_id(self._open_registry())
            chunks = self._open_index().all_chunks()
        return DocumentSnapshot(records=records, chunks=chunks)

    def read_retrieval_snapshot(self) -> RetrievalSnapshot:
        """Records, chunks, embeddings and sources from one locked point in time."""
        with self._transaction():
            records = self._records_by_id(self._open_registry())
            chunks_by_id, embeddings, sources = self._open_index().snapshot_all()
        chunks = [chunks_by_id[cid] for cid in sorted(chunks_by_id)]
        return RetrievalSnapshot(
            records=records, chunks=chunks, embeddings=embeddings, sources=sources
        )

    def read_index_store(self) -> DetachedIndexSnapshot:
        """Whole index (chunks, embeddings, sources, metadata) as a read-only copy.

        For callers that run existing retrieval/benchmark code expecting a
        store object: the copy is loaded inside one transaction, and all
        retrieval then runs against it after the lock is released.
        """
        with self._transaction():
            return DetachedIndexSnapshot(self.index_path)

    def read_index_chunks(self) -> list[dict[str, Any]]:
        with self._transaction():
            return self._open_index().all_chunks()

    def read_source(self, document_id: str) -> dict[str, Any] | None:
        with self._transaction():
            return self._open_index().get_source(document_id)

    def read_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self._transaction():
            return self._open_index().get_chunk(chunk_id)

    def read_registry_record(self, document_id: str) -> DocumentRecord | None:
        with self._transaction():
            record = self._open_registry().get(document_id)
            return copy.deepcopy(record)
