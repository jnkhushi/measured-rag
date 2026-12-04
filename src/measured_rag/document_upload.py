"""Document upload / ingestion service for Phase 2 (M2.3) with P3.1 persistence reliability.

Connects M2.1 document registry, M2.2 file validation, and the existing
ingestion / chunking / embedding / vector-store infrastructure. Adds a
write-ahead journal with before-state snapshots so document upload, update,
and deletion are crash-resilient and recoverable across the registry and
index stores.

All public entry points (startup recovery, upload/update, deletion, explicit
recovery) run inside exactly one transaction of the process-wide
:class:`measured_rag.file_lock.LockManager`, keyed by the canonical lock path
``<storage_root>/document_management.lock`` (process mutex + exclusive OS file
lock, P3.2). Recovery runs at service initialization before normal operations
are permitted and fails closed.

Cross-process consistency (P3.2): at the start of every transaction the
service reloads the persisted index from disk (the registry and journal are
always read from disk) and rolls back any ``prepared`` journal entry left by a
peer process that terminated mid-operation, so it never acts on stale
in-memory state or on top of an unrecovered partial operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.document_registry import (
    DocumentRecord,
    DocumentRegistry,
)
from measured_rag.domain.entities import Document, SourceProvenance
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.file_lock import DEFAULT_LOCK_TIMEOUT, LockManager
from measured_rag.file_lock import LockAcquisitionError as LockAcquisitionError
from measured_rag.file_validation import (
    DEFAULT_MAX_FILE_SIZE,
    validate_file,
)
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.journal import JournalEntry, JournalStore
from measured_rag.security import redact_sensitive_text


@dataclass
class UploadResult:
    valid: bool
    action: str = ""  # "new" | "unchanged" | "updated" | "deleted" | "error"
    document_id: str = ""
    version: int = 0
    content_hash: str = ""
    filename: str = ""
    chunk_count: int = 0
    reason: str = ""


class RecoveryError(ValueError):
    """Raised when journal recovery cannot complete."""


class DocumentUploadService:
    def __init__(
        self,
        storage_root: str | Path,
        index: LocalVectorStore,
        registry: DocumentRegistry,
        max_file_size: int = DEFAULT_MAX_FILE_SIZE,
        lock_timeout: float | None = DEFAULT_LOCK_TIMEOUT,
    ) -> None:
        from measured_rag.deployment import ensure_writable

        # Uploads, updates, deletes and recovery all write document storage.
        ensure_writable("uploading, updating and deleting documents")
        self.storage_root = Path(storage_root)
        self.index = index
        self.registry = registry
        self.max_file_size = max_file_size
        self.lock_timeout = lock_timeout
        self.chunker = FixedSizeChunker()
        self.embedder = HashingEmbedder()
        self.journal = JournalStore(
            self.index.path.parent / (self.index.path.name + ".journal.json")
        )
        self._lock_manager = LockManager()
        self._recovered = False
        self._recover()

    # ------------------------------------------------------------------ recovery

    def _transaction(self):
        return self._lock_manager.transaction(self.storage_root, timeout=self.lock_timeout)

    def _begin_locked(self) -> None:
        """Bring in-memory state up to date with disk; must hold the transaction lock.

        Another process (or another service instance in this process) may have
        committed since this instance last read the index, and a peer that
        terminated mid-operation may have left a ``prepared`` entry. Reload the
        index and roll back any such entry before doing anything else.
        """
        self.index.load()
        self._recover_pending_locked()

    def _recover(self) -> None:
        with self._transaction():
            self._recover_locked()

    def _recover_locked(self) -> None:
        if self._recovered:
            return
        self.index.load()
        self._recover_pending_locked()
        self._recovered = True

    def _recover_pending_locked(self) -> None:
        journal = self.journal.load()
        prepared = [e for e in journal.entries if e.state == "prepared"]
        committed_ids = {e.op_id for e in journal.entries if e.state == "committed"}
        # An op already rolled back is resolved too; rolling it back again
        # would overwrite later committed changes to the same document.
        rolled_back_ids = {e.op_id for e in journal.entries if e.state == "rolled_back"}
        resolved_ids = committed_ids | rolled_back_ids

        for entry in prepared:
            if entry.op_id in resolved_ids:
                continue
            self._rollback_locked(entry)

        terminal_ids = committed_ids
        kept = [e for e in journal.entries if e.state != "rolled_back" or e.op_id not in terminal_ids]
        if len(kept) != len(journal.entries):
            self.journal.replace_entries(kept)

    def _rollback_locked(self, entry: JournalEntry) -> None:
        # Restored verbatim (P3.1) from the last compiled P3.1 module; the
        # P3.2 edit had removed this method while still calling it.
        doc_id = entry.document_id
        previous = entry.previous or {}

        # Restore index state exactly to the before-state snapshot.
        previous_source = previous.get("source")
        previous_chunks = previous.get("chunks", [])
        previous_embeddings = previous.get("embeddings", {})
        if not isinstance(previous_chunks, list):
            previous_chunks = []
        if not isinstance(previous_embeddings, dict):
            previous_embeddings = {}
        self.index.replace_document_state(
            doc_id, previous_source, previous_chunks, previous_embeddings
        )

        previous_record = previous.get("registry")
        previous_record_obj = None
        if previous_record is not None:
            previous_record_obj = DocumentRecord.from_dict(previous_record)
        self.registry.replace_document_state(doc_id, previous_record_obj)

        # Verify restored persisted state before marking ROLLED_BACK.
        restored_chunks = [
            rec for rec in self.index.all_chunks() if rec.get("document_id") == doc_id
        ]
        restored_embeddings = {
            cid: vec
            for cid, vec in self.index._embeddings.items()
            if cid in {c["id"] for c in restored_chunks}
        }
        restored_source = self.index.get_source(doc_id)
        restored_registry = self.registry.get(doc_id)

        expected_chunk_ids = {c["id"] for c in previous_chunks}
        restored_chunk_ids = {c.get("id") for c in restored_chunks}
        if restored_chunk_ids != expected_chunk_ids:
            raise RecoveryError(
                f"chunk id mismatch during recovery for {doc_id}: expected "
                f"{sorted(expected_chunk_ids)}, got {sorted(restored_chunk_ids)}"
            )
        for rec in restored_chunks:
            cid = rec.get("id")
            if cid in previous_embeddings and cid not in restored_embeddings:
                raise RecoveryError(
                    f"missing embedding for chunk {cid} during recovery of {doc_id}"
                )

        if previous_source is None and restored_source is not None:
            raise RecoveryError(f"stale source metadata for {doc_id} after rollback")
        if previous_source is not None:
            if restored_source is None or restored_source.get("metadata") != previous_source.get(
                "metadata"
            ):
                raise RecoveryError(f"source metadata mismatch during recovery for {doc_id}")

        if previous_record is None and restored_registry is not None:
            raise RecoveryError(f"stale registry record for {doc_id} after rollback")
        if previous_record is not None and restored_registry is None:
            raise RecoveryError(f"missing registry record for {doc_id} after rollback")

        entry.state = "rolled_back"
        self.journal.append(entry)

    # ------------------------------------------------------------------ helpers

    def _snapshot_document(self, document_id: str) -> dict[str, Any]:
        registry_record = self.registry.get(document_id)
        source = self.index.get_source(document_id)
        chunks = [
            rec for rec in self.index.all_chunks() if rec.get("document_id") == document_id
        ]
        embeddings = {}
        for c in chunks:
            cid = c.get("id")
            if cid is None:
                continue
            vec = self.index._embeddings.get(cid)
            if vec is not None:
                embeddings[cid] = vec
        return {
            "registry": registry_record.to_dict() if registry_record else None,
            "source": source,
            "chunks": chunks,
            "embeddings": embeddings,
        }

    def _snapshot_for_new_document(self) -> dict[str, Any]:
        return {
            "registry": None,
            "source": None,
            "chunks": [],
            "embeddings": {},
        }

    def _persist_index(
        self, document: Document, chunks: list[Any], embeddings: list[Any], version: int
    ) -> None:
        # M2: an update replaces the document's chunks. Chunk ids are
        # positional ("<doc>::chunk-<i>"), so upserting alone left the old
        # version's higher-numbered chunks indexed when a document shrank.
        # Remove every chunk of this document first. Callers run this only
        # after the PREPARED journal entry (holding the full before-state) is
        # written, so a failure at any later step is rolled back exactly by
        # recovery. Other documents' chunks are untouched (filtered by id).
        self.index.remove_document_chunks(document.id)
        self.index.upsert_document(document)
        # As compiled in the last P3.1 module; the P3.2 edit referenced an
        # undefined name ``content`` here (NameError on every upload).
        content_hash = DocumentRecord.compute_content_hash(document.content.encode("utf-8"))
        for chunk, emb in zip(chunks, embeddings, strict=True):
            chunk.metadata = {
                **chunk.metadata,
                "document_id": document.id,
                "document_version": str(version),
                "content_hash": content_hash,
                "source_filename": document.metadata.get("filename", ""),
            }
            self.index.upsert_chunk(chunk, emb, document=document)

    # ------------------------------------------------------------------ public API

    def upload(self, candidate_file: str | Path, source_metadata: dict[str, Any] | None = None) -> UploadResult:
        source_metadata = dict(source_metadata or {})
        try:
            return self._upload(candidate_file, source_metadata)
        except Exception as exc:  # pragma: no cover - defensive boundary
            safe_reason = redact_sensitive_text(str(exc))
            return UploadResult(valid=False, action="error", reason=safe_reason)

    def _upload(self, candidate_file: str | Path, source_metadata: dict[str, Any]) -> UploadResult:
        # If lock cleanup fails after a successful operation, the transaction
        # raises LockCleanupError and ``upload`` reports failure, never success.
        with self._transaction():
            self._begin_locked()
            return self._upload_locked(candidate_file, source_metadata)

    def _upload_locked(
        self, candidate_file: str | Path, source_metadata: dict[str, Any]
    ) -> UploadResult:
        if isinstance(candidate_file, str) and ("/" in candidate_file or "\\" in candidate_file):
            return UploadResult(valid=False, action="error", reason="path not allowed; use filename only")

        result = validate_file(self.storage_root, candidate_file, max_size=self.max_file_size)
        if not result.valid:
            return UploadResult(valid=False, action="error", reason=result.reason)

        resolved = self.storage_root / result.filename
        content = resolved.read_bytes()
        content_hash = DocumentRecord.compute_content_hash(content)

        # Document identity matching policy:
        #   1. Content hash governs duplicate detection: identical content
        #      means unchanged, regardless of filename.
        #   2. Same filename, different content -> update the existing identity.
        #   3. New filename, new content -> new document identity.
        #
        # Two different document identities with identical content are treated
        # as duplicates of the first registered identity (rule 1 applies).

        existing_by_hash: list[DocumentRecord] = []
        for record in self.registry.all_records():
            if record.content_hash == content_hash:
                existing_by_hash.append(record)

        if existing_by_hash:
            record = existing_by_hash[0]
            return UploadResult(
                valid=True,
                action="unchanged",
                document_id=record.document_id,
                version=record.version,
                content_hash=record.content_hash,
                filename=record.filename,
                chunk_count=len(record.chunk_ids),
            )

        record_by_filename: DocumentRecord | None = None
        for record in self.registry.all_records():
            if record.filename == result.filename:
                record_by_filename = record
                break

        is_update = record_by_filename is not None
        old_doc_id = record_by_filename.document_id if is_update else None
        doc_id = old_doc_id if is_update else DocumentRecord.generate_id()
        new_version = (record_by_filename.version + 1) if is_update else 1

        text = content.decode("utf-8", errors="replace")

        document = Document(
            id=doc_id,
            content=text,
            metadata={"filename": result.filename, **source_metadata},
            provenance=SourceProvenance(
                source_url=source_metadata.get("source_url", ""),
                title=source_metadata.get("title", result.filename),
                publication_date=str(source_metadata.get("publication_date")) if source_metadata.get("publication_date") else None,
                version=str(source_metadata.get("version")) if source_metadata.get("version") else None,
                license_or_terms=source_metadata.get("license_or_terms"),
            ),
        )

        chunks = self.chunker.chunk(document)
        embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])

        previous = (
            self._snapshot_document(old_doc_id) if is_update else self._snapshot_for_new_document()
        )
        entry = JournalEntry(
            op_id=DocumentRecord.generate_id(),
            op_type="update" if is_update else "upload",
            document_id=doc_id,
            state="prepared",
            timestamp=datetime.now(UTC).isoformat(),
            previous=previous,
        )
        self.journal.append(entry)

        try:
            self._persist_index(document, chunks, embeddings, new_version)
            new_record = DocumentRecord(
                document_id=doc_id,
                content_hash=content_hash,
                filename=result.filename,
                file_type=Path(result.filename).suffix.lower(),
                file_size=len(content),
                version=new_version,
                status="indexed",
                source_metadata=source_metadata,
                chunk_ids=[c.id for c in chunks],
            )
            if is_update:
                self.registry.replace_document_state(doc_id, new_record)
            else:
                self.registry.add(new_record)
        except Exception:
            # Leave journal PREPARED; recovery will roll back to previous state.
            raise

        entry.state = "committed"
        self.journal.append(entry)

        return UploadResult(
            valid=True,
            action="updated" if is_update else "new",
            document_id=doc_id,
            version=new_version,
            content_hash=content_hash,
            filename=result.filename,
            chunk_count=len(chunks),
        )

    def delete_document(self, document_id: str) -> UploadResult:
        """Delete a document by stable document ID.

        Removes indexed chunks, document-level metadata, and the registry
        record through a journaled transaction. Repeated deletion of an
        already-missing document reports failure rather than false success.
        """
        with self._transaction():
            self._begin_locked()
            return self._delete_document_locked(document_id)

    def _delete_document_locked(self, document_id: str) -> UploadResult:
        existing = self.registry.get(document_id)
        if existing is None:
            return UploadResult(
                valid=False,
                action="error",
                document_id=document_id,
                reason="document not found",
            )

        previous = self._snapshot_document(document_id)
        entry = JournalEntry(
            op_id=DocumentRecord.generate_id(),
            op_type="delete",
            document_id=document_id,
            state="prepared",
            timestamp=datetime.now(UTC).isoformat(),
            previous=previous,
        )
        self.journal.append(entry)

        try:
            self.index.replace_document_state(document_id, None, [], {})
            self.registry.replace_document_state(document_id, None)
        except Exception:
            # Leave journal PREPARED; recovery will restore the previous state.
            raise

        entry.state = "committed"
        self.journal.append(entry)

        return UploadResult(
            valid=True,
            action="deleted",
            document_id=document_id,
            version=existing.version,
            content_hash=existing.content_hash,
            filename=existing.filename,
            chunk_count=len(existing.chunk_ids),
            reason="document and chunks removed",
        )

    def recover(self) -> None:
        """Public recovery entry point. Idempotent; fails closed on error.

        Always rescans the journal (under the transaction lock) so entries left
        by a peer process that terminated after this instance started are
        recovered too.
        """
        with self._transaction():
            self._begin_locked()
            self._recovered = True

