"""Persistent JSON-backed document registry for Phase 2 (M2.1).

Local-first, stdlib-only. Registry stores document identity metadata, not content.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REGISTRY_SCHEMA_VERSION = 1


class DocumentRegistryError(ValueError):
    """Base error for document registry operations."""


@dataclass
class DocumentRecord:
    document_id: str
    content_hash: str
    filename: str
    file_type: str
    file_size: int | None = None
    created_at: str = ""
    updated_at: str = ""
    version: int = 1
    status: str = "uploaded"
    source_metadata: dict[str, Any] = field(default_factory=dict)
    chunk_ids: list[str] = field(default_factory=list)
    index_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.document_id:
            raise DocumentRegistryError("document_id is required")
        if not self.content_hash:
            raise DocumentRegistryError("content_hash is required")
        if not self.filename:
            raise DocumentRegistryError("filename is required")
        if self.version < 1:
            raise DocumentRegistryError("version must be >= 1")
        if not self.created_at:
            self.created_at = datetime.now(UTC).isoformat()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        if not isinstance(data, dict):
            raise DocumentRegistryError("record must be a dict")
        required = {"document_id", "content_hash", "filename", "file_type"}
        missing = required - set(data.keys())
        if missing:
            raise DocumentRegistryError(f"missing fields: {sorted(missing)}")
        return cls(
            document_id=str(data["document_id"]),
            content_hash=str(data["content_hash"]),
            filename=str(data["filename"]),
            file_type=str(data["file_type"]),
            file_size=data.get("file_size"),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            version=int(data.get("version", 1)),
            status=str(data.get("status", "uploaded")),
            source_metadata=dict(data.get("source_metadata", {})),
            chunk_ids=list(data.get("chunk_ids", [])),
            index_fingerprint=data.get("index_fingerprint"),
        )

    @staticmethod
    def generate_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def compute_content_hash(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()


class DocumentRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _empty_state(self) -> dict[str, Any]:
        return {"schema_version": REGISTRY_SCHEMA_VERSION, "documents": {}}

    def load(self) -> dict[str, DocumentRecord]:
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise DocumentRegistryError(f"corrupted registry: {exc}") from exc
        if not isinstance(data, dict):
            raise DocumentRegistryError("registry must be a JSON object")
        if data.get("schema_version") != REGISTRY_SCHEMA_VERSION:
            raise DocumentRegistryError(
                f"unsupported schema version: {data.get('schema_version')}"
            )
        docs = data.get("documents", {})
        if not isinstance(docs, dict):
            raise DocumentRegistryError("documents must be a JSON object")
        result: dict[str, DocumentRecord] = {}
        for doc_id, record_data in docs.items():
            record = DocumentRecord.from_dict(record_data)
            if record.document_id != doc_id:
                raise DocumentRegistryError(
                    f"document_id mismatch: key={doc_id}, record={record.document_id}"
                )
            result[doc_id] = record
        return result

    def save(self, documents: dict[str, DocumentRecord]) -> None:
        state = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "documents": {k: v.to_dict() for k, v in documents.items()},
        }
        from measured_rag.deployment import ensure_writable

        ensure_writable("writing the document registry")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                json.dump(state, f, sort_keys=True, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    def get(self, document_id: str) -> DocumentRecord | None:
        docs = self.load()
        return docs.get(document_id)

    def add(self, record: DocumentRecord) -> None:
        docs = self.load()
        if record.document_id in docs:
            raise DocumentRegistryError(
                f"document already exists: {record.document_id}"
            )
        docs[record.document_id] = record
        self.save(docs)

    def update(self, record: DocumentRecord) -> None:
        docs = self.load()
        if record.document_id not in docs:
            raise DocumentRegistryError(
                f"document not found: {record.document_id}"
            )
        docs[record.document_id] = record
        self.save(docs)

    def all_records(self) -> list[DocumentRecord]:
        return list(self.load().values())

    def remove(self, document_id: str) -> DocumentRecord:
        """Remove a document record from the registry.

        Returns the removed record. Raises if the document does not exist.
        """
        docs = self.load()
        if document_id not in docs:
            raise DocumentRegistryError(f"document not found: {document_id}")
        removed = docs.pop(document_id)
        self.save(docs)
        return removed

    def replace_document_state(self, document_id: str, previous_record_or_None: DocumentRecord | None) -> None:
        """Replace the target document's registry record exactly.

        If ``previous_record_or_none`` is provided, restores that exact record
        whether the current record exists or is absent. If it is ``None``,
        ensures the target record is absent. Preserves unrelated records,
        preserves exact previous fields and version, and performs no
        version-increment or other business-logic side effects.
        """
        docs = self.load()
        if previous_record_or_None is None:
            docs.pop(document_id, None)
        else:
            docs[document_id] = previous_record_or_None
        self.save(docs)
