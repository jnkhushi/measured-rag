"""Versioned write-ahead journal for Phase 2 persistence reliability (P3.1).

Owned by :class:`measured_rag.document_upload.DocumentUploadService`. Lives beside
the index (``<index_path>.journal.json``) and records intended document
operations with before-state snapshots so a crash between index persistence
and registry persistence can be recovered idempotently.

Only durable states ``prepared``, ``committed``, and ``rolled_back`` may be
persisted. Transient execution states (``APPLYING_INDEX``,
``APPLYING_REGISTRY``, ``RECOVERING``) remain in memory.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

JOURNAL_SCHEMA_VERSION = 1

VALID_STATES = {"prepared", "committed", "rolled_back"}
VALID_OP_TYPES = {"upload", "update", "delete"}


class JournalError(ValueError):
    """Base error for journal operations."""


@dataclass
class JournalEntry:
    op_id: str
    op_type: str
    document_id: str
    state: str
    timestamp: str
    previous: dict[str, Any]

    def __post_init__(self) -> None:
        if self.op_type not in VALID_OP_TYPES:
            raise JournalError(f"invalid op_type: {self.op_type!r}")
        if self.state not in VALID_STATES:
            raise JournalError(f"invalid state: {self.state!r}")
        if not self.document_id:
            raise JournalError("document_id is required")
        if not self.timestamp:
            self.timestamp = datetime.now(UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JournalEntry:
        if not isinstance(data, dict):
            raise JournalError("journal entry must be an object")
        required = {"op_id", "op_type", "document_id", "state", "timestamp", "previous"}
        missing = required - set(data.keys())
        if missing:
            raise JournalError(f"journal entry missing fields: {sorted(missing)}")
        return cls(
            op_id=str(data["op_id"]),
            op_type=str(data["op_type"]),
            document_id=str(data["document_id"]),
            state=str(data["state"]),
            timestamp=str(data["timestamp"]),
            previous=data["previous"],
        )


@dataclass
class Journal:
    schema_version: int = JOURNAL_SCHEMA_VERSION
    entries: list[JournalEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Journal:
        if not isinstance(data, dict):
            raise JournalError("journal must be an object")
        if data.get("schema_version") != JOURNAL_SCHEMA_VERSION:
            raise JournalError(
                f"unsupported journal schema version: {data.get('schema_version')!r}"
            )
        entries_raw = data.get("entries", [])
        if not isinstance(entries_raw, list):
            raise JournalError("journal entries must be a list")
        entries = [JournalEntry.from_dict(e) for e in entries_raw]
        return cls(schema_version=data["schema_version"], entries=entries)


def _atomic_json_write(path: Path, state: dict[str, Any]) -> None:
    from measured_rag.deployment import ensure_writable

    ensure_writable("writing the document journal")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(state, f, sort_keys=True, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


class JournalStore:
    """Persistent, versioned write-ahead journal."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> Journal:
        if not self.path.exists():
            return Journal()
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise JournalError(f"failed to read journal: {exc}") from exc
        if raw.strip() == "":
            raise JournalError("journal file is empty")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise JournalError(f"malformed journal JSON: {exc.msg}") from exc
        return Journal.from_dict(data)

    def save(self, journal: Journal) -> None:
        _atomic_json_write(self.path, journal.to_dict())

    def entry(self, op_id: str) -> JournalEntry | None:
        return self.load().entries_by_id().get(op_id)

    def entries_by_id(self) -> dict[str, JournalEntry]:
        journal = self.load()
        return {e.op_id: e for e in journal.entries}

    def append(self, entry: JournalEntry) -> None:
        journal = self.load()
        journal.entries.append(entry)
        self.save(journal)

    def replace_entries(self, entries: list[JournalEntry]) -> None:
        journal = Journal(schema_version=JOURNAL_SCHEMA_VERSION, entries=entries)
        self.save(journal)
