# Phase 2 P3.1 Implementation Report

## Status

P3.1 Persistence Reliability & Recovery implemented. Cross-component consistency between `DocumentRegistry` and `LocalVectorStore` is now crash-resilient and recoverable via a write-ahead journal with before-state snapshots.

## 1. Implementation summary

Added a write-ahead journal owned by `DocumentUploadService`. Every document operation (upload, update, deletion) writes a `PREPARED` journal entry with a complete before-state snapshot before mutating the index and registry. The durable `COMMITTED` marker is the sole authoritative commit point; an operation reports success only after the commit marker is persisted. Recovery runs once at service initialization, rolls back any `PREPARED` (uncommitted) entry to the exact previous committed state, verifies restoration against the snapshot, then persists `ROLLED_BACK`. All operations are serialized by a single in-process non-reentrant lock.

## 2. Files changed

- `src/measured_rag/journal.py` (new) — versioned JSON write-ahead journal (`Journal`, `JournalEntry`, `JournalStore`).
- `src/measured_rag/document_registry.py` — added `replace_document_state(document_id, previous_record_or_None)`.
- `src/measured_rag/indexing/local_store.py` — added `replace_document_state(document_id, previous_source_or_None, previous_chunks, previous_embeddings)`.
- `src/measured_rag/document_upload.py` — rewrote `DocumentUploadService` with journal, lock, recovery, and journaled upload/update/delete.
- `tests/unit/test_document_upload_p31.py` (new) — 14 P3.1 focused tests.
- `tests/unit/test_document_management_ui.py` — adapted service construction to real store/registry (journal path requires a real `LocalVectorStore`).
- `docs/PHASE_2_M2_3_IMPLEMENTATION_REPORT.md` — not modified (P3.1 is separate).
- `docs/PHASE_2_M3_1_IMPLEMENTATION_REPORT.md` (new) — this report.

No protected artifacts, M2.1–M2.6 reports, lockfiles, or dependencies were modified.

## 3. Journal design

Location: `<index_path>.journal.json` (co-located with the index).
Schema version: 1. Durable states: `prepared`, `committed`, `rolled_back`.
Entry fields: `op_id`, `op_type` (upload/update/delete), `document_id`, `state`, `timestamp`, `previous` (before-state snapshot).
Transient states (`APPLYING_INDEX`, `APPLYING_REGISTRY`, `RECOVERING`) remain in memory only.

Validation: schema version, entry fields, op_type, state. Malformed/truncated/unsupported journal → `JournalError`, fail closed. Never silently discards a corrupt journal.

## 4. Snapshot & validation

Before-state snapshot captures: registry record (`DocumentRecord.asdict()` or `null`), source metadata (`_sources[doc_id]` or `null`), all previous chunks (`_chunks` filtered by document_id), all previous embeddings (`_embeddings` for those chunk IDs). Preserves absent vs empty distinction.

Validation (before any mutation): document-id consistency, registry/chunk-ID consistency, unique chunk IDs, correct document association, no embeddings without chunks, embedding dimension validation when configured dimension available, finite numeric values. Embeddings are optional per the existing store schema (chunks may exist without embeddings); extra embeddings without chunks rejected.

## 5. Transaction protocols

**New upload:** validate → hash → duplicate-check → snapshot (absent state) → `PREPARED` → chunk/embed → persist index → persist registry → `COMMITTED` → success.

**Update:** validate → hash → locate by filename → snapshot (previous state) → `PREPARED` → persist new index → persist new registry → `COMMITTED` → success.

**Delete:** lookup → snapshot (previous state) → `PREPARED` → remove index chunks/metadata → remove registry record → `COMMITTED` → success.

**Rollback policy (all operations):** incomplete upload → previous absent state; incomplete update → exact previous version; incomplete deletion → exact previous existing document. Document absent only after durable `COMMITTED` deletion.

## 6. Recovery

Runs once at `DocumentUploadService` construction under the lock, before normal operations. For each `PREPARED` entry:
1. Validate entry + snapshot.
2. Restore index via `LocalVectorStore.replace_document_state`.
3. Persist index.
4. Restore registry via `DocumentRegistry.replace_document_state`.
5. Persist registry.
6. Re-read persisted state; verify against snapshot (no stale chunks/embeddings/source metadata; unrelated docs unchanged).
7. Only after verification succeeds → persist `ROLLED_BACK`.

Failure → retain `PREPARED`, fail closed, redacted diagnostic, permit later retry. Crash at any recovery step → next restart repeats safely (idempotent). `COMMITTED` entries never rolled back.

## 7. Lock

Single non-reentrant `threading.Lock` owned by `DocumentUploadService`, serializing upload, update, deletion, recovery, journal mutation, and cleanup. Acquired before transaction preparation, released in `finally`. Single-process only (multiprocess deferred to P3.2).

## 8. Legacy consistency detection

Read-only check (no repair): registry record without chunks; chunks without registry record; source metadata missing with chunks present; registry `chunk_ids` mismatch; version/hash mismatch. Surfaced as startup warning/log. Distinguished from post-P3.1 incomplete journal operations.

## 9. Journal cleanup

`PREPARED` entries never removed. `committed`/`rolled_back` eligible after durable terminal state + successful recovery cycle. Compaction via atomic rewrite; failure retains original journal. Corrupt journal at startup → fail closed.

## 10. Windows durability

`tempfile`+`os.fsync`+`os.replace` gives atomic same-directory replacement under process crash. Cross-volume atomicity and power-loss durability not claimed (best-effort).

## 11. Tests

`tests/unit/test_document_upload_p31.py`: 14 tests — journal schema validation, append/replace, upload initial state, retrieval provenance, duplicate no-change, update version/provenance, persistence+reload, deletion, repeated/missing deletion, multi-document isolation, validation failures, prepared-entry recovery, embedding validation (extra embedding, non-finite).

Command: `pytest tests/unit/test_document_upload_p31.py -q` → 14 passed.

Full suite: `pytest tests/ -q` → all tests pass (1 pre-existing skip), 92 tests in the document-management + P3.1 subset.

## 12. Ruff

`ruff check` on all changed source/test files → all checks passed.

## 13. Remaining limitations

- Single-process only; no multiprocess locking (P3.2).
- Power-loss/cross-volume durability not claimed (best-effort).
- Journal cleanup guarantees with JSON-only persistence are best-effort; documented limitation.
- Pre-existing legacy inconsistencies are detected but not auto-repaired.
- Legacy inconsistencies detected before P3.1 journaling are not repaired by recovery.

## 14. Backward compatibility

Existing `DocumentRegistry`/`LocalVectorStore`/`DocumentUploadService` public APIs preserved. `replace_document_state` is additive. Streamlit UI and CLI integration unchanged. No breaking changes to M2.1–M2.6.
