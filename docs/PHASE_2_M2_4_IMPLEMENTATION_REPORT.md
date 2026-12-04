# Phase 2 M2.4 Implementation Report

## Status

M2.4 implemented: document deletion.

## 1. Deletion API and behavior

Added `DocumentUploadService.delete_document(document_id) -> UploadResult` in `src/measured_rag/document_upload.py`.

Behavior:
- Accepts stable document ID (not filename).
- Verifies document exists in registry.
- Removes indexed chunks (`remove_document_chunks`), document-level source metadata (`remove_document_metadata`), and registry record (`remove`).
- Persists via existing atomic save mechanisms.
- Returns structured `UploadResult`: success (`action="deleted"`), missing document (`valid=False, action="error", reason="document not found"`), or failure (`valid=False, action="error"`).
- Repeated deletion of missing document reports failure (not false success) — documented as idempotent-in-reporting (returns failure consistently, no false success).

## 2. Registry lifecycle policy

Hard deletion policy: registry record is fully removed from the JSON registry on successful deletion. No tombstone/soft-delete state is retained. Chosen for simplicity and consistency with "no stale references" requirement.

## 3. Index and metadata cleanup behavior

- `LocalVectorStore.remove_document_chunks(document_id)` removes all chunk records and embeddings for the document.
- `LocalVectorStore.remove_document_metadata(document_id)` removes the document-level source record.
- Both persist via existing `tempfile + fsync + os.replace` atomic save.
- After deletion, document is not retrievable (no chunks, no source metadata).
- Unrelated documents and chunks left intact.

## 4. Persistence behavior

- Registry: `DocumentRegistry.remove` loads, pops record, atomic-saves.
- Index: chunk removal and metadata removal each atomic-save.
- Deletion verified after reload from disk.

## 5. Failure handling

- Registry read failure → `valid=False`, no mutations.
- Document not found → `valid=False`, no mutations.
- Chunk removal failure → `valid=False`, registry untouched (index may be partially modified; documented limitation).
- Registry removal failure → `valid=False`, chunks already removed (incomplete deletion; documented limitation; previous committed version's chunks are gone, registry still claims existence — crash-consistency limitation documented).
- No false success.
- Errors redacted via `redact_sensitive_text`.

## 6. Security

- Deletes by document ID only; no arbitrary filesystem paths.
- Reuses existing validation conventions.
- Error redaction for exception messages.

## 7. Files changed

- `src/measured_rag/document_upload.py` (added `delete_document`, import `DocumentRegistryError`)
- `src/measured_rag/document_registry.py` (added `remove`)
- `src/measured_rag/indexing/local_store.py` (added `remove_document_metadata`)
- `tests/unit/test_document_deletion.py` (new)
- `docs/PHASE_2_M2_4_IMPLEMENTATION_REPORT.md` (new)

## 8. Tests and results

`tests/unit/test_document_deletion.py`: 13 tests, all passed.
Exact command: `pytest tests/unit/test_document_deletion.py -q`

Regression: `test_document_upload.py`, `test_document_registry.py`, `test_file_validation.py`, `test_phase_f2_security.py` — all passed together (59 tests total).
Ruff: all checks passed on changed files.

## 9. Known limitations

- No true cross-system atomicity between index and registry.
- If registry removal fails after chunk removal, deletion is incomplete (registry still claims document exists, chunks gone) — reported as error, no false success.
- Crash between chunk removal and registry removal leaves inconsistent state.
- No multi-process concurrency safety (single-process, last-write-wins).
- Hard deletion; no audit trail retained for deleted documents.

## 10. Protected artifacts

Protected artifacts (F1–F8, NIST-only corpus/index/snapshot, historical reports, lockfiles, Dockerfile, Phase 1 reports, M2.1–M2.3 reports) were not modified. No dependencies changed.

## 11. Excluded features

No deletion UI, UI changes, API endpoints, authentication, multi-user support, or unrelated features.