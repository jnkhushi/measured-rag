# Phase 2 M2.3 Implementation Report

## Status

M2.3 implemented: document upload, deduplication, versioning, and re-indexing service.

## 1. Architecture and workflow

Service: `src/measured_rag/document_upload.py` (`DocumentUploadService`).

Workflow:
1. Validate filename (no path separators).
2. Validate file via M2.2 `validate_file` (path containment, size, type, content readability).
3. Read content bytes; compute SHA-256 content hash.
4. Duplicate detection by content hash → "unchanged" (no new version, no re-indexing).
5. Match by filename → "update" (version++, replace chunks) or "new" (fresh UUID, version 1).
6. Chunk via `FixedSizeChunker`; embed via `HashingEmbedder`.
7. Upsert document + chunks into `LocalVectorStore` with provenance metadata.
8. Register document in M2.1 `DocumentRegistry`.
9. Return structured `UploadResult`.

## 2. Document identity matching policy

- Document ID: stable UUID, independent of filename and content hash.
- Content hash: SHA-256 of file content; governs duplicate detection.
- Same content → unchanged (reuses first registered identity), regardless of filename.
- Same filename, different content → update existing identity (version increment).
- New filename + new content → new document identity.
- Two different document identities with identical content are treated as duplicates of the first registered identity.

## 3. Duplicate detection behavior

- Identical content upload returns `action="unchanged"`, no new version, no chunk duplication, no re-indexing.
- Chunk count preserved.

## 4. Versioning semantics

- Document ID stable across updates.
- Version starts at 1.
- Unchanged content does not increment version.
- Successful update increments version exactly once.
- Chunk metadata carries `document_version` and `content_hash`.

## 5. Chunk provenance schema

Each chunk metadata contains:
- `document_id`
- `document_version`
- `content_hash`
- `source_filename`

## 6. Registry/index consistency protocol

Registry and index are separate persistence systems (no cross-system transaction).

Update protocol:
1. Validate + compute hash (no mutations yet).
2. If unchanged → return early, no mutations.
3. If update → remove old chunks from index (`remove_document_chunks`).
4. Upsert document + new chunks into index.
5. Update/add registry record.
6. On exception during indexing → remove document chunks (rollback index changes); registry not yet touched.

Consistency guarantees:
- Previous committed version remains authoritative if update fails before registry commit.
- Stale chunks removed before new chunks indexed (within single process).
- Registry record written only after index changes succeed.

Limitations:
- No true atomicity across registry + index.
- If process terminates between index upsert and registry write, index may contain chunks without a registry record (orphaned chunks); detectable via registry lookup.
- No multi-process locking.

## 7. Failure recovery behavior

- Validation failure → `UploadResult(valid=False, action="error")`, no mutations.
- Chunking/embedding/index persistence failure → exception caught, document chunks removed, `UploadResult(valid=False)`.
- Registry persistence failure → index chunks removed (rollback), `UploadResult(valid=False)`.

## 8. Concurrency and idempotency

- Repeated identical requests are idempotent (content hash → unchanged).
- No multi-process locking; single-process only. Last-write-wins under concurrency.
- Thread-safety not implemented or claimed.

## 9. Security controls

- Filename sanitization (M2.2): separators, null bytes, reserved names, length.
- Path containment via `security.safe_path_within`.
- File size limit (default 10 MB).
- File type allowlist.
- Empty file rejection.
- Symlink escape detection.
- Error messages redacted (no sensitive filesystem details leaked).
- No filesystem writes during validation.

## 10. Files changed

- `src/measured_rag/document_upload.py` (new)
- `tests/unit/test_document_upload.py` (new)
- `src/measured_rag/indexing/local_store.py` (added `remove_document_chunks`)
- `docs/PHASE_2_M2_3_IMPLEMENTATION_REPORT.md` (new)

## 11. Tests and lint results

- `tests/unit/test_document_upload.py`: 15 tests, all passed.
- `tests/unit/test_document_registry.py`: 13 tests, all passed.
- `tests/unit/test_file_validation.py`: 23 tests, all passed.
- `tests/unit/test_phase_f2_security.py`: 9 tests, all passed.
- Ruff: all checks passed on changed files.

## 12. Known limitations

- No true cross-system atomicity (registry + index separate).
- Orphaned chunks possible on crash between index and registry writes.
- No multi-process concurrency safety.
- Content-based duplicate detection means same content under different filename is "unchanged".
- No magic-byte content inspection (extension-based type validation).
- Upload service not wired to UI or API.

## 13. Excluded features

- Document deletion (M2.4).
- Management UI (M2.5).
- API endpoints.
- Multi-user auth/authorization.
- Database migrations.
- External queues/services.

Protected artifacts untouched. No dependencies changed.