# Phase 2 M2.1 Implementation Report

## Status

M2.1 implemented: document identity model and JSON-backed registry.

## 1. Document identity design

- `DocumentRecord` dataclass in `src/measured_rag/document_registry.py`.
- `document_id`: stable UUID, generated via `uuid.uuid4()`, not derived from filename or content hash.
- `content_hash`: SHA-256 of file content, distinct from document ID.
- `version`: integer, starts at 1, incremented on content change (not inferred from hash or filename).
- `status`: lifecycle status string, defaults to `"uploaded"`.
- Source metadata: `filename`, `file_type`, `file_size`, `created_at`, `updated_at`, `source_metadata`, `chunk_ids`, `index_fingerprint`.

## 2. Registry schema

JSON object with `schema_version` (1) and `documents` (map of document_id → record). Records serialized with `asdict`, deserialized via `from_dict` with validation. Atomic write via `tempfile.mkstemp` + `os.replace` + `fsync`, matching `LocalVectorStore.save()` pattern.

## 3. Files changed

- `src/measured_rag/document_registry.py` (new)
- `tests/unit/test_document_registry.py` (new)

## 4. Persistence behavior

- Missing registry file → empty dict (no error).
- Malformed JSON → `DocumentRegistryError` (no silent data loss).
- Schema version mismatch → `DocumentRegistryError`.
- Duplicate document ID on add → `DocumentRegistryError`.
- Update of nonexistent document → `DocumentRegistryError`.
- Atomic write: temp file + fsync + os.replace; on failure, temp file cleaned up and original preserved.

## 5. Atomicity and concurrency guarantees

- Single-process atomic writes via `os.replace`.
- No file locking or multi-process safety is implemented or claimed.
- Concurrency: last-write-wins; no locking. Documented as limitation.

## 6. Error handling

- `DocumentRegistryError` (subclass of `ValueError`) for all registry errors.
- Validation in `DocumentRecord.__post_init__` and `from_dict`.
- No silent data loss on write failure.

## 7. Tests executed and results

13 tests in `tests/unit/test_document_registry.py`: all passed.
Ruff: clean (after auto-fix).

## 8. Known limitations

- No multi-process safety.
- No upload, version replacement, deletion, or UI workflows (M2.2+).
- No file type/size validation (M2.2).
- Registry is separate from vector index; integration pending.

## 9. Confirmation

Only M2.1 implemented. Upload, version replacement, deletion, and UI workflows were not implemented. No protected artifacts modified. No dependencies changed.