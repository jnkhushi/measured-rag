# Phase 2 Document Management Plan

## 1. Current-state architecture findings

Measured RAG is a local-first modular monolith. Documents enter through manifest-driven ingestion (`src/measured_rag/ingestion/loader.py`), are chunked (`chunking/fixed.py`), embedded (`embeddings/hashing.py`), and stored in a JSON `LocalVectorStore` (`indexing/local_store.py`) via `pipeline/indexing.py`. The Streamlit UI (`app/ui/pages/knowledge_base.py`) is strictly read-only and never creates or rebuilds indexes. There is no document registry, no upload mechanism, no deletion, and no versioning. The database layer (`db/models.py`) is an M0 placeholder with no tables or migrations.

## 2. Existing capabilities that can be reused

- `ingestion/loader.py`: manifest parsing, provenance validation, safe path resolution via `security.safe_path_within`.
- `chunking/fixed.py`: boundary-aware chunking with char offsets and provenance metadata.
- `embeddings/hashing.py`: deterministic default embedder, no external downloads.
- `indexing/local_store.py`: atomic save, schema versioning, dimension/model compatibility, content fingerprint, upsert, search, `get_chunk`/`get_source`/`all_chunks`.
- `pipeline/indexing.py`: end-to-end ingest→chunk→embed→persist with failure-safe rebuild.
- `security/`: path containment and redaction utilities.
- `startup.py`: non-mutating validation.

## 3. Identified gaps

- No document upload endpoint or UI.
- No document identity registry (document ID exists in `Document` but is not persisted as a registry).
- No content-hash-based duplicate detection.
- No document lifecycle states or status tracking.
- No deletion of documents or stale chunks.
- No versioning or re-indexing of modified documents.
- No file type/size validation beyond manifest.
- No UI for document management (listing, filtering, details, deletion).

## 4. Proposed document lifecycle

States: `uploaded` → `validated` → `processing` → `indexed` → (on re-upload) `updated` → `indexed`; on failure → `failed`; on deletion → `deleted`.

- `uploaded`: file received, not yet validated.
- `validated`: format, size, and path checks passed.
- `processing`: chunking and embedding in progress.
- `indexed`: chunks persisted in vector store, fingerprint recorded.
- `failed`: error recorded; partial chunks removed.
- `updated`: new version detected; old chunks replaced atomically.
- `deleted`: document and all chunks removed; provenance retained in audit log.

Partial failures: ingestion uses a temp index + atomic replace pattern (already in `pipeline/indexing.py`). If chunking or embedding fails mid-way, the original index is preserved and the document is marked `failed`.

## 5. Document identity and metadata model

Distinguish **document identity** (stable ID assigned at first upload) from **content identity** (content hash).

Proposed `DocumentRecord` (in-memory/JSON registry, not a database):
- `document_id` (stable, generated at first upload)
- `content_hash` (SHA-256 of file content)
- `original_filename` (sanitized)
- `file_type` (extension/MIME)
- `file_size` (bytes)
- `upload_timestamp`
- `processing_status`
- `source_metadata` (provenance fields)
- `version` (incremented on content change)
- `chunk_ids` (list of associated chunk IDs)
- `index_fingerprint` (content fingerprint at index time)

Registry stored as JSON alongside the index, mirroring `LocalVectorStore` persistence pattern. No database required.

## 6. Versioning and duplicate-detection strategy

- **Duplicate detection:** Compare content hash of uploaded file against existing records. If identical hash found, report "already indexed" and skip.
- **Versioning:** If same filename but different content hash, increment version, re-chunk, re-embed, and atomically replace old chunks with new ones.
- **Stale chunk prevention:** On update, remove all chunks associated with the previous version before inserting new ones. Use `LocalVectorStore` upsert by document ID to ensure no stale chunks remain.
- **Provenance:** Retain previous version metadata in the document record (version history list) for traceability.

## 7. Ingestion and deletion design

**Ingestion flow:**
1. Receive file via Streamlit uploader or CLI.
2. Sanitize filename (`security` utilities).
3. Validate file type (allowlist: `.txt`, `.md`, `.yaml`, `.json`) and size (configurable limit, e.g., 10 MB).
4. Compute content hash.
5. Check duplicate/version.
6. Write to a staging directory (not directly to corpus).
7. Validate content (non-empty, parseable).
8. Process through existing pipeline (chunk → embed → index).
9. Update document registry.
10. Clean up staging file.

**Deletion flow:**
1. Confirm deletion in UI (confirmation dialog).
2. Remove document chunks from vector store.
3. Update document registry status to `deleted`.
4. Retain audit entry (document ID, filename, deletion timestamp).

## 8. UI changes proposed

New or modified pages (minimal, reusing existing patterns):
- **Knowledge Base page enhancement:** Add document list with status badges, search/filter by filename/type/status, document detail view (metadata, version history, chunk count).
- **Upload section:** File uploader with validation feedback, processing status, error display.
- **Deletion:** Confirmation dialog, status feedback.

Do not redesign dashboard, benchmark lab, or ask documents pages.

## 9. Security requirements

- Path traversal prevention: reuse `security.safe_path_within` for all file operations.
- Filename sanitization: strip path components, reject unsafe characters, enforce length limits.
- File type allowlist: reject unsupported extensions.
- File size limits: configurable, enforced before processing.
- Malformed input: catch parsing errors, report clearly, mark document as `failed`.
- No CISA-derived content ingestion (licensing unresolved).
- Staging directory isolation: uploaded files never written directly to corpus or index paths.

## 10. Proposed module and file changes

| File | Change | Justification |
|---|---|---|
| `src/measured_rag/domain/entities.py` | Add `DocumentRecord` dataclass | Central identity/metadata model |
| `src/measured_rag/document_registry.py` (new) | JSON-backed document registry | Persists document metadata and lifecycle state |
| `src/measured_rag/ingestion/validation.py` (new) | File type, size, content validation | Security boundary |
| `src/measured_rag/ingestion/upload.py` (new) | Upload orchestration | Reuses existing pipeline |
| `src/measured_rag/pipeline/indexing.py` | Add document-aware build function | Reuses chunk→embed→persist |
| `src/measured_rag/indexing/local_store.py` | Add `delete_by_document_id` | Enables stale chunk removal |
| `app/ui/pages/knowledge_base.py` | Add upload/list/delete sections | Document management UI |
| `app/ui/data.py` | Add document registry loaders | Read-only data access |
| `config/settings.py` | Add upload size/type config | Configurable limits |

## 11. Test strategy

- Unit tests for `DocumentRecord` serialization/deserialization.
- Unit tests for filename sanitization and path traversal rejection.
- Unit tests for file type and size validation.
- Unit tests for duplicate detection and versioning logic.
- Unit tests for `delete_by_document_id` in `LocalVectorStore`.
- Integration tests for full upload→index→delete lifecycle.
- Regression tests ensuring existing retrieval behavior unchanged.
- Security tests for path traversal, oversized files, malformed content.

## 12. Risks and unresolved decisions

- Whether to support additional file formats (PDF, DOCX) beyond text-based — deferred to later milestone.
- Whether document registry should be separate JSON or embedded in index — recommend separate for clarity.
- Whether deletion should be soft (status) or hard (remove chunks) — recommend hard deletion with audit trail.
- CISA content remains excluded.

## 13. Small, independently testable implementation milestones

- **M2.1:** Document identity model and JSON registry (no UI, no ingestion).
- **M2.2:** File validation and sanitization utilities.
- **M2.3:** Upload orchestration with duplicate detection and versioning (CLI only).
- **M2.4:** Document deletion with chunk cleanup.
- **M2.5:** Streamlit document management UI.
- **M2.6:** Integration tests and regression verification.

## 14. Acceptance criteria for Phase 2

- Documents can be uploaded, validated, and indexed through UI and CLI.
- Duplicate uploads are detected and reported.
- Modified documents create new versions with stale chunks removed.
- Documents can be deleted with all associated chunks removed.
- Document lifecycle status is visible in UI.
- All existing tests pass.
- No retrieval regression.
- No protected artifacts modified.
- Security tests pass.