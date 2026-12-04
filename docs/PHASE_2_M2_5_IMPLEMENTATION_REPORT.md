# Phase 2 M2.5 Implementation Report

## Status

M2.5 implemented: Document Management UI (Streamlit).

## 1. UI components and workflows added

New page module: `app/ui/pages/document_management.py`.
Registered in `app/streamlit_app.py` as "▱  Document Management" with renderer `document_management.render`.

### Document listing
- Reads `DocumentRegistry.all_records()` and displays each document:
  - Filename, abbreviated document ID, version, lifecycle status, chunk count, abbreviated content hash.
  - Indexed status determined by checking whether the document ID still has chunks in the loaded `LocalVectorStore`.
- Empty registry shows an info message ("No documents registered yet.").
- No fabricated records; reflects actual registry state.

### Upload interface
- `st.file_uploader` restricted to `.txt`, `.md`, `.yaml`, `.yml`, `.json`.
- Writes uploaded bytes to a temp file inside the data storage root, then delegates to `DocumentUploadService.upload(...)`.
- Displays success/info/error based on `UploadResult`:
  - `new` → "Document registered ... (version N, N chunk(s))."
  - `updated` → "Document updated ... (version N, N chunk(s))."
  - `unchanged` → "Already indexed ...".
  - failure → error message.
- Temp file cleaned up in `finally`.
- All validation, hashing, chunking, embedding and registry updates delegated to backend services; UI implements none of that logic.

### Document deletion interface
- Delete button per document in the listing.
- Explicit confirmation dialog ("Delete ...? This removes its chunks and registry record and cannot be undone.") with "Yes, delete" / "Cancel".
- Confirmed deletion calls `DocumentUploadService.delete_document(document_id)`.
- Success shown only when `UploadResult.valid` is True; failures shown as error without claiming deletion completed.
- Listing refreshes via `st.rerun()` after successful deletion or cancellation.
- Deletion by stable document ID only; no filename/path-based deletion.

### Session-state and rerun handling
- Confirmation state keyed per document ID (`dm_confirm_delete_<id>`, `dm_delete_target`).
- Reset after action and `st.rerun()` to avoid stale confirmations and duplicate submissions.

## 2. Existing services reused

- `DocumentUploadService` (upload + delete).
- `DocumentRegistry` (listing + registry reads).
- `LocalVectorStore` (indexed-chunk status for listing).
- `file_validation` (via upload service).
- `security.redact_sensitive_text` (error messages).
- `app.ui.theme` styling helpers (`section_title`, `status_pill`, `render_app_header`).
- `app.ui.data.load_app_paths` (paths).

No backend business logic duplicated in the UI.

## 3. Files changed

- `app/ui/pages/document_management.py` (new)
- `app/streamlit_app.py` (registered page)
- `tests/unit/test_document_management_ui.py` (new)

## 4. Tests and results

`tests/unit/test_document_management_ui.py`: 7 tests, all passed.
Exact command: `pytest tests/unit/test_document_management_ui.py -q`

Regression (M2.1–M2.4 + security + ask docs UI): 67 tests, all passed.
Ruff: all checks passed on changed files.

## 5. Manual verification performed

- Module imports without error (`import app.ui.pages.document_management`).
- Streamlit app import path not executed (no Streamlit runtime in test environment); UI verified by code review against existing page conventions.

## 6. Known limitations

- No Streamlit runtime test (AppTest) available; UI tested via helper-function plumbing tests consistent with existing `test_ask_documents_ui.py` convention.
- Deletion is not cross-system atomic (documented M2.4 limitation); UI does not imply transactional/recoverable deletion.
- Upload writes to a temp file inside the data storage root; caller-selected arbitrary destinations not supported.
- Stale document listing refreshed only via explicit rerun after operations.

## 7. Protected artifacts

Protected artifacts (F1–F8, NIST-only corpus/index/snapshot/provenance, historical reports, lockfiles, Dockerfile, Phase 1 reports, M2.1–M2.4 reports) were not modified. No dependencies changed.