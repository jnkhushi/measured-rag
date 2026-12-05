"""Document Management page (M2.5).

Provides a lightweight UI over the M2.1/M2.2/M2.3/M2.4 backend services:
listing registered documents, uploading documents (with duplicate detection
and versioning), and deleting documents through an explicit confirmation flow.

This UI never implements backend business logic. It delegates all validation,
registry, chunking, embedding and deletion work to DocumentUploadService,
DocumentRegistry and LocalVectorStore.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.ui.data import (
    AppStorageError,
    app_document_paths,
    app_store_accessor,
    check_app_write_target,
    is_read_only,
    load_app_paths,
    prepare_app_storage,
)
from app.ui.theme import (
    chip,
    empty_state,
    esc,
    html_block,
    section_title,
    status_pill,
)
from measured_rag.document_registry import DocumentRegistry
from measured_rag.document_upload import DocumentUploadService, UploadResult
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.security import redact_sensitive_text
from measured_rag.store_accessor import DocumentStoreAccessor

PAGE_TITLE = "Document Management"
PAGE_ICON = "◫"


def _fmt_hash(value: str | None) -> str:
    if not value:
        return "—"
    return f"{value[:12]}…{value[-8:]}" if len(value) > 20 else value


def _abbrev_id(value: str | None) -> str:
    if not value:
        return "—"
    return f"{value[:8]}…{value[-4:]}" if len(value) > 12 else value


def _render_upload(service: DocumentUploadService, storage_root: Path) -> None:
    section_title("Upload document", ".txt · .md · .yaml · .yml · .json — up to 10 MB")
    uploaded = st.file_uploader(
        "Choose a document",
        type=["txt", "md", "yaml", "yml", "json"],
        key="dm_file_uploader",
        help="Supported types: .txt, .md, .yaml, .yml, .json. Maximum size: 10 MB.",
    )

    if uploaded is None:
        return

    source_meta: dict[str, Any] = {
        "source_url": "",
        "title": uploaded.name,
        "publication_date": None,
        "version": None,
        "license_or_terms": None,
    }

    # Write to a temp path inside the storage root for validation + processing.
    import tempfile

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(storage_root), prefix=".dm_upload_", suffix=Path(uploaded.name).suffix, delete=False
        ) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        result = service.upload(tmp_path.name, source_metadata=source_meta)
        if result.valid:
            action = result.action
            if action == "new":
                st.success(
                    f"Document registered: {result.filename} (version {result.version}, "
                    f"{result.chunk_count} chunk(s))."
                )
            elif action == "updated":
                st.success(
                    f"Document updated: {result.filename} (version {result.version}, "
                    f"{result.chunk_count} chunk(s))."
                )
            else:
                st.info(
                    f"Already indexed: {result.filename} "
                    f"(document {_abbrev_id(result.document_id)}, version {result.version})."
                )
        else:
            st.error(result.reason or "Upload failed.")
    except Exception as exc:  # pragma: no cover - defensive boundary
        st.error(redact_sensitive_text(str(exc)) or "Upload failed.")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _render_listing(accessor: DocumentStoreAccessor, service: DocumentUploadService | None) -> None:
    # P3.2: registry records and index chunks come from one snapshot taken
    # under the shared lock, so the listing never mixes two committed states.
    try:
        snapshot = accessor.read_document_management_snapshot()
    except Exception as exc:
        section_title("Registered documents")
        st.error(redact_sensitive_text(str(exc)) or "Unable to load registry.")
        return

    records = list(snapshot.records.values())
    section_title("Registered documents", f"{len(records)} document(s)" if records else "")
    if not records:
        empty_state("No documents registered yet", "Upload a document to get started.")
        return

    # Document IDs that still have indexed chunks (for status).
    indexed_ids = {c.get("document_id") for c in snapshot.chunks if c.get("document_id")}

    widths = [2.6, 1.6, 0.8, 1.1, 0.8, 2.0, 1.2]
    col_labels = ["Filename", "Document ID", "Version", "Status", "Chunks", "Content hash", ""]
    header_cols = st.columns(widths, vertical_alignment="center")
    for col, label in zip(header_cols, col_labels, strict=False):
        col.markdown(f'<div class="mr-label">{esc(label)}</div>', unsafe_allow_html=True)

    for rec in records:
        did = rec.document_id
        short = _abbrev_id(did)
        html_block('<div class="mr-row-sep"></div>')
        hcols = st.columns(widths, vertical_alignment="center")
        hcols[0].markdown(f'<div class="mr-doc-title" title="{esc(rec.filename)}">{esc(rec.filename)}</div>',
                          unsafe_allow_html=True)
        hcols[1].markdown(chip(short, title=did), unsafe_allow_html=True)
        hcols[2].markdown(f'<div class="mr-num">v{esc(rec.version)}</div>', unsafe_allow_html=True)
        tone = "ok" if rec.status == "indexed" and did in indexed_ids else "warn"
        hcols[3].markdown(status_pill(rec.status, tone), unsafe_allow_html=True)
        hcols[4].markdown(f'<div class="mr-num">{len(rec.chunk_ids)}</div>', unsafe_allow_html=True)
        hcols[5].markdown(chip(_fmt_hash(rec.content_hash), grey=True, title=rec.content_hash), unsafe_allow_html=True)

        confirm_key = f"dm_confirm_delete_{did}"
        with hcols[6]:
            if st.button("Delete", key=f"dm_delete_btn_{did}", use_container_width=True):
                st.session_state[confirm_key] = True
                st.session_state["dm_delete_target"] = did

        if st.session_state.get(confirm_key) and st.session_state.get("dm_delete_target") == did:
            with st.container(key=f"mr-panel-confirm-{did}"):
                st.warning(
                    f"Delete **{rec.filename}**? This removes its chunks and registry record "
                    f"and cannot be undone.",
                    icon="⚠️",
                )
                c_yes, c_no, _ = st.columns([1, 1, 3])
                if c_yes.button("Yes, delete", key=f"dm_yes_{did}", use_container_width=True):
                    outcome = index_delete_document(service, did)
                    if outcome.valid:
                        st.success(f"Deleted {rec.filename}.")
                    else:
                        st.error(outcome.reason or "Deletion failed.")
                    # Reset confirmation and refresh.
                    st.session_state[confirm_key] = False
                    st.session_state["dm_delete_target"] = None
                    st.rerun()
                if c_no.button("Cancel", key=f"dm_no_{did}", use_container_width=True):
                    st.session_state[confirm_key] = False
                    st.session_state["dm_delete_target"] = None
                    st.rerun()


def index_delete_document(service: DocumentUploadService | None, document_id: str) -> UploadResult:
    """Delete through the same service (same storage root, same lock) as uploads.

    The UI never implements deletion logic itself. Before P3.2 this built a
    second service rooted at ``Path(".")``, i.e. a different lock domain from
    uploads; deletes now always share the upload service's lock.
    """
    if service is None:
        return UploadResult(
            valid=False, action="error", document_id=document_id, reason="index unavailable"
        )
    try:
        return service.delete_document(document_id)
    except Exception as exc:
        return UploadResult(
            valid=False,
            action="error",
            document_id=document_id,
            reason=redact_sensitive_text(str(exc)) or "Deletion failed.",
        )


def render() -> None:
    paths = load_app_paths()

    if is_read_only(paths):
        # Public read-only demo: no upload control, no listing, no storage is
        # touched. The write path itself also refuses (ReadOnlyModeError).
        html_block(
            '<div class="mr-grid c3">'
            + "".join(
                f'<div class="mr-kpi"><div class="mr-kpi-label">{esc(k)}</div>'
                f'<div style="margin-top:0.55rem;">{status_pill("Disabled", "warn")}</div></div>'
                for k in ("Upload", "Update", "Delete")
            )
            + "</div>"
        )
        st.info(
            "This public demo is read-only. Uploading, updating and deleting documents "
            "are disabled, and no visitor documents are stored or shared. "
            "Run Measured RAG locally to manage your own documents."
        )
        return

    st.caption(
        "Upload, view and delete managed documents. Deletion removes indexed "
        "chunks and the registry record for the selected document ID only."
    )

    # Uploaded documents live only in the application-managed storage folder
    # (<DATA_DIR>/app_documents/), never in an evaluation index. One writer
    # service rooted there handles upload, update and delete under one lock.
    app_paths = app_document_paths(paths.repo_root)
    service, err = None, None
    try:
        service = app_document_service(paths)
    except AppStorageError as exc:
        err = f"Uploads and deletions are disabled: {exc}."
    except Exception as exc:
        err = f"Uploads and deletions are disabled: {redact_sensitive_text(str(exc))}"

    with st.container(key="mr-card-upload"):
        if service is not None:
            _render_upload(service, storage_root=app_paths.storage_root)
        else:
            section_title("Upload document")
            st.info("Application document storage is unavailable; nothing will be written.")
    if service is not None:
        _render_listing(app_store_accessor(app_paths), service)
    else:
        section_title("Registered documents")
        st.info("Document listing unavailable.")

    if err:
        st.error(err)


def app_document_service(paths) -> DocumentUploadService:
    """Writer service over the application-managed index. Raises AppStorageError."""
    app_paths = app_document_paths(paths.repo_root)
    prepare_app_storage(app_paths, getattr(paths, "index_path", None))
    return service_for_upload(
        DocumentRegistry(app_paths.registry_path), LocalVectorStore(app_paths.index_path), paths
    )


def service_for_upload(registry: DocumentRegistry, store, paths) -> DocumentUploadService:
    """Construct the writer service for the application-managed storage folder.

    Fails closed (AppStorageError) unless *store* is the app-managed index and
    *registry* is the app-managed registry: the UI can never write an
    evaluation index, and nothing is silently redirected.
    """
    app_paths = app_document_paths(paths.repo_root)
    eval_index = getattr(paths, "index_path", None)
    check_app_write_target(Path(store.path), app_paths, eval_index)
    if Path(registry.path).resolve() != app_paths.registry_path.resolve():
        raise AppStorageError("document registry must be the application-managed registry")
    prepare_app_storage(app_paths, eval_index)
    return DocumentUploadService(storage_root=app_paths.storage_root, index=store, registry=registry)
