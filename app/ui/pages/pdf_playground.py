"""Try with your own PDF: temporary, visitor-isolated PDF Q&A (public demo only).

All state lives in this visitor's ``st.session_state`` (one VisitorWorkspace per
browser session). Visitor-derived text (filenames, extracted text, answers) is
rendered only with ``st.text``/``st.code`` or escaped markdown, never as HTML.
"""

from __future__ import annotations

import re

import streamlit as st
from streamlit.errors import StreamlitAPIException

from app.ui.pages.ask_documents import classify_query_error
from app.ui.theme import empty_state, html_block, section_title, status_pill
from measured_rag.visitor_pdf import (
    DEFAULT_LIMITS,
    ERROR_MESSAGES,
    VisitorPdfError,
    VisitorWorkspace,
    pdf_support_available,
    sanitize_display_name,
)

WORKSPACE_KEY = "visitor_pdf_workspace"
NONCE_KEY = "visitor_pdf_uploader_nonce"
NOTICE_KEY = "visitor_pdf_notice"

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~])")


def md_escape(text: object) -> str:
    """Escape markdown/HTML-significant characters in visitor-derived text."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def get_workspace() -> VisitorWorkspace:
    ws = st.session_state.get(WORKSPACE_KEY)
    if isinstance(ws, VisitorWorkspace) and ws.is_expired():
        st.session_state[NOTICE_KEY] = ("warning", ERROR_MESSAGES["expired"])
        ws = None
    if not isinstance(ws, VisitorWorkspace):
        ws = VisitorWorkspace()
        st.session_state[WORKSPACE_KEY] = ws
    return ws


def _next_uploader() -> None:
    # A new widget key drops the previous upload (and our reference to its bytes).
    st.session_state[NONCE_KEY] = int(st.session_state.get(NONCE_KEY, 0)) + 1


def _process_one(ws: VisitorWorkspace, uploaded) -> tuple[str, str]:
    """Validate, extract and index one uploaded PDF. Returns a (kind, message) notice."""
    limits = ws.limits
    label = md_escape(sanitize_display_name(getattr(uploaded, "name", "")))
    try:
        if getattr(uploaded, "size", 0) > limits.max_file_bytes:
            raise VisitorPdfError("too_large", limits)
        data = uploaded.getvalue()
        doc = ws.add_pdf(uploaded.name, data)
        del data
        note = (f"{md_escape(doc.display_name)}: ready — {doc.pages_indexed} of {doc.page_count} pages, "
                f"{doc.chunk_count} passages indexed.")
        if doc.truncated:
            note += (f" Only the first part was indexed (limits: {limits.max_pages} pages, "
                     f"{limits.max_chars_per_document:,} characters per document).")
        return "success", note
    except VisitorPdfError as exc:
        return "error", f"{label}: {exc.message}"
    except Exception:  # never show internals to visitors
        return "error", f"{label}: {ERROR_MESSAGES['internal']}"


def _process_uploads(ws: VisitorWorkspace, files: list, extra: list[tuple[str, str]] = ()) -> None:
    notices: list[tuple[str, str]] = list(extra)
    with st.status(f"Processing {len(files)} PDF{'s' if len(files) != 1 else ''}…", expanded=True) as status:
        for i, uploaded in enumerate(files, start=1):
            # Visitor-supplied names are shown with st.text only.
            st.text(f"{i}/{len(files)} · {sanitize_display_name(getattr(uploaded, 'name', ''))}"[:120])
            notices.append(_process_one(ws, uploaded))
        failed = sum(1 for kind, _ in notices[len(extra):] if kind == "error")
        status.update(label=f"{len(files) - failed} of {len(files)} PDF(s) ready",
                      state="error" if failed == len(files) else "complete")
    st.session_state[NOTICE_KEY] = notices
    _next_uploader()
    st.rerun()


def _show_notice() -> None:
    notices = st.session_state.pop(NOTICE_KEY, None)
    if not notices:
        return
    if isinstance(notices, tuple):
        notices = [notices]
    for kind, message in notices:
        # Notices are server-written; any visitor-derived part was escaped when built.
        getattr(st, kind if kind in {"success", "warning", "error", "info"} else "info")(message)


def _is_cited(turn, passage: dict) -> bool:
    return not turn.refused and str(passage.get("chunk_id")) in {str(c) for c in (turn.citations or [])}


def rank1_caption(turn) -> str:
    """Describe the retrieval rank-1 passage without implying it supports the answer."""
    top = getattr(turn, "top_passage", None) or {}
    if turn.refused:
        return ("Highest-ranked retrieved passage (retrieval rank 1), shown for transparency. "
                "No answer is claimed from it.")
    if _is_cited(turn, top):
        return "Highest-ranked retrieved passage (retrieval rank 1). The answer above cites this passage."
    return ("Highest-ranked retrieved passage (retrieval rank 1, by retrieval score only). The answer "
            "above does not cite it, so it may not support the answer; the passages that do are "
            "marked as cited under Evidence.")


def _render_turn(turn) -> None:
    # Visitor-derived text (question, answer, passages, names) goes through
    # st.text/st.code only; HTML here is static, server-written markup.
    with st.chat_message("user"):
        st.text(turn.question)
    overview = getattr(turn, "mode", "retrieval") == "overview"
    with st.chat_message("assistant"):
        if turn.refused:
            pill = status_pill("Insufficient evidence", "bad")
        elif overview:
            pill = status_pill("Overview", "neutral")
        else:
            pill = status_pill("Extractive answer", "ok")
        html_block(f'<div class="mr-chips">{pill}</div>')
        searched = getattr(turn, "searched", None) or []
        if searched:
            st.caption(f"Searched {len(searched)} document{'s' if len(searched) != 1 else ''}:")
            st.text(", ".join(searched))
        if overview and not turn.refused:
            st.caption("Overview mode: positional selection, not relevance-ranked retrieval.")
        if turn.refused:
            reason = f" ({turn.refusal_reason})" if turn.refusal_reason else ""
            st.warning(f"Insufficient evidence in the searched documents{reason}, so no answer is claimed. "
                       "Try naming a specific term or section, or search more documents.")
        st.text(turn.answer or "—")
        if turn.citations:
            st.caption("Citations (passage IDs)")
            st.code(", ".join(turn.citations), language=None, wrap_lines=True)
        top = getattr(turn, "top_passage", None)
        if top:
            st.caption(rank1_caption(turn))
            st.text(
                f"{top.get('document_name')} · page {top.get('page') or '—'} · {top.get('chunk_id')}"
                f" · {'cited in the answer' if _is_cited(turn, top) else 'not cited in the answer'}"
            )
            st.code(top.get("text") or "", language=None, wrap_lines=True)
        if turn.evidence:
            label = "Overview sources" if overview else "Evidence"
            noun = "passages" if overview else "retrieved passages"
            with st.expander(f"{label} ({len(turn.evidence)} {noun})"):
                if not overview:
                    st.caption("Ranked by retrieval score. Only passages marked as cited support the answer.")
                for ev in turn.evidence:
                    score = ev.get("score")
                    score_s = f"{score:.4f}" if isinstance(score, (int, float)) else "—"
                    where = f" · section {ev.get('section')}" if ev.get("section") else ""
                    used = "cited in the answer" if _is_cited(turn, ev) else "retrieved, not cited"
                    st.text(
                        f"#{ev.get('rank')} · {ev.get('document_name')} · page {ev.get('page') or '—'}"
                        f"{where} · score {score_s} · {ev.get('chunk_id')} · {used}"
                    )
                    st.code(ev.get("text") or "", language=None, wrap_lines=True)


def _render_documents(ws: VisitorWorkspace) -> None:
    limits = ws.limits
    count = len(ws.documents)
    section_title("Your documents", f"{count} of {limits.max_documents}")
    slots = limits.max_documents - count
    full = slots <= 0
    try:
        uploaded = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"visitor_pdf_upload_{int(st.session_state.get(NONCE_KEY, 0))}",
            max_upload_size=limits.max_file_bytes // (1024 * 1024),
            disabled=full,
            help="You can select several PDFs at once. Each is processed in an isolated process; only "
                 "extracted text is kept, in memory.",
        )
    except StreamlitAPIException:
        # Streamlit's own server-side filename/extension check rejected the upload.
        st.session_state[NOTICE_KEY] = [("error", ERROR_MESSAGES["not_pdf"])]
        _next_uploader()
        st.rerun()
    if full:
        st.caption(f"Limit of {limits.max_documents} PDFs reached. Remove one to add another.")
    files = [f for f in (uploaded or []) if f is not None]
    if files and not full:
        accepted, rest = files[:slots], files[slots:]
        extra = [("warning", f"{len(rest)} file(s) not added: "
                  + ERROR_MESSAGES["document_limit"].format(max_docs=limits.max_documents))] if rest else []
        _process_uploads(ws, accepted, extra)

    if ws.documents:
        for doc in list(ws.documents.values()):
            with st.container(key=f"mr-card-pdf-{doc.doc_id}"):
                html_block(f'<div class="mr-chips">{status_pill("Ready", "ok")}</div>')
                st.text(doc.display_name)
                st.caption(
                    f"{doc.page_count} pages · {doc.pages_indexed} indexed · {doc.chunk_count} passages · "
                    f"{doc.size_bytes / 1024:,.0f} KB"
                    + (" · truncated to the demo limits" if doc.truncated else "")
                )
                with st.expander("Preview extracted text"):
                    pages = ws.page_text.get(doc.doc_id) or []
                    if not pages:
                        st.caption("No extracted text.")
                    else:
                        page = st.number_input("Page", min_value=1, max_value=len(pages), value=1, step=1,
                                               key=f"visitor_pdf_preview_{doc.doc_id}")
                        text = ws.page_preview(doc.doc_id, int(page)) or ""
                        st.caption(f"Page {int(page)} of {len(pages)} indexed · {len(text):,} characters, "
                                   "as indexed (layout normalised)")
                        st.code(text or "(no text on this page)", language=None, wrap_lines=True)
                if st.button("Remove", key=f"visitor_pdf_rm_{doc.doc_id}"):
                    ws.remove_document(doc.doc_id)
                    st.session_state[NOTICE_KEY] = [("info", "Document removed and deleted from memory.")]
                    st.rerun()
    else:
        empty_state("No documents yet",
                    "Upload one or more text-based PDFs. Each is checked, its text extracted and split "
                    "into passages you can search.")

    if st.button("Reset workspace", help="Delete all your documents and question history now.",
                 use_container_width=True, disabled=not (ws.documents or ws.chat)):
        ws.reset()
        _next_uploader()
        st.session_state.pop(SCOPE_KEY, None)
        st.session_state[NOTICE_KEY] = [("info", "All your documents and question history were deleted.")]
        st.rerun()


SCOPE_KEY = "visitor_pdf_scope"


def _search_scope(ws: VisitorWorkspace) -> list[str]:
    """The documents the next question searches (multiselect; new documents are included)."""
    ids = list(ws.documents)
    known = st.session_state.get("visitor_pdf_known_docs", [])
    current = [d for d in st.session_state.get(SCOPE_KEY, ids) if d in ids]
    current += [d for d in ids if d not in known and d not in current]
    st.session_state[SCOPE_KEY] = current
    st.session_state["visitor_pdf_known_docs"] = ids
    if len(ids) <= 1:
        return ids
    return st.multiselect(
        "Search in", ids, key=SCOPE_KEY, format_func=lambda d: ws.documents[d].display_name,
        help="Questions search only the selected documents.",
    )


def _render_conversation(ws: VisitorWorkspace) -> None:
    limits = ws.limits
    section_title("Ask your documents", f"{len(ws.chat)} question{'s' if len(ws.chat) != 1 else ''} "
                  "in this session" if ws.chat else "")
    scope = _search_scope(ws) if ws.documents else []
    if ws.documents and not scope:
        st.warning(ERROR_MESSAGES["no_selection"])
    # History goes in a container placed above the input; it is filled after
    # the input is read so a new answer appears below earlier turns.
    conversation = st.container()
    question = st.chat_input(
        "Ask a question about your PDFs" if ws.documents else "Upload a PDF first",
        max_chars=limits.max_question_chars,
        disabled=not ws.documents or not scope,
        key="visitor_pdf_question",
    )
    with conversation:
        if not ws.chat and not question:
            empty_state(
                "No questions yet",
                "Upload a PDF, then ask a question. Answers quote passages from your documents, "
                "with citations, page numbers and the retrieved evidence."
                if not ws.documents
                else "Ask a question below, for example “What is this document about?” or a question "
                "naming a specific term. Answers quote passages with citations and page numbers.",
            )
        for turn in ws.chat:
            _render_turn(turn)
    if question:
        with conversation:
            try:
                with st.spinner("Retrieving evidence from your documents…"):
                    turn = ws.ask(question, scope)
                _render_turn(turn)
            except VisitorPdfError as exc:
                st.error(exc.message)
            except Exception as exc:
                _category, message = classify_query_error(exc)
                st.error(message)


def render() -> None:
    limits = DEFAULT_LIMITS
    st.warning(
        "Uploads are temporary and visible only in your own browser session. They are kept in "
        f"server memory, never saved to disk or added to the NIST corpus, and deleted after "
        f"{limits.idle_ttl_seconds // 60} minutes of inactivity or when you remove them. "
        "Do not upload confidential, personal or sensitive documents."
    )
    st.caption(
        f"PDF only · up to {limits.max_file_bytes // (1024 * 1024)} MB per file · "
        f"{limits.max_documents} PDFs per session · first {limits.max_pages} pages · "
        "text PDFs only (no OCR). Answers are extractive: passages selected from your "
        "documents, not generated by an LLM."
    )
    if not pdf_support_available():
        st.error(ERROR_MESSAGES["unavailable"])
        return

    ws = get_workspace()
    _show_notice()

    left, right = st.columns([1, 1.65], gap="large")
    with left:
        with st.container(key="mr-panel-workspace"):
            _render_documents(ws)
    with right:
        _render_conversation(ws)
