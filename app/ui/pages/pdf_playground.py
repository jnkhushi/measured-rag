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


def _process_upload(ws: VisitorWorkspace, uploaded) -> None:
    limits = ws.limits
    try:
        if getattr(uploaded, "size", 0) > limits.max_file_bytes:
            raise VisitorPdfError("too_large", limits)
        with st.status("Processing your PDF…", expanded=True) as status:
            st.text(f"File: {uploaded.name}"[:120])
            st.write("Validating and extracting text (isolated process)…")
            data = uploaded.getvalue()
            doc = ws.add_pdf(uploaded.name, data)
            del data
            status.update(label="PDF ready", state="complete")
        note = f"Added: {md_escape(doc.display_name)} ({doc.pages_indexed} pages, {doc.chunk_count} passages)."
        if doc.truncated:
            note += (
                f" Only the first part was indexed (limits: {limits.max_pages} pages, "
                f"{limits.max_chars_per_document:,} characters per document)."
            )
        st.session_state[NOTICE_KEY] = ("success", note)
    except VisitorPdfError as exc:
        st.session_state[NOTICE_KEY] = ("error", exc.message)
    except Exception:  # never show internals to visitors
        st.session_state[NOTICE_KEY] = ("error", ERROR_MESSAGES["internal"])
    _next_uploader()
    st.rerun()


def _show_notice() -> None:
    notice = st.session_state.pop(NOTICE_KEY, None)
    if not notice:
        return
    kind, message = notice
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
            pill = status_pill("Not supported", "bad")
        elif overview:
            pill = status_pill("Overview", "neutral")
        else:
            pill = status_pill("Extractive answer", "ok")
        html_block(f'<div class="mr-chips">{pill}</div>')
        if overview and not turn.refused:
            st.caption("Overview mode: positional selection, not relevance-ranked retrieval.")
        if turn.refused:
            reason = f" ({turn.refusal_reason})" if turn.refusal_reason else ""
            st.warning(f"Not supported by your documents{reason}. No answer is claimed.")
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
    full = count >= limits.max_documents
    try:
        uploaded = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            accept_multiple_files=False,
            key=f"visitor_pdf_upload_{int(st.session_state.get(NONCE_KEY, 0))}",
            max_upload_size=limits.max_file_bytes // (1024 * 1024),
            disabled=full,
            help="Processed in an isolated process; only extracted text is kept, in memory.",
        )
    except StreamlitAPIException:
        # Streamlit's own server-side filename/extension check rejected the upload.
        st.session_state[NOTICE_KEY] = ("error", ERROR_MESSAGES["not_pdf"])
        _next_uploader()
        st.rerun()
    if full:
        st.caption(f"Limit of {limits.max_documents} PDFs reached. Remove one to add another.")
    if uploaded is not None and not full:
        _process_upload(ws, uploaded)

    if ws.documents:
        for doc in list(ws.documents.values()):
            with st.container(key=f"mr-card-pdf-{doc.doc_id}"):
                st.text(doc.display_name)
                st.caption(
                    f"{doc.page_count} pages · {doc.pages_indexed} indexed · {doc.chunk_count} passages"
                    + (" · truncated to limits" if doc.truncated else "")
                    + " · ready"
                )
                if st.button("Remove", key=f"visitor_pdf_rm_{doc.doc_id}"):
                    ws.remove_document(doc.doc_id)
                    st.session_state[NOTICE_KEY] = ("info", "Document removed and deleted from memory.")
                    st.rerun()
    else:
        st.info("No documents yet. Upload a text-based PDF to start asking questions.")

    if st.button("Start fresh session", help="Delete all your documents and chat history now.", use_container_width=True):
        ws.reset()
        _next_uploader()
        st.session_state[NOTICE_KEY] = ("info", "All your documents and chat history were deleted.")
        st.rerun()


def _render_conversation(ws: VisitorWorkspace) -> None:
    limits = ws.limits
    section_title("Ask your documents")
    # History goes in a container placed above the input; it is filled after
    # the input is read so a new answer appears below earlier turns.
    conversation = st.container()
    question = st.chat_input(
        "Ask a question about your PDFs" if ws.documents else "Upload a PDF first",
        max_chars=limits.max_question_chars,
        disabled=not ws.documents,
        key="visitor_pdf_question",
    )
    with conversation:
        if not ws.chat and not question:
            empty_state(
                "No questions yet",
                "Upload a PDF, then ask a question. Answers quote passages from your documents, "
                "with citations and the retrieved evidence."
                if not ws.documents
                else "Ask a question below. Answers quote passages from your documents, with citations "
                "and the retrieved evidence.",
            )
        for turn in ws.chat:
            _render_turn(turn)
    if question:
        with conversation:
            try:
                with st.spinner("Retrieving evidence from your documents…"):
                    turn = ws.ask(question)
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
