"""AI Workspace: temporary, visitor-isolated PDF Q&A (public demo only).

All state lives in this visitor's ``st.session_state`` (one VisitorWorkspace per
browser session). Visitor-derived text (filenames, extracted text, answers) is
rendered only with ``st.text``/``st.code`` or escaped markdown, never as HTML.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import streamlit as st
from streamlit.errors import StreamlitAPIException

from app.ui.pages.ask_documents import classify_query_error
from app.ui.theme import empty_state, esc, html_block, status_pill
from measured_rag.visitor_pdf import (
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


_CHUNK_MARK = re.compile(r"\s*\[chunk_id=([^\]\s]+)\]")


def display_answer(answer: str, numbers: dict[str, int]) -> str:
    """Readable answer text: chunk-id markers become [n] references to the numbered sources.

    Display only: the answer's sentences are unchanged. The generator's preamble line and
    trailing citation list are dropped because the page shows both as labels and chips.
    """
    lines = (answer or "").splitlines()
    if lines and lines[0].startswith("Grounded extractive answer"):
        lines = lines[1:]
    lines = [ln for ln in lines if not ln.startswith("Citations:")]
    text = re.sub(r"\s*Retrieved chunk_ids: \[[^\]]*\]\.?", "", "\n".join(lines)).strip()
    return _CHUNK_MARK.sub(lambda m: f" [{numbers[m.group(1)]}]" if m.group(1) in numbers else "", text)


def _source_label(n: int, ev: dict) -> str:
    # Popover/expander labels are markdown: the visitor-derived name is escaped.
    # The page comes first so it stays visible on narrow screens even if a long name wraps.
    return f"[{n}] p. {ev.get('page') or '—'} · {md_escape(ev.get('document_name'))}"


def _passage(ev: dict, turn, where_shown: str) -> None:
    score = ev.get("score")
    score_s = f"{score:.4f}" if isinstance(score, (int, float)) else "—"
    where = f" · section {ev.get('section')}" if ev.get("section") else ""
    used = "cited in the answer" if _is_cited(turn, ev) else "retrieved, not cited"
    st.text(f"{ev.get('document_name')} · page {ev.get('page') or '—'}{where}")
    st.caption(f"Retrieval rank {ev.get('rank')} · score {score_s} · {used} · passage {ev.get('chunk_id')}")
    with st.container(key=f"mr-src-{where_shown}-{ev.get('chunk_id')}-{id(turn)}"):
        st.text(ev.get("text") or "")


def _render_turn(turn) -> None:
    # Visitor-derived text (question, answer, passages, names) goes through
    # st.text or escaped markdown only; HTML here is static, server-written markup.
    with st.chat_message("user"):
        st.text(turn.question)
    overview = getattr(turn, "mode", "retrieval") == "overview"
    with st.chat_message("assistant"):
        if turn.refused:
            pill = status_pill("Insufficient evidence", "bad")
        elif overview:
            pill = status_pill("Overview", "neutral")
        else:
            pill = status_pill("Answer from cited passages", "ok")
        searched = getattr(turn, "searched", None) or []
        html_block(f'<div class="mr-chips">{pill}</div>')
        if searched:
            st.caption(f"Searched {len(searched)} document{'s' if len(searched) != 1 else ''}: "
                       + ", ".join(md_escape(s) for s in searched))
        if overview and not turn.refused:
            st.caption("Overview mode: positional selection, not relevance-ranked retrieval.")
        if turn.refused:
            st.warning("Insufficient evidence in the searched documents, so no answer is claimed. "
                       "Try naming a specific term or section, or search more documents.")
        cited = [ev for ev in (turn.evidence or []) if _is_cited(turn, ev)]
        numbers = {str(ev.get("chunk_id")): i for i, ev in enumerate(cited, start=1)}
        with st.container(key=f"mr-answer-{id(turn)}"):
            st.text(display_answer(turn.answer, numbers) or "—")
        if not turn.refused and not overview:
            st.caption("Extractive answer: sentences selected from your documents, not generated by an LLM. "
                       "[n] marks the source each sentence came from.")
        if cited:
            st.caption("Sources: open one to read the exact passage")
            cols = st.columns(min(len(cited), 3))
            for i, ev in enumerate(cited, start=1):
                with cols[(i - 1) % len(cols)].popover(_source_label(i, ev), use_container_width=True):
                    _passage(ev, turn, "cited")
        top = getattr(turn, "top_passage", None)
        if turn.evidence:
            label = "Overview sources" if overview else "All retrieved passages"
            with st.expander(f"{label} ({len(turn.evidence)})"):
                if top:
                    st.caption(rank1_caption(turn))
                if not overview:
                    st.caption("Ranked by retrieval score. Only passages marked as cited support the answer.")
                for ev in turn.evidence:
                    _passage(ev, turn, "all")
        elif top:
            st.caption(rank1_caption(turn))
            _passage(top, turn, "top")


SAMPLES_DIR = Path(__file__).resolve().parents[2] / "assets" / "samples"
SCOPE_KEY = "visitor_pdf_scope"
PENDING_KEY = "visitor_pdf_pending"
# Suggested first questions. Sample-specific ones appear only when that sample is loaded.
SAMPLE_QUESTIONS = {
    "northwind-employee-handbook.pdf": ["How many vacation days do employees get?",
                                        "What is the home office allowance?"],
    "checkout-outage-postmortem.pdf": ["What caused the checkout outage?",
                                       "How long was checkout unavailable?"],
}
GENERIC_QUESTION = "What is this document about?"


def _sample_files() -> list[SimpleNamespace]:
    """The bundled fictional sample PDFs, shaped like uploaded files."""
    return [SimpleNamespace(name=p.name, size=p.stat().st_size, getvalue=p.read_bytes)
            for p in sorted(SAMPLES_DIR.glob("*.pdf"))]


def _sel_key(doc_id: str) -> str:
    return f"visitor_pdf_sel_{doc_id}"


def _render_documents(ws: VisitorWorkspace) -> None:
    limits = ws.limits
    count = len(ws.documents)
    html_block('<div class="mr-ws-head"><span>Documents</span>'
               f'<span class="mr-ws-count">{count} of {limits.max_documents}</span></div>')
    slots = limits.max_documents - count
    full = slots <= 0
    try:
        uploaded = st.file_uploader(
            "Add PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"visitor_pdf_upload_{int(st.session_state.get(NONCE_KEY, 0))}",
            max_upload_size=limits.max_file_bytes // (1024 * 1024),
            disabled=full,
            label_visibility="collapsed",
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

    if not ws.documents:
        empty_state("No documents yet",
                    "Drop text-based PDFs above, or load two short fictional sample documents "
                    "(an employee handbook and an incident postmortem) to try it straight away.")
        samples = _sample_files()
        if samples and st.button("Load sample documents", key="visitor_pdf_samples", type="primary",
                                 use_container_width=True):
            _process_uploads(ws, samples[:slots])
    for doc in list(ws.documents.values()):
        key = _sel_key(doc.doc_id)
        if key not in st.session_state:
            st.session_state[key] = True  # a new document is searched by default
        with st.container(key=f"mr-doc-{doc.doc_id}"):
            st.text(doc.display_name)
            st.caption(
                f"Ready · {doc.page_count} page{'s' if doc.page_count != 1 else ''} · "
                f"{doc.chunk_count} passages · {doc.size_bytes / 1024:,.0f} KB"
                + (" · truncated to the demo limits" if doc.truncated else "")
            )
            pick, rm = st.columns([1.5, 1], vertical_alignment="center")
            pick.checkbox("Search this", key=key, help="Questions search only the ticked documents.")
            if rm.button("Remove", key=f"visitor_pdf_rm_{doc.doc_id}", use_container_width=True):
                ws.remove_document(doc.doc_id)
                st.session_state.pop(key, None)
                st.session_state[NOTICE_KEY] = [("info", "Document removed and deleted from memory.")]
                st.rerun()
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
                    with st.container(key=f"mr-preview-{doc.doc_id}"):
                        st.text(text or "(no text on this page)")

    if ws.documents or ws.chat:
        if st.button("Reset workspace", help="Delete all your documents and question history now.",
                     use_container_width=True):
            for doc_id in ws.documents:
                st.session_state.pop(_sel_key(doc_id), None)
            ws.reset()
            _next_uploader()
            st.session_state[NOTICE_KEY] = [("info", "All your documents and question history were deleted.")]
            st.rerun()
    limits = ws.limits
    st.caption(
        f"PDF only · up to {limits.max_file_bytes // (1024 * 1024)} MB each · {limits.max_documents} per "
        f"session · first {limits.max_pages} pages · text PDFs (no OCR). Uploads are temporary: kept in "
        f"memory for your session only, never saved or added to the NIST corpus, deleted after "
        f"{limits.idle_ttl_seconds // 60} idle minutes. Do not upload confidential or personal documents."
    )


def _search_scope(ws: VisitorWorkspace) -> list[str]:
    """The ticked documents (read after the document panel has rendered its checkboxes)."""
    scope = [d for d in ws.documents if st.session_state.get(_sel_key(d), True)]
    st.session_state[SCOPE_KEY] = scope
    return scope


def _suggestions(ws: VisitorWorkspace, scope: list[str]) -> list[str]:
    out = []
    for d in scope:
        out += SAMPLE_QUESTIONS.get(ws.documents[d].display_name, [])
    return out[:3] + [GENERIC_QUESTION]


def _ask_suggested(question: str) -> None:
    st.session_state[PENDING_KEY] = question


def _render_conversation(ws: VisitorWorkspace, scope: list[str]) -> None:
    limits = ws.limits
    n = len(ws.documents)
    hint = (f"Searching {len(scope)} of {n} document{'s' if n != 1 else ''}" if n else "")
    if ws.chat:
        hint += f" · {len(ws.chat)} question{'s' if len(ws.chat) != 1 else ''} so far"
    html_block(f'<div class="mr-ws-head"><span>Ask</span><span class="mr-ws-count">{esc(hint)}</span></div>')
    if ws.documents and not scope:
        st.warning(ERROR_MESSAGES["no_selection"])
    conversation = st.container()
    pending = st.session_state.pop(PENDING_KEY, None)
    typed = st.chat_input(
        "Ask a question about your PDFs" if ws.documents else "Add a PDF to start asking",
        max_chars=limits.max_question_chars,
        disabled=not ws.documents or not scope,
        key="visitor_pdf_question",
    )
    question = typed or (pending if scope else None)
    with conversation:
        if not ws.chat and not question:
            if not ws.documents:
                html_block(
                    '<div class="mr-ws-intro">'
                    '<div><b>1</b><span><strong>Add PDFs</strong>Drop up to three, or load the samples.</span></div>'
                    '<div><b>2</b><span><strong>Ask</strong>Plain-language questions about their content.'
                    '</span></div>'
                    '<div><b>3</b><span><strong>Check the sources</strong>Every answer links to the exact '
                    'passage and page it came from.</span></div></div>'
                )
                st.caption("Answers are extractive: sentences selected from your documents, not generated "
                           "by an LLM. If the documents do not support an answer, you are told so.")
            elif scope:
                st.caption("Try one of these, or type your own question below.")
                for i, q in enumerate(_suggestions(ws, scope)):
                    st.button(q, key=f"visitor_pdf_suggest_{i}", on_click=_ask_suggested, args=(q,))
        for turn in ws.chat:
            _render_turn(turn)
    if question:
        with conversation:
            try:
                with st.spinner("Searching your documents for evidence…"):
                    turn = ws.ask(question, scope)
                _render_turn(turn)
            except VisitorPdfError as exc:
                st.error(exc.message)
            except Exception as exc:
                _category, message = classify_query_error(exc)
                st.error(message)


def render() -> None:
    if not pdf_support_available():
        st.error(ERROR_MESSAGES["unavailable"])
        return
    ws = get_workspace()
    _show_notice()
    left, right = st.columns([1, 1.9], gap="large")
    with left, st.container(key="mr-ws-docs"):
        _render_documents(ws)
    scope = _search_scope(ws)
    with right, st.container(key="mr-ws-chat"):
        _render_conversation(ws, scope)


