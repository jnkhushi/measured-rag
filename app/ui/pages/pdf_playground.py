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
# What the evidence panel shows: (id of the turn, chunk id), set by the source buttons.
FOCUS_KEY = "visitor_pdf_focus"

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
                f"{doc.chunk_count} passage{'s' if doc.chunk_count != 1 else ''} indexed.")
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
            "marked as cited in the evidence panel.")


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


def drop_heading(sentence: str, passage: str) -> str:
    """Hide an all-capitals section heading glued to a quoted sentence (display only).

    Removed only when the passage has that heading on its own line, or numbered at the
    start of a line.
    """
    m = re.match(r"((?:[A-Z][A-Z&/'-]+ )+)(?=[A-Z0-9])", sentence)
    if not m:
        return sentence
    name = re.escape(m.group(1).strip())
    found = re.search(rf"(?m)^[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]+{name}\b|{name}[ \t]*$)", passage)
    return sentence[m.end():] if found else sentence


def tidy_answer(turn) -> str:
    """The turn's answer with glued section headings hidden; every other word is unchanged."""
    texts = {str(e.get("chunk_id")): str(e.get("text") or "") for e in (turn.evidence or [])}
    out = []
    for line in (turn.answer or "").splitlines():
        m = _CHUNK_MARK.search(line)
        if m and line.startswith("- "):
            line = "- " + drop_heading(line[2:], texts.get(m.group(1), ""))
        out.append(line)
    return "\n".join(out)


def cited_sentences(answer: str, chunk_id: str) -> list[str]:
    """The answer's sentences that cite ``chunk_id``, without list marks or citation marks."""
    return [_CHUNK_MARK.sub("", ln).removeprefix("- ").strip() for ln in (answer or "").splitlines()
            if chunk_id in _CHUNK_MARK.findall(ln)]


def split_passage(text: str, sentences: list[str]) -> list[tuple[str, bool]]:
    """Split a passage into (text, quoted in the answer) parts; whitespace may differ, words may not."""
    spans = []
    for s in sentences:
        words = s.split()
        m = re.search(r"\s+".join(map(re.escape, words)), text) if words else None
        if m:
            spans.append(m.span())
    parts: list[tuple[str, bool]] = []
    pos = 0
    for start, end in sorted(spans):
        if start < pos:
            continue
        parts += [(text[pos:start], False), (text[start:end], True)]
        pos = end
    return [(t, hit) for t, hit in [*parts, (text[pos:], False)] if t.strip()]


def _source_label(n: int, ev: dict) -> str:
    # Button and popover labels are markdown: the visitor-derived name is escaped.
    # The page comes first so it stays visible on narrow screens even if a long name wraps.
    return f"[{n}] p. {ev.get('page') or '—'} · {md_escape(ev.get('document_name'))}"


def _passage(ev: dict, turn, where_shown: str, number: int | None = None) -> None:
    """One retrieved passage: source, page, text (quoted sentences marked) and retrieval details."""
    score = ev.get("score")
    score_s = f"{score:.4f}" if isinstance(score, (int, float)) else "—"
    cid = str(ev.get("chunk_id"))
    uid = f"{where_shown}-{cid}-{id(turn)}"
    cited = _is_cited(turn, ev)
    where = f", section {ev.get('section')}" if ev.get("section") else ""
    with st.container(key=f"mr-{'src' if where_shown == 'all' else 'passage'}-{uid}"):
        with st.container(key=f"mr-srcname-{uid}"):
            st.text((f"[{number}] " if number else "") + str(ev.get("document_name")))
        st.caption(f"Page {ev.get('page') or '—'}{md_escape(where)} · "
                   + ("cited in the answer" if cited else "retrieved, not cited"))
        quotes = cited_sentences(tidy_answer(turn), cid) if cited else []
        for i, (text, hit) in enumerate(split_passage(str(ev.get("text") or ""), quotes)):
            if hit:
                with st.container(key=f"mr-hit-{i}-{uid}"):
                    st.text(text.strip(), width="stretch")
            else:
                st.text(text.strip())
        st.caption(f"Retrieval rank {ev.get('rank')} · score {score_s} · passage {cid}")


def _cited_passages(turn) -> list[dict]:
    return [ev for ev in (turn.evidence or []) if _is_cited(turn, ev)]


def _focus(turn, chunk_id: str = "") -> None:
    st.session_state[FOCUS_KEY] = (id(turn), chunk_id)


def _focused(ws: VisitorWorkspace) -> tuple[object | None, str]:
    """The turn and passage in the evidence panel: the visitor's choice, else the latest answer."""
    if not ws.chat:
        return None, ""
    turn_id, chunk_id = st.session_state.get(FOCUS_KEY) or (None, "")
    turn = next((t for t in ws.chat if id(t) == turn_id), ws.chat[-1])
    ids = [str(e.get("chunk_id")) for e in _cited_passages(turn)]
    return turn, chunk_id if chunk_id in ids else (ids[0] if ids else "")


def _render_turn(turn, focus: tuple[object | None, str]) -> None:
    # Visitor-derived text (question, answer, passages, names) goes through
    # st.text or escaped markdown only; HTML here is static, server-written markup.
    tid = id(turn)
    in_panel = focus[0] is turn
    overview = getattr(turn, "mode", "retrieval") == "overview"
    searched = getattr(turn, "searched", None) or []
    cited = _cited_passages(turn)
    numbers = {str(ev.get("chunk_id")): i for i, ev in enumerate(cited, start=1)}
    with st.container(key=f"mr-turn-{tid}"):
        with st.container(key=f"mr-q-{tid}"):
            st.text(turn.question)
        if turn.refused:
            pill = status_pill("Insufficient evidence", "warn")
        elif overview:
            pill = status_pill("Document overview", "neutral")
        else:
            pill = status_pill("Answered from cited passages", "ok")
        html_block(f'<div class="mr-chips">{pill}</div>')
        if turn.refused:
            with st.container(key=f"mr-noanswer-{tid}"):
                html_block('<div class="mr-refuse"><b>No answer is claimed.</b> The searched documents do not '
                           "cover this question. Try a specific term or section, or search more documents.</div>")
                st.text(display_answer(turn.answer, numbers) or "—")
        else:
            with st.container(key=f"mr-answer-{tid}"):
                for line in (display_answer(tidy_answer(turn), numbers) or "—").splitlines():
                    if line.startswith("- "):
                        st.text(line[2:])
                    elif line.strip():
                        st.caption(md_escape(line))  # overview: which section the sentences come from
        if cited:
            # Wide screens: a list of references that drives the evidence panel. Narrow screens (where the panel
            # moves below the conversation) show popovers instead; the stylesheet picks one.
            with st.container(key=f"mr-cites-{tid}"):
                for i, ev in enumerate(cited, start=1):
                    cid = str(ev.get("chunk_id"))
                    st.button(_source_label(i, ev), key=f"visitor_pdf_cite_{tid}_{i}",
                              type="primary" if in_panel and focus[1] == cid else "secondary",
                              on_click=_focus, args=(turn, cid))
            with st.container(key=f"mr-citepop-{tid}", horizontal=True, gap="small"):
                for i, ev in enumerate(cited, start=1):
                    with st.popover(_source_label(i, ev)):
                        _passage(ev, turn, "cited", i)
        elif turn.evidence and not in_panel:
            st.button("Show the passages found", key=f"visitor_pdf_cite_{tid}_0", on_click=_focus, args=(turn,))
        notes = []
        if searched:
            notes.append(f"Searched {len(searched)} document{'s' if len(searched) != 1 else ''}: "
                         + ", ".join(md_escape(s) for s in searched) + ".")
        if overview and not turn.refused:
            notes.append("Overview mode: positional selection, not relevance-ranked retrieval.")
        elif not turn.refused:
            notes.append("Sentences are copied from your documents, not written by a language model.")
        if notes:
            st.caption(" ".join(notes))


def _render_evidence(ws: VisitorWorkspace) -> None:
    """The evidence panel: the selected citation on its page, then everything that was retrieved."""
    turn, chunk_id = _focused(ws)
    cited = _cited_passages(turn) if turn else []
    total = len(turn.evidence or []) if turn else 0
    count = f"{len(cited)} cited of {total} retrieved" if turn else ""
    html_block(f'<div class="mr-ws-head"><span>Evidence</span><span class="mr-ws-count">{esc(count)}</span></div>')
    if turn is None:
        empty_state("Sources appear here",
                    "When you ask a question, the passage behind the answer opens here with its document, "
                    "its page and the quoted sentence marked.")
        return
    overview = getattr(turn, "mode", "retrieval") == "overview"
    st.caption(f"For: {md_escape(turn.question)}")
    if cited:
        ids = [str(e.get("chunk_id")) for e in cited]
        at = ids.index(chunk_id)
        if len(cited) > 1:
            with st.container(horizontal=True, vertical_alignment="center", key="mr-ws-step"):
                st.button("Previous", key="visitor_pdf_prev", disabled=at == 0, on_click=_focus,
                          args=(turn, ids[max(at - 1, 0)]))
                st.button("Next", key="visitor_pdf_next", disabled=at == len(ids) - 1, on_click=_focus,
                          args=(turn, ids[min(at + 1, len(ids) - 1)]))
                st.caption(f"Source {at + 1} of {len(ids)}")
        _passage(cited[at], turn, "panel", at + 1)
    top = getattr(turn, "top_passage", None)
    if turn.evidence:
        label = "Overview sources" if overview else "All retrieved passages"
        with st.expander(f"{label} ({total})", expanded=not cited):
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
    html_block('<div class="mr-ws-head"><span>Library</span>'
               f'<span class="mr-ws-count">{count} of {limits.max_documents}</span></div>')
    _show_notice()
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
                    "Add a PDF above, or load two short fictional samples: an employee handbook and an "
                    "incident postmortem.")
        samples = _sample_files()
        if samples and st.button("Load sample documents", key="visitor_pdf_samples", type="primary",
                                 use_container_width=True):
            _process_uploads(ws, samples[:slots])
    for doc in list(ws.documents.values()):
        key = _sel_key(doc.doc_id)
        if key not in st.session_state:
            st.session_state[key] = True  # a new document is searched by default
        with st.container(key=f"mr-doc-{doc.doc_id}"):
            with st.container(key=f"mr-docname-{doc.doc_id}"):
                st.text(doc.display_name)
            st.caption(
                f"Ready · {doc.page_count} page{'s' if doc.page_count != 1 else ''} · "
                f"{doc.chunk_count} passage{'s' if doc.chunk_count != 1 else ''} · {max(1, round(doc.size_bytes / 1024)):,} KB"
                + (" · truncated to the demo limits" if doc.truncated else "")
            )
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                st.checkbox("Search this", key=key, help="Questions search only the ticked documents.")
                remove = st.button("Remove", key=f"visitor_pdf_rm_{doc.doc_id}", type="tertiary")
            if remove:
                ws.remove_document(doc.doc_id)
                st.session_state.pop(key, None)
                st.session_state[NOTICE_KEY] = [("info", "Document removed and deleted from memory, with the answers that quoted it.")]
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
            st.session_state.pop(FOCUS_KEY, None)
            ws.reset()
            _next_uploader()
            st.session_state[NOTICE_KEY] = [("info", "All your documents and question history were deleted.")]
            st.rerun()
    st.caption(
        f"Text PDFs only, no OCR. Up to {limits.max_documents} per session, "
        f"{limits.max_file_bytes // (1024 * 1024)} MB each, first {limits.max_pages} pages."
    )
    st.caption(
        "Uploads are temporary: kept in memory for your session only, never saved or added to the NIST "
        f"corpus, and deleted after {limits.idle_ttl_seconds // 60} idle minutes. Do not upload confidential "
        "or personal documents."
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


def _render_intro(ws: VisitorWorkspace, scope: list[str]) -> None:
    if not ws.documents:
        html_block(
            '<div class="mr-ws-open"><h2>Add a document, then ask it something</h2>'
            "<p>Answers are extractive: sentences copied from your PDFs and cited to the page, not written by "
            "a language model. If the documents do not cover a question, you are told so.</p></div>"
            '<div class="mr-ws-intro">'
            "<div><strong>Add PDFs</strong><span>Up to three, or the two samples in the library.</span></div>"
            "<div><strong>Ask</strong><span>One plain question at a time, about what the text says.</span></div>"
            "<div><strong>Check the source</strong><span>The quoted sentence is marked on its page.</span></div>"
            "</div>"
        )
    elif scope:
        html_block('<div class="mr-ws-open"><h2>What do you want to check?</h2>'
                   "<p>Ask about what the documents say. You get sentences copied from them, each cited to its "
                   "page, or a clear statement that the evidence is missing.</p></div>")
        with st.container(key="mr-suggest"):
            for i, q in enumerate(_suggestions(ws, scope)):
                st.button(q, key=f"visitor_pdf_suggest_{i}", on_click=_ask_suggested, args=(q,))


def _render_conversation(ws: VisitorWorkspace, scope: list[str]) -> None:
    limits = ws.limits
    n = len(ws.documents)
    hint = (f"Searching {len(scope)} of {n} document{'s' if n != 1 else ''}" if n else "")
    html_block(f'<div class="mr-ws-head"><span>Questions</span><span class="mr-ws-count">{esc(hint)}</span></div>')
    if ws.documents and not scope:
        st.warning(ERROR_MESSAGES["no_selection"])
    pending = st.session_state.pop(PENDING_KEY, None)
    typed = st.chat_input(
        "Ask a question about your PDFs" if ws.documents else "Add a PDF to start asking",
        max_chars=limits.max_question_chars,
        disabled=not ws.documents or not scope,
        key="visitor_pdf_question",
    )
    question = typed or (pending if scope else None)
    if question:
        st.session_state.pop(FOCUS_KEY, None)  # the panel follows the newest answer
    # Newest answer first, directly under the question box and level with its evidence.
    fresh = st.container()
    if not ws.chat and not question:
        _render_intro(ws, scope)
    focus = (None, "") if question else _focused(ws)
    for turn in reversed(ws.chat):
        _render_turn(turn, focus)
    if not question:
        return
    with fresh:
        try:
            with st.spinner("Searching your documents for evidence…"):
                turn = ws.ask(question, scope)
            _render_turn(turn, _focused(ws))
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
    with st.container(key="mr-ws-grid"):
        left, middle, right = st.columns([1, 2, 1.35], gap=None)
        with left, st.container(key="mr-ws-docs"):
            _render_documents(ws)
        scope = _search_scope(ws)
        with middle, st.container(key="mr-ws-chat"):
            _render_conversation(ws, scope)
        with right, st.container(key="mr-ws-evidence"):
            _render_evidence(ws)
