"""Knowledge Base page."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.ui.data import (
    corpus_label,
    index_status,
    is_read_only,
    load_app_paths,
    load_manifest_sources,
    load_store,
)
from app.ui.theme import section_title, status_pill


def _store_chunks(store) -> list[dict[str, Any]]:
    try:
        return store.all_chunks()
    except Exception:
        return []


def _kv(label: str, value: Any) -> str:
    v = "—" if value in (None, "") else str(value)
    return f'<div class="k">{label}</div><div class="v">{v}</div>'


def render() -> None:
    paths = load_app_paths()
    status = index_status(paths.index_path)

    if not status.get("loadable"):
        st.error(status.get("error") or "Index unavailable.")
        if status.get("is_temp_path"):
            st.warning(
                "Configured index points to a TEMP location and is currently unavailable. "
                "This UI will not silently create a replacement index."
            )
        st.info("Provide an available, compatible local index path in config to browse documents and chunks.")
        return

    store, err = load_store(paths.index_path)
    if store is None:
        st.error(err or "Failed to load index.")
        return

    manifest_sources, m_err = load_manifest_sources(paths.manifest_path)
    chunks = _store_chunks(store)
    doc_ids = sorted({c.get("document_id") for c in chunks if c.get("document_id")})

    section_title("Corpus overview")
    if is_read_only(paths):
        st.caption(f"Public read-only demo · {corpus_label(paths)}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Indexed documents", len(doc_ids))
    c2.metric("Indexed chunks", len(chunks))
    c3.metric("Embedding", f"{store.embedding_model_id} ({store.embedding_dimension}d)")
    if m_err:
        st.caption(f"Manifest note: {m_err}")

    # Documents
    section_title("Documents")
    if manifest_sources:
        f1, f2 = st.columns([3, 2])
        with f1:
            doc_filter = st.text_input(
                "Search documents",
                "",
                key="kb_doc_search",
                placeholder="Filter by id, title, or source URL…",
            )
        with f2:
            st.markdown(
                f'<div class="small-note" style="padding-top:2.1rem;">{len(manifest_sources)} source record(s) in manifest</div>',
                unsafe_allow_html=True,
            )
        q = doc_filter.strip().lower()
        filtered = []
        for s in manifest_sources:
            blob = " ".join(
                str(s.get(k, ""))
                for k in (
                    "id",
                    "title",
                    "source_url",
                    "publication_date",
                    "version",
                    "license_or_terms",
                    *(() if is_read_only(paths) else ("local_path",)),
                    "notes",
                )
            ).lower()
            if not q or q in blob:
                filtered.append(s)

        if not filtered:
            st.info("No documents match the current filter.")
        for s in filtered:
            sid = s.get("id", "(unknown id)")
            title = s.get("title") or "Untitled source"
            with st.expander(f"{sid} — {title}", expanded=False):
                left, right = st.columns(2)
                with left:
                    st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.35rem;">Identity & location</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="mr-kv">'
                        + _kv("Source ID", s.get("id"))
                        + _kv("Title", s.get("title"))
                        + _kv("Format", s.get("format"))
                        + ("" if is_read_only(paths) else _kv("Local path", s.get("local_path")))
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                with right:
                    st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.35rem;">Provenance</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="mr-kv">'
                        + _kv("Source URL", s.get("source_url"))
                        + _kv("Publication date", s.get("publication_date"))
                        + _kv("Version", s.get("version"))
                        + _kv("License / terms", s.get("license_or_terms"))
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                if s.get("notes"):
                    st.markdown('<div class="mr-divider"></div>', unsafe_allow_html=True)
                    st.caption(str(s.get("notes")))
    else:
        st.info("Manifest sources unavailable; showing indexed source records from the store.")
        try:
            srcs = [store.get_source(d) for d in doc_ids]
        except Exception:
            srcs = []
        for s in [x for x in srcs if x]:
            st.json(s)

    # Chunks
    section_title("Chunk inspection")
    fc1, fc2 = st.columns([3, 2])
    with fc1:
        search = st.text_input(
            "Search chunks",
            "",
            key="kb_chunk_search",
            placeholder="Search by chunk id, document id, or text…",
        )
    with fc2:
        doc_sel = st.selectbox("Filter by document", options=["(all)"] + doc_ids, index=0)
    q = search.strip().lower()

    def _match(c: dict[str, Any]) -> bool:
        if doc_sel != "(all)" and c.get("document_id") != doc_sel:
            return False
        if not q:
            return True
        hay = f"{c.get('id','')} {c.get('document_id','')} {c.get('text','')}".lower()
        return q in hay

    matches = [c for c in chunks if _match(c)]
    st.markdown(
        f'<div class="small-note">Showing {min(len(matches), 200)} of {len(matches)} matching chunk(s) (display capped at 200).</div>',
        unsafe_allow_html=True,
    )

    if not matches:
        st.info("No chunks match the current filters.")
        return

    for c in matches[:200]:
        meta = c.get("metadata") or {}
        cid = c.get("id", "—")
        did = c.get("document_id", "—")
        start = meta.get("start_char")
        end = meta.get("end_char")
        preview_src = " ".join(str(c.get("text") or "").split())
        preview = preview_src[:140] + ("…" if len(preview_src) > 140 else "")
        label = f"{cid}  ·  {did}  ·  chars {start}–{end}"
        with st.expander(label, expanded=False):
            st.markdown(
                f'<div class="small-note" style="margin-bottom:0.5rem;">{preview or "No preview available."}</div>',
                unsafe_allow_html=True,
            )
            i1, i2 = st.columns([1, 1])
            with i1:
                st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.3rem;">Identifiers</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="mr-kv">'
                    + _kv("Chunk ID", cid)
                    + _kv("Document ID", did)
                    + _kv("Chunk index", meta.get("chunk_index"))
                    + _kv("Char range", f"{start}–{end}" if start is not None or end is not None else "—")
                    + "</div>",
                    unsafe_allow_html=True,
                )
            with i2:
                st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.3rem;">Metadata</div>', unsafe_allow_html=True)
                st.json({k: v for k, v in meta.items() if k != "local_path"} if is_read_only(paths) else meta)
            st.markdown('<div class="mr-kpi-label" style="margin:0.4rem 0 0.25rem 0;">Text</div>', unsafe_allow_html=True)
            st.code(c.get("text") or "", language="markdown")

