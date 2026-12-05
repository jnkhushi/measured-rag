"""Knowledge Base page: corpus overview, source documents and a chunk inspector."""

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
from app.ui.theme import (
    chip,
    esc,
    html_block,
    kpi_card,
    kpi_row,
    kv_grid,
    section_title,
    status_pill,
)

CHUNK_DISPLAY_CAP = 200


def _store_chunks(store) -> list[dict[str, Any]]:
    try:
        return store.all_chunks()
    except Exception:
        return []


def _link(url: Any) -> str:
    text = "" if url in (None, "") else str(url)
    if not text:
        return "—"
    if text.lower().startswith(("https://", "http://")):
        return f'<a href="{esc(text)}" target="_blank" rel="noopener noreferrer">{esc(text)}</a>'
    return esc(text)


def _source_card(s: dict[str, Any], chunk_count: int, *, read_only: bool) -> str:
    sid = s.get("id") or "(unknown id)"
    title = s.get("title") or "Untitled source"
    raw_fmt = str(s.get("format") or "doc").lower()
    fmt = {"markdown": "MD", "text": "TXT", "plaintext": "TXT", "yaml": "YML"}.get(raw_fmt, raw_fmt.upper()[:4])
    indexed = status_pill(f"{chunk_count} chunks indexed", "ok") if chunk_count else status_pill("Not indexed", "warn")
    meta = [
        ("Version", s.get("version")),
        ("Published", s.get("publication_date")),
        ("Format", s.get("format")),
    ]
    sub = "".join(
        f'<span>{esc(k)} <b style="color:var(--mr-text);font-weight:550;">{esc(v)}</b></span>'
        for k, v in meta
        if v not in (None, "")
    )
    pairs: list[tuple[str, Any]] = [("License / terms", s.get("license_or_terms"))]
    if not read_only:
        pairs.append(("Local path", s.get("local_path")))
    details = kv_grid(pairs, code_keys=("Local path",))
    url_row = (
        '<div class="mr-kv" style="margin-top:0.55rem;"><div class="k">Source URL</div>'
        f'<div class="v">{_link(s.get("source_url"))}</div></div>'
    )
    notes = (
        f'<details class="mr-details"><summary>Notes</summary><div class="mr-doc-note">{esc(s.get("notes"))}</div></details>'
        if s.get("notes")
        else ""
    )
    return (
        '<div class="mr-doc">'
        f'<div class="mr-doc-icon">{esc(fmt)}</div>'
        "<div style=\"min-width:0;\">"
        f'<div class="mr-doc-title">{esc(title)}</div>'
        f'<div class="mr-doc-sub">{chip(sid)}{sub}</div>'
        f'{url_row}<div style="margin-top:0.45rem;">{details}</div>{notes}'
        "</div>"
        f'<div class="mr-doc-side">{indexed}</div>'
        "</div>"
    )


def _render_sources(manifest_sources, chunks, store, doc_ids, *, read_only: bool) -> None:
    counts: dict[str, int] = {}
    for c in chunks:
        did = c.get("document_id")
        if did:
            counts[did] = counts.get(did, 0) + 1

    if not manifest_sources:
        section_title("Sources")
        st.info("Manifest sources unavailable; showing indexed source records from the store.")
        try:
            srcs = [store.get_source(d) for d in doc_ids]
        except Exception:
            srcs = []
        for s in [x for x in srcs if x]:
            st.json(s)
        return

    section_title("Sources", f"{len(manifest_sources)} source record(s) in manifest")
    doc_filter = st.text_input(
        "Search documents",
        "",
        key="kb_doc_search",
        placeholder="Filter by id, title, or source URL…",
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
                *(() if read_only else ("local_path",)),
                "notes",
            )
        ).lower()
        if not q or q in blob:
            filtered.append(s)

    if not filtered:
        st.info("No documents match the current filter.")
        return
    html_block("".join(_source_card(s, counts.get(str(s.get("id")), 0), read_only=read_only) for s in filtered))


def _preview(text: Any, limit: int = 120) -> str:
    flat = " ".join(str(text or "").split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def _render_chunks(chunks, doc_ids, *, read_only: bool) -> None:
    section_title("Chunk inspector", "Select a row to inspect its text and metadata")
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
        hay = f"{c.get('id', '')} {c.get('document_id', '')} {c.get('text', '')}".lower()
        return q in hay

    matches = [c for c in chunks if _match(c)]
    st.caption(
        f"Showing {min(len(matches), CHUNK_DISPLAY_CAP)} of {len(matches)} matching chunk(s) "
        f"(display capped at {CHUNK_DISPLAY_CAP})."
    )
    if not matches:
        st.info("No chunks match the current filters.")
        return

    shown = matches[:CHUNK_DISPLAY_CAP]
    multi_doc = len({c.get("document_id") for c in shown}) > 1
    rows = []
    for c in shown:
        meta = c.get("metadata") or {}
        start, end = meta.get("start_char"), meta.get("end_char")
        row: dict[str, Any] = {"#": meta.get("chunk_index"), "Chunk ID": c.get("id", "—")}
        if multi_doc:
            row["Document"] = c.get("document_id", "—")
        row["Chars"] = f"{start}–{end}" if start is not None or end is not None else "—"
        row["Preview"] = _preview(c.get("text")) or "No preview available."
        rows.append(row)

    event = st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        height=min(38 + 35 * len(rows), 320),
        key="kb_chunk_table",
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "#": st.column_config.NumberColumn("#", format="%d", width=50),
            "Chunk ID": st.column_config.TextColumn("Chunk ID", width="medium"),
            "Document": st.column_config.TextColumn("Document", width="small"),
            "Chars": st.column_config.TextColumn("Chars", width="small"),
            "Preview": st.column_config.TextColumn("Preview", width="large"),
        },
    )
    selected = 0
    try:
        sel_rows = list(event.selection.rows)  # type: ignore[union-attr]
        if sel_rows and 0 <= int(sel_rows[0]) < len(shown):
            selected = int(sel_rows[0])
    except Exception:
        selected = 0

    c = shown[selected]
    meta = c.get("metadata") or {}
    cid, did = c.get("id", "—"), c.get("document_id", "—")
    start, end = meta.get("start_char"), meta.get("end_char")
    text = c.get("text") or ""
    with st.container(key="mr-panel-chunk"):
        html_block(
            '<div class="mr-strat-head" style="margin-bottom:0.6rem;">'
            f'<div class="mr-chips">{chip(cid)}{chip(did, grey=True)}</div>'
            f'{status_pill("Selected" if selected else "First match", "neutral", dot=False)}</div>'
            + kv_grid(
                [
                    ("Chunk index", meta.get("chunk_index")),
                    ("Char range", f"{start}–{end}" if start is not None or end is not None else "—"),
                    ("Length", f"{len(text):,} characters"),
                ]
            )
        )
        st.code(text, language="markdown", wrap_lines=True)
        with st.expander("Chunk metadata", expanded=False):
            st.json({k: v for k, v in meta.items() if k != "local_path"} if read_only else meta)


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

    read_only = is_read_only(paths)
    manifest_sources, m_err = load_manifest_sources(paths.manifest_path)
    chunks = _store_chunks(store)
    doc_ids = sorted({c.get("document_id") for c in chunks if c.get("document_id")})

    section_title("Corpus overview")
    avg = (sum(len(str(c.get("text") or "")) for c in chunks) / len(chunks)) if chunks else 0
    kpi_row(
        [
            kpi_card("Indexed documents", len(doc_ids)),
            kpi_card("Indexed chunks", len(chunks), f"≈ {avg:,.0f} characters per chunk" if chunks else ""),
            kpi_card("Embedding model", store.embedding_model_id, mono=True),
            kpi_card("Embedding dimension", store.embedding_dimension),
        ]
    )
    if read_only:
        st.caption(f"Public read-only demo · {corpus_label(paths)}")
    if m_err:
        st.caption(f"Manifest note: {m_err}")

    _render_sources(manifest_sources, chunks, store, doc_ids, read_only=read_only)
    _render_chunks(chunks, doc_ids, read_only=read_only)
