"""MEASURED RAG — Retrieval Intelligence & Benchmarking Platform (Streamlit UI)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure src/ is importable when running `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from app.ui.data import (  # noqa: E402
    clear_caches,
    corpus_label,
    index_status,
    is_read_only,
    load_app_paths,
    public_safe_text,
)
from app.ui.pages import (  # noqa: E402
    ask_documents,
    benchmark_lab,
    dashboard,
    document_management,
    explore_reliability,
    knowledge_base,
)
from app.ui.theme import (  # noqa: E402
    APP_NAME,
    APP_SUBTITLE,
    APP_TITLE,
    REPO_URL,
    esc,
    html_block,
    inject_theme,
    page_header,
    start_at_top,
    status_pill,
)
from measured_rag.deployment import DeploymentConfigError, DeploymentModeError  # noqa: E402
from measured_rag.security import redact_sensitive_text  # noqa: E402
from measured_rag.startup import run_startup_checks  # noqa: E402

HOME_PAGE = "Home"
NAV_KEY = "mr_nav"

# Local workspace: every page, including the write-capable local tools.
PAGE_OPTIONS = {
    "Home": HOME_PAGE,
    "Explore Reliability": "Explore Reliability",
    "Ask Documents": "Ask Documents",
    "Knowledge Base": "Knowledge Base",
    "Document Management": "Document Management",
    "Benchmark Lab": "Benchmark Lab",
    "Dashboard": "Dashboard",
}
PAGE_RENDERERS = {
    "Dashboard": dashboard.render,
    "Knowledge Base": knowledge_base.render,
    "Document Management": document_management.render,
    "Ask Documents": ask_documents.render,
    "Benchmark Lab": benchmark_lab.render,
    "Explore Reliability": explore_reliability.render,
}
# Public demo only: a separate, visitor-isolated temporary workspace. It never
# touches the NIST index or the local document-management store.
PUBLIC_PDF_LABEL = "AI Workspace"
PUBLIC_PDF_PAGE = "AI Workspace"
NIST_PAGE = "NIST corpus"
# Public demo: a top navigation with the two journeys first, then the read-only NIST
# reference corpus (ask, documents, index health in one page). The local-only write
# tools (Document Management, Benchmark Lab) are not offered.
PUBLIC_PAGE_OPTIONS = {
    "Home": HOME_PAGE,
    PUBLIC_PDF_LABEL: PUBLIC_PDF_PAGE,
    "Explore Reliability": "Explore Reliability",
    "NIST corpus": NIST_PAGE,
}

# One-line purpose of each page, shown under its title.
PAGE_DESCRIPTIONS = {
    "Dashboard": "Index health and the latest retrieval benchmark at a glance.",
    "Knowledge Base": "Source documents in the index, their provenance, and the chunks retrieval searches.",
    "Document Management": "Upload, version and delete documents in the application-managed index.",
    "Ask Documents": "Ask a question and get an extractive answer grounded in retrieved, cited passages.",
    "Benchmark Lab": "Compare Dense, BM25 and Hybrid RRF retrieval on a labelled evaluation set.",
    "Explore Reliability": "What the published NIST-only evaluations measure, how strategies compare, and "
    "the evidence behind every number.",
    PUBLIC_PDF_PAGE: "Upload your own PDFs, ask questions and inspect the cited evidence, in a temporary "
    "workspace private to your session.",
}


def page_options(read_only: bool) -> dict[str, str]:
    return dict(PUBLIC_PAGE_OPTIONS if read_only else PAGE_OPTIONS)


def _go(page: str, read_only: bool) -> None:
    """Navigate (button callback): select the sidebar entry for ``page``."""
    label = next((k for k, v in page_options(read_only).items() if v == page), None)
    if label is not None:
        st.session_state[NAV_KEY] = label


def render_page(page: str, read_only: bool) -> None:
    if page == HOME_PAGE:
        from app.ui.pages import home

        home.render(lambda p: _go(p, read_only),
                    workspace_page=PUBLIC_PDF_PAGE if read_only else "Ask Documents",
                    corpus_page=NIST_PAGE if read_only else "Knowledge Base", read_only=read_only)
        return
    if page == PUBLIC_PDF_PAGE:
        if not read_only:  # never reachable outside the public demo
            st.error("This page is available only in the public demo.")
            return
        from app.ui.pages import pdf_playground

        pdf_playground.render()
        return
    if page == NIST_PAGE:
        with st.container(key="mr-corpus"):
            ask, docs, health = st.tabs(["Ask the corpus", "Documents", "Index health"])
            with ask:
                ask_documents.render()
            with docs:
                knowledge_base.render()
            with health:
                dashboard.render()
        return
    if read_only and page in {"Document Management", "Benchmark Lab"}:
        st.error("This page is available only in the local workspace.")
        return
    PAGE_RENDERERS[page]()


PUBLIC_SUBTITLES = {
    PUBLIC_PDF_PAGE: "Ask your PDFs a question. Read the answer next to the exact passage it came from.",
    "Explore Reliability": "How often does it find the right passage, cite it correctly and refuse when it "
    "should? Every published result, down to the individual question.",
    NIST_PAGE: "The read-only NIST reference corpus the published evaluations were measured on.",
}


def _public_shell(paths) -> None:
    """Public demo layout: a top navigation bar instead of the local sidebar."""
    options = page_options(True)
    if st.session_state.get(NAV_KEY) not in options:
        st.session_state[NAV_KEY] = next(iter(options))
    html_block('<style>section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],'
               '[data-testid="stExpandSidebarButton"] { display: none !important; }</style>')
    with st.container(key="mr-topbar", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        html_block('<div class="mr-brand"><div class="mr-brand-mark"></div>'
                   f'<div class="mr-brand-name">{esc(APP_NAME)}</div></div>')
        selected = st.radio("Navigation", list(options), key=NAV_KEY, horizontal=True,
                            label_visibility="collapsed", width="content")
        html_block(f'<div class="mr-toplink"><a href="{esc(REPO_URL)}" target="_blank" '
                   'rel="noopener noreferrer">View source</a></div>')
    page = options[selected]
    start_at_top(page)
    if page != HOME_PAGE:
        html_block(
            '<div class="mr-pagehead">'
            f'<h1 class="mr-pagetitle">{esc(page)}</h1>'
            f'<p class="mr-pagesub">{esc(PUBLIC_SUBTITLES.get(page, ""))}</p></div>'
        )
    render_page(page, True)
    html_block(
        f'<div class="mr-footer"><span>Reference corpus: {esc(corpus_label(paths))}, read-only and '
        "hash-verified. PDFs you upload stay in memory for your session only and are then deleted.</span>"
        f'<span><a href="{esc(REPO_URL)}" target="_blank" rel="noopener noreferrer">GitHub</a>'
        f'<a href="{esc(REPO_URL)}#readme" target="_blank" rel="noopener noreferrer">Documentation</a>'
        f'<a href="{esc(REPO_URL)}/blob/main/docs/architecture.md" target="_blank" rel="noopener noreferrer">'
        "Architecture</a>"
        "</span></div>"
    )


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
        page_icon=":material/plagiarism:",
        layout="wide",
        initial_sidebar_state="auto",  # open on desktop, collapsed on narrow screens
    )
    inject_theme()

    startup_checks = run_startup_checks()
    startup_failures = [c for c in startup_checks if c.status == "FAIL"]
    if startup_failures:
        st.error(
            "Startup validation failed: "
            + "; ".join(
                f"{c.name}: {public_safe_text(redact_sensitive_text(c.message))}" for c in startup_failures
            )
        )
        return
    try:
        paths = load_app_paths()
    except (DeploymentConfigError, DeploymentModeError) as exc:
        # Fail safely: no fallback to another corpus or configuration.
        st.error(f"Startup validation failed: {exc}")
        return
    status = index_status(paths.index_path)

    read_only = is_read_only(paths)
    if read_only:
        _public_shell(paths)
        return
    with st.sidebar:
        html_block(
            '<div class="mr-brand"><div class="mr-brand-mark"></div><div>'
            f'<div class="mr-brand-name">{esc(APP_NAME)}</div>'
            '<div class="mr-brand-sub">Retrieval benchmarking</div></div></div>'
        )
        html_block('<div class="mr-nav-label">Navigate</div>')
        options = page_options(read_only)
        if st.session_state.get(NAV_KEY) not in options:
            st.session_state[NAV_KEY] = next(iter(options))
        selected_label = st.radio(
            "Navigation",
            options=list(options.keys()),
            key=NAV_KEY,
            label_visibility="collapsed",
        )
        page = options[selected_label]

        html_block('<div class="mr-nav-label" style="margin-top:0.6rem;">'
                   f'{"NIST reference index" if read_only else "Index"}</div>')
        if status.get("loadable"):
            rows = [
                ("Documents", status.get("document_count", "—")),
                ("Chunks", status.get("chunk_count", "—")),
                ("Embedding", status.get("embedding_model_id") or "—"),
                ("Dimension", f"{status.get('embedding_dimension') or '—'}"),
            ]
            badge = status_pill("Loaded", "ok")
        else:
            rows = [("Status", public_safe_text(status.get("error")) or "Not configured")]
            badge = status_pill("Unavailable", "bad")
        temp = status_pill("TEMP path", "warn") if status.get("is_temp_path") else ""
        html_block(
            '<div class="mr-side-card">'
            f'<div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin-bottom:0.45rem;">{badge}{temp}</div>'
            + "".join(
                f'<div class="mr-side-row"><span class="k">{esc(k)}</span>'
                f'<span class="v" title="{esc(v)}">{esc(v)}</span></div>'
                for k, v in rows
            )
            + "</div>"
        )
        if st.button("Refresh data", use_container_width=True):
            clear_caches()
            st.rerun()
        if read_only:
            html_block(
                '<div class="mr-side-note">Public read-only demo · '
                f"{esc(corpus_label(paths))}. The NIST corpus cannot be changed. Your own PDFs go "
                "in the AI Workspace: temporary and private to your session.</div>"
            )
        else:
            html_block(
                '<div class="mr-side-note">Benchmarks run only on explicit action. '
                "No substitute index is created.</div>"
            )

    start_at_top(page)
    if page != HOME_PAGE:
        mode = (status_pill("Public demo · NIST corpus read-only", "neutral") if read_only
                else status_pill("Local workspace", "ok"))
        title = "Ask the NIST corpus" if read_only and page == "Ask Documents" else page
        page_header(title, PAGE_DESCRIPTIONS.get(page, ""), aside_html=mode)
    render_page(page, read_only)


if __name__ == "__main__":
    main()

