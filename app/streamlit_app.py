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
    esc,
    html_block,
    inject_theme,
    page_header,
    status_pill,
)
from measured_rag.deployment import DeploymentConfigError, DeploymentModeError  # noqa: E402
from measured_rag.security import redact_sensitive_text  # noqa: E402
from measured_rag.startup import run_startup_checks  # noqa: E402

PAGE_OPTIONS = {
    "◫  Dashboard": "Dashboard",
    "▤  Knowledge Base": "Knowledge Base",
    "▱  Document Management": "Document Management",
    "◈  Ask Documents": "Ask Documents",
    "▥  Benchmark Lab": "Benchmark Lab",
    "◇  Explore Reliability": "Explore Reliability",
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
PUBLIC_PDF_LABEL = "✦  Try with your own PDF"
PUBLIC_PDF_PAGE = "Try with your own PDF"

# One-line purpose of each page, shown under its title.
PAGE_DESCRIPTIONS = {
    "Dashboard": "Index health and the latest retrieval benchmark at a glance.",
    "Knowledge Base": "Source documents in the index, their provenance, and the chunks retrieval searches.",
    "Document Management": "Upload, version and delete documents in the application-managed index.",
    "Ask Documents": "Ask a question and get an extractive answer grounded in retrieved, cited passages.",
    "Benchmark Lab": "Compare Dense, BM25 and Hybrid RRF retrieval on a labelled evaluation set.",
    "Explore Reliability": "What the published NIST-only evaluations measure, how strategies compare, and "
    "the evidence behind every number.",
    PUBLIC_PDF_PAGE: "Ask questions about your own PDFs in a temporary workspace private to your session.",
}


def page_options(read_only: bool) -> dict[str, str]:
    options = dict(PAGE_OPTIONS)
    if read_only:
        options[PUBLIC_PDF_LABEL] = PUBLIC_PDF_PAGE
    return options


def render_page(page: str, read_only: bool) -> None:
    if page == PUBLIC_PDF_PAGE:
        if not read_only:  # never reachable outside the public demo
            st.error("This page is available only in the public demo.")
            return
        from app.ui.pages import pdf_playground

        pdf_playground.render()
        return
    PAGE_RENDERERS[page]()


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
        page_icon="◫",
        layout="wide",
        initial_sidebar_state="expanded",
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
    with st.sidebar:
        html_block(
            '<div class="mr-brand"><div class="mr-brand-mark">MR</div><div>'
            f'<div class="mr-brand-name">{esc(APP_NAME)}</div>'
            '<div class="mr-brand-sub">Retrieval benchmarking</div></div></div>'
        )
        html_block('<div class="mr-nav-label">Workspace</div>')
        options = page_options(read_only)
        selected_label = st.radio(
            "Navigation",
            options=list(options.keys()),
            index=0,
            label_visibility="collapsed",
        )
        page = options[selected_label]

        html_block('<div class="mr-nav-label" style="margin-top:0.6rem;">Index</div>')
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
        if st.button("↻  Refresh data", use_container_width=True):
            clear_caches()
            st.rerun()
        if read_only:
            html_block(
                '<div class="mr-side-note">Public read-only demo · '
                f"{esc(corpus_label(paths))}. The NIST corpus cannot be changed; benchmarks and "
                "reports are disabled. Your own PDFs: see “Try with your own PDF” "
                "(temporary, private to your session).</div>"
            )
        else:
            html_block(
                '<div class="mr-side-note">Benchmarks run only on explicit action. '
                "No substitute index is created.</div>"
            )

    mode = status_pill("Public demo · read-only", "neutral") if read_only else status_pill("Local workspace", "ok")
    page_header(page, PAGE_DESCRIPTIONS.get(page, ""), aside_html=mode)
    render_page(page, read_only)


if __name__ == "__main__":
    main()

