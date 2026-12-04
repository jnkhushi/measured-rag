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
    knowledge_base,
)
from app.ui.theme import (  # noqa: E402
    APP_SUBTITLE,
    APP_TITLE,
    inject_theme,
    render_app_header,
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
}
PAGE_RENDERERS = {
    "Dashboard": dashboard.render,
    "Knowledge Base": knowledge_base.render,
    "Document Management": document_management.render,
    "Ask Documents": ask_documents.render,
    "Benchmark Lab": benchmark_lab.render,
}
# Public demo only: a separate, visitor-isolated temporary workspace. It never
# touches the NIST index or the local document-management store.
PUBLIC_PDF_LABEL = "✦  Try with your own PDF"
PUBLIC_PDF_PAGE = "Try with your own PDF"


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

    with st.sidebar:
        st.markdown(
            f'<div class="mr-app-title">{APP_TITLE}</div>'
            f'<div class="mr-app-sub">{APP_SUBTITLE}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="mr-divider"></div>', unsafe_allow_html=True)

        read_only = is_read_only(paths)
        options = page_options(read_only)
        selected_label = st.radio(
            "Navigation",
            options=list(options.keys()),
            index=0,
            label_visibility="collapsed",
        )
        page = options[selected_label]

        st.markdown('<div class="mr-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mr-kpi-label" style="margin-bottom:0.35rem;">Index status</div>',
            unsafe_allow_html=True,
        )
        if status.get("loadable"):
            st.markdown(status_pill("Loaded", "ok"), unsafe_allow_html=True)
            st.markdown(
                f'<div class="mr-kpi-note" style="margin-top:0.45rem;">'
                f"{status.get('document_count', '—')} docs · {status.get('chunk_count', '—')} chunks<br/>"
                f"<code>{status.get('embedding_model_id') or '—'}</code> · {status.get('embedding_dimension') or '—'}d"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(status_pill("Unavailable", "bad"), unsafe_allow_html=True)
            err = public_safe_text(status.get("error")) or "Not configured"
            st.markdown(
                f'<div class="mr-kpi-note" style="margin-top:0.45rem;">{err}</div>',
                unsafe_allow_html=True,
            )
        if status.get("is_temp_path"):
            st.markdown(
                '<div style="margin-top:0.4rem;">'
                + status_pill("TEMP path", "warn")
                + "</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="mr-divider"></div>', unsafe_allow_html=True)
        if st.button("↻  Refresh data", use_container_width=True):
            clear_caches()
            st.rerun()
        if is_read_only(paths):
            st.markdown(
                '<div class="mr-kpi-note" style="margin-top:0.5rem;">Public read-only demo · '
                f"{corpus_label(paths)}. The NIST corpus cannot be changed; benchmarks and "
                "reports are disabled. Your own PDFs: see “Try with your own PDF” "
                "(temporary, private to your session).</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="mr-kpi-note" style="margin-top:0.5rem;">Benchmarks run only on explicit action. '
                "No substitute index is created.</div>",
                unsafe_allow_html=True,
            )

    render_app_header(page_title=page)
    render_page(page, read_only)


if __name__ == "__main__":
    main()

