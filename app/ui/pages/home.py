"""Home: what Measured RAG is, and the two ways in (AI Workspace, Explore Reliability).

All text here is static and server-written. The figures come from the
hash-verified published reports; if they fail verification, they are omitted.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from app.ui.theme import esc, html_block
from measured_rag.published_reports import PublishedReportsError, load_published_reports

TAGLINE = "Don't just trust AI answers. Measure the evidence behind them."


@st.cache_resource(show_spinner=False)
def _evidence_facts() -> list[tuple[str, str]]:
    """(figure, label) pairs read from the published reports; empty if they fail verification."""
    try:
        pub = load_published_reports()
    except PublishedReportsError:
        return []
    retrieval = pub.reports["retrieval_eval"].data.get("results") or []
    ablation = pub.reports["ablation"].data
    cases = pub.reports["reliability_postfix"].data.get("per_case") or []
    return [
        ("3", "retrieval strategies compared: dense, BM25, hybrid RRF"),
        (str(len({r.get("query_id") for r in retrieval})), "labelled retrieval queries"),
        (f"{len(ablation):,}", f"ablation rows across {len({r.get('experiment_id') for r in ablation})} "
                               "chunking and embedding configurations"),
        (str(len(cases)), "answer-reliability cases, inspectable one by one"),
    ]


def _journey(col, *, key: str, kicker: str, title: str, body: str, steps: list[str], button: str,
             on_click: Callable[[], None], primary: bool) -> None:
    with col, st.container(key=f"mr-home-{key}"):
        html_block(
            f'<div class="mr-home-kicker">{esc(kicker)}</div>'
            f'<div class="mr-home-title">{esc(title)}</div>'
            f'<div class="mr-home-body">{esc(body)}</div>'
            '<ol class="mr-home-steps">' + "".join(f"<li>{esc(s)}</li>" for s in steps) + "</ol>"
        )
        st.button(button, key=f"home_go_{key}", type="primary" if primary else "secondary",
                  on_click=on_click, use_container_width=True)


def render(go: Callable[[str], None], *, workspace_page: str, read_only: bool) -> None:
    with st.container(key="mr-hero"):
        html_block(
            '<div class="mr-home-eyebrow"><span></span>Evidence-first question answering</div>'
            f'<h1 class="mr-home-tagline">{esc(TAGLINE)}</h1>'
            '<p class="mr-home-lede">Measured RAG answers questions about your documents only from '
            "passages it can cite, shows you the page each one came from, and says so plainly when the "
            "evidence is not there. Then it publishes how reliably it does all of that.</p>"
        )
        a, b, _ = st.columns([1.15, 1.15, 2.2])
        a.button("Try the AI Workspace", key="hero_go_workspace", type="primary",
                 on_click=lambda: go(workspace_page), use_container_width=True)
        b.button("Explore Reliability", key="hero_go_reliability",
                 on_click=lambda: go("Explore Reliability"), use_container_width=True)
        if read_only:
            st.caption("No sign-up. Bring a PDF or use the built-in samples. Uploads stay in your "
                       "browser session and are deleted when you leave.")

    facts = _evidence_facts()
    if facts:
        html_block(
            '<div class="mr-facts">' + "".join(
                f'<div><b>{esc(n)}</b><span>{esc(label)}</span></div>' for n, label in facts
            ) + "</div>"
        )

    html_block('<div class="mr-home-h2">Two ways in</div>')
    left, right = st.columns(2, gap="medium")
    _journey(
        left, key="workspace", kicker="Use it", title="AI Workspace",
        body=("Your PDFs, your questions. Every answer links to the passages and pages it came from."
              if read_only else "Ask questions of your local index and inspect the cited evidence."),
        steps=["Drop in up to three PDFs, or load the samples",
               "Choose which documents to search",
               "Ask in plain language",
               "Open any source to read the exact passage and page"],
        button="Try the AI Workspace", on_click=lambda: go(workspace_page), primary=True,
    )
    _journey(
        right, key="reliability", kicker="Check it", title="Explore Reliability",
        body="The published evaluations, interactive. See where each retrieval strategy wins, how chunking "
             "and embeddings change the numbers, and why individual answers passed or were refused.",
        steps=["Compare dense, BM25 and hybrid retrieval by metric",
               "Filter and compare all 972 ablation rows",
               "Open individual questions and their evidence",
               "Read the methodology and every caveat"],
        button="Explore Reliability", on_click=lambda: go("Explore Reliability"), primary=False,
    )

    html_block(
        '<div class="mr-home-h2">How an answer is made</div>'
        '<div class="mr-home-how">'
        '<div><b>01 Retrieve</b><span>Dense, BM25 and hybrid retrieval rank candidate passages.</span></div>'
        '<div><b>02 Answer from evidence</b><span>'
        + ("The answer is extracted from cited passages, not generated by an LLM." if read_only else
           "Answers cite the passages they rely on, and every citation is validated.")
        + "</span></div>"
        '<div><b>03 Refuse when unsupported</b><span>Without sufficient evidence, no answer is '
        "claimed.</span></div>"
        '<div><b>04 Measure</b><span>Hash-verified published evaluations show how often each step '
        "works.</span></div></div>"
    )
