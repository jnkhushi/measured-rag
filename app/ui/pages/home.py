"""Home: what Measured RAG is, shown as a working trace from question to evidence to answer.

All text here is static and server-written. The figures come from the hash-verified
published reports; if they fail verification, they are omitted. The worked examples are
recorded output of the AI Workspace on the bundled sample PDFs (a test re-runs them).
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from app.ui import reliability_model as rm
from app.ui.theme import REPO_URL, esc, html_block, kv_grid, status_pill
from measured_rag.published_reports import PublishedReportsError, load_published_reports

TAGLINE = ("Don't just trust AI answers.", "Measure the evidence behind them.")

# Recorded output on app/assets/samples/; tests/unit/test_home_examples.py re-runs every one.
SAMPLE_DOC = "checkout-outage-postmortem.pdf"
HANDBOOK = "northwind-employee-handbook.pdf"
HERO_EXAMPLE = {
    "question": "What caused the checkout outage?",
    "answer": "The checkout outage was caused by a configuration change.",
    "page": 2,
    "after": "A change deployed at 17:58 reduced the database connection pool of the checkout service "
             "from 200 to 20 connections.",
}
ANSWERED_EXAMPLE = {
    "question": "How long was checkout unavailable?",
    "answer": "On 14 March, checkout was unavailable for 47 minutes: the checkout service of the Acme "
              "Market web shop was down from 18:02 to 18:49 UTC.",
    "page": 1,
    "after": "During the outage, customers could browse products but every attempt to pay failed with an error "
             "page. An estimated 3,200 orders were not completed.",
}
ALLOWANCE_QUESTION = "What is the home office allowance?"
REFUSED_QUESTION = "What is the dental insurance coverage?"

# The hero's three traces: every passage retrieval returned, in rank order, as
# (document, page, fusion score, words from the passage). ``cited`` is the rank the answer cites.
TRACES = {
    HERO_EXAMPLE["question"]: {
        "answer": [HERO_EXAMPLE["answer"]],
        "cited": 1,
        "note": "One sentence, copied from page 2. The other four passages were retrieved but not used.",
        "passages": [
            (SAMPLE_DOC, 2, 0.0328, "The checkout outage was caused by a configuration change."),
            (SAMPLE_DOC, 1, 0.0320, "On 14 March, checkout was unavailable for 47 minutes"),
            (SAMPLE_DOC, 3, 0.0320, "The alert fired within four minutes, and the rollback procedure worked"),
            (SAMPLE_DOC, 1, 0.0312, "Roughly 41 percent of evening traffic reached the checkout page"),
            (SAMPLE_DOC, 2, 0.0154, "new payment requests timed out after 30 seconds."),
        ],
    },
    ALLOWANCE_QUESTION: {
        "answer": ["A one-time home office allowance of 600 euros covers a desk, a chair or lighting.",
                   "Every employee receives a laptop, a monitor and a headset."],
        "cited": 2,
        "note": "The top-ranked passage was about something else. The answer cites the one that covers the question.",
        "passages": [
            (SAMPLE_DOC, 3, 0.0325, "The alert fired within four minutes, and the rollback procedure worked"),
            (HANDBOOK, 1, 0.0320, "A one-time home office allowance of 600 euros covers a desk, a chair or lighting."),
            (HANDBOOK, 1, 0.0320, "Employees may work remotely up to four days per week."),
            (SAMPLE_DOC, 3, 0.0159, "Require an approval from the owning team"),
            (HANDBOOK, 3, 0.0156, "Travel is booked through the company travel tool."),
        ],
    },
    REFUSED_QUESTION: {
        "answer": [],
        "cited": None,
        "note": "Five passages came back, and none of them covers dental insurance. They stay visible, so you "
                "can check the refusal yourself.",
        "passages": [
            (SAMPLE_DOC, 3, 0.0328, "The alert fired within four minutes, and the rollback procedure worked"),
            (HANDBOOK, 3, 0.0323, "Travel is booked through the company travel tool."),
            (HANDBOOK, 3, 0.0310, "Laptops must use full-disk encryption and lock automatically"),
            (HANDBOOK, 1, 0.0159, "Employees may work remotely up to four days per week."),
            (SAMPLE_DOC, 2, 0.0159, "new payment requests timed out after 30 seconds."),
        ],
    },
}
_SCALE_MAX = 0.0352  # right end of the score scale; its ticks are 0.01 apart (see .mr-scale)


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
        (f"{len(ablation):,}", f"recorded results across {len({r.get('experiment_id') for r in ablation})} "
                               "chunking and embedding settings"),
        (str(len(cases)), "answer and refusal cases, each run twice"),
        (str(len({r.get("query_id") for r in retrieval})), "labelled questions for measuring retrieval"),
        (str(len({r.get("strategy") for r in retrieval})), "search strategies compared: dense, BM25 and hybrid"),
    ]


@st.cache_resource(show_spinner=False)
def _rank_board() -> str:
    """Where each strategy ranked the right passage, per labelled question (published values)."""
    try:
        ev = rm.load_retrieval_eval(load_published_reports().reports["retrieval_eval"].data)
    except PublishedReportsError:
        return ""
    def cell(row: dict, s: str) -> str:
        if not row["answerable"]:
            return '<div class="t na" title="No relevant passage exists for this question">n/a</div>'
        rank = row[s]
        return (f'<div class="t r{min(rank, 5)}" title="Ranked {rank} of {ev.top_k}">{rank}</div>' if rank else
                f'<div class="t rx" title="Not in the top {ev.top_k}">miss</div>')

    return ('<div class="mr-ranks named"><div class="h">Rank given</div>'
            + "".join(f'<div class="h">{esc(rm.strategy_label(s))}</div>' for s in ev.strategies)
            + "".join(f'<div class="q">{esc(row["query_id"])}</div>' + "".join(cell(row, s) for s in ev.strategies)
                      for row in rm.rank_matrix(ev)) + "</div>")


@st.cache_resource(show_spinner=False)
def _pinned_index() -> tuple[str, str] | None:
    """(approved source id, index SHA-256) as recorded in the published provenance."""
    try:
        prov = load_published_reports().provenance
    except PublishedReportsError:
        return None
    sha = (prov.get("pinned_index") or {}).get("sha256")
    return (str(prov.get("approved_source_id") or ""), str(sha)) if sha else None


def _trace(question: str) -> str:
    """One recorded run: the passages retrieved on the left, joined to the answer they support."""
    run = TRACES[question]
    cited = run["cited"]
    rows = []
    for rank, (doc, page, score, words) in enumerate(run["passages"], start=1):
        hit = rank == cited
        rows.append(
            f'<div class="mr-trc-row{" hit" if hit else ""}"><div class="n">{rank}</div>'
            f'<div class="t"><b>{"Cited, page" if hit else "Page"} {page} of {esc(doc)}</b><span>{esc(words)}</span></div>'
            f'<div class="s"><div>{score:.4f}</div><div class="mr-scale">'
            f'<i style="width:{score / _SCALE_MAX * 100:.1f}%"></i></div></div></div>')
    if cited:
        doc, page, *_ = run["passages"][cited - 1]
        out = (f'<div class="mr-wire" style="--at:{cited - 1}"></div>'
               f'<div class="mr-trc-src"><span class="mr-ref">1</span><span>Page {page} of {esc(doc)}</span></div>'
               '<div class="mr-trc-ans">' + "".join(f"<p>{esc(a)}</p>" for a in run["answer"]))
    else:
        out = (f'<div class="mr-trc-src">{status_pill("Insufficient evidence", "warn")}</div>'
               '<div class="mr-trc-ans"><p>No answer is claimed.</p>')
    return ('<div class="mr-trc"><div class="mr-trc-list"><div class="mr-lab-head"><span>Passages retrieved</span>'
            '<span>Fusion score</span></div>' + "".join(rows) + '</div>'
            '<div class="mr-trc-out"><div class="mr-lab-head"><span>Answer</span></div>'
            f'{out}<small>{esc(run["note"])}</small></div></div></div>')


def _hero(go: Callable[[str], None], workspace_page: str) -> None:
    with st.container(key="mr-home-hero"):
        html_block(f'<h1 class="mr-tagline"><span class="dim">{esc(TAGLINE[0])}</span>{esc(TAGLINE[1])}</h1>')
        left, right = st.columns([1.5, 1], gap="large", vertical_alignment="bottom")
        with left:
            html_block(
                '<p class="mr-lede">Measured RAG answers questions from your documents using only sentences it can '
                "cite. It shows you the page, tells you when the evidence is missing, and publishes how often it "
                "gets this right.</p>")
        with right, st.container(horizontal=True, key="mr-hero-actions"):
            st.button("Try the AI Workspace", key="hero_go_workspace", type="primary",
                      on_click=lambda: go(workspace_page))
            st.button("Explore Reliability", key="hero_go_reliability",
                      on_click=lambda: go("Explore Reliability"))
        with st.container(key="mr-lab"):
            ask, trace = st.columns([1, 3.1], gap=None)
            with ask, st.container(key="mr-lab-ask"):
                html_block('<div class="mr-lab-head"><span>Question</span></div>')
                question = st.radio("Question", list(TRACES), key="home_trace", label_visibility="collapsed",
                                    width="stretch")
                st.caption("Recorded runs on the two fictional sample PDFs that ship with the app.")
            with trace:
                html_block(_trace(question if question in TRACES else next(iter(TRACES))))


def _entries(go: Callable[[str], None], workspace_page: str, read_only: bool) -> None:
    ex, board = ANSWERED_EXAMPLE, _rank_board()
    with st.container(key="mr-home-entries"):
        left, right = st.columns(2, gap=None)
        with left, st.container(key="mr-entry-workspace"):
            html_block(
                '<div class="mr-entry-fig"><div class="mr-page"><div class="mr-page-head">'
                f'<span>{esc(ex["question"])}</span><span>Page {ex["page"]}</span></div>'
                f'<div class="mr-page-text"><span class="mr-mark">{esc(ex["answer"])}</span> {esc(ex["after"])}</div>'
                '</div></div><div class="mr-entry-title">AI Workspace</div><div class="mr-entry-body">'
                + esc("Add up to three PDFs and ask in plain language. Every answer opens next to its page, with the "
                      "quoted sentence marked. Nothing is kept after your session." if read_only else
                      "Ask questions of your local index and inspect the cited evidence.") + "</div>")
            st.button("Open the workspace", key="home_go_workspace", type="primary",
                      on_click=lambda: go(workspace_page))
        with right, st.container(key="mr-entry-reliability"):
            html_block(
                (f'<div class="mr-entry-fig">{board}</div>' if board else "")
                + '<div class="mr-entry-title">Explore Reliability</div><div class="mr-entry-body">See where dense, '
                "BM25 and hybrid search each put the right passage, what the settings change, and why a given answer "
                "passed or was refused. Every row can be filtered and exported.</div>")
            st.button("See the results", key="home_go_reliability", on_click=lambda: go("Explore Reliability"))


def render(go: Callable[[str], None], *, workspace_page: str, corpus_page: str, read_only: bool) -> None:
    _hero(go, workspace_page)

    facts = _evidence_facts()
    if facts:
        with st.container(key="mr-home-facts"):
            html_block('<div class="mr-facts">' + "".join(
                f"<div><b>{esc(n)}</b><span>{esc(text)}</span></div>" for n, text in facts) + "</div>")

    _entries(go, workspace_page, read_only)

    if facts:
        n = [f[0] for f in facts]  # rows, cases, questions, strategies
        with st.container(key="mr-home-method"):
            html_block(
                '<div class="mr-h2">Three evaluations, never averaged into one score</div>'
                '<div class="mr-sub">Finding a passage, choosing settings and answering honestly are different '
                "problems, so each is measured on its own. The samples are small and say so.</div>"
                '<div class="mr-ledger">'
                "<div><b>Retrieval</b><span>Does each search strategy rank the right passage near the top?</span>"
                f"<em>{esc(n[2])} labelled questions, {esc(n[3])} strategies, on the deployed index</em></div>"
                "<div><b>Configuration</b><span>What do chunk size, overlap, chunker and embedding size change?</span>"
                f"<em>{esc(n[0])} rows, on separate indexes of the same source</em></div>"
                "<div><b>Answer reliability</b><span>Given fixed evidence, does it answer, cite and refuse "
                f"correctly?</span><em>{esc(n[1])} cases, 2 runs, no retrieval involved</em></div></div>")

    pin = _pinned_index()
    with st.container(key="mr-home-source"):
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            html_block(
                '<div class="mr-h2">Every number traces back to one pinned source</div>'
                '<div class="mr-sub">The evaluations run on a short summary of the NIST Cybersecurity Framework '
                "2.0, not the full publication. The index and every published report are checked against a pinned "
                "SHA-256 before anything is shown.</div>")
            with st.container(horizontal=True, key="mr-source-actions"):
                st.button("Browse the NIST corpus", key="home_go_corpus", on_click=lambda: go(corpus_page))
                st.link_button("Read the release report", f"{REPO_URL}/blob/main/docs/RELEASE_REPORT.md",
                               type="tertiary")
        with right:
            html_block(kv_grid([
                ("Source", "The NIST Cybersecurity Framework (CSF) 2.0"),
                ("Publication", "NIST CSWP 29, 26 February 2024"),
                *([("Source ID", pin[0]), ("Index SHA-256", pin[1])] if pin else []),
                ("Attribution", "Republished courtesy of the National Institute of Standards and Technology."),
            ], code_keys=("Source ID", "Index SHA-256")))
