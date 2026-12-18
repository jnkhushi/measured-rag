"""The worked examples on the Home page are real AI Workspace output, not mock-ups."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pypdf")

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def samples():
    from measured_rag.visitor_pdf import VisitorWorkspace

    ws = VisitorWorkspace()
    for p in sorted((REPO / "app" / "assets" / "samples").glob("*.pdf")):
        ws.add_pdf(p.name, p.read_bytes())
    yield ws
    ws.reset()


def _cited(turn):
    return [e for e in turn.evidence if e["chunk_id"] in turn.citations]


@pytest.mark.parametrize("name", ["HERO_EXAMPLE", "ANSWERED_EXAMPLE"])
def test_home_answer_matches_the_workspace(samples, name):
    from app.ui.pages import home
    from app.ui.pages.pdf_playground import display_answer

    ex = getattr(home, name)
    turn = samples.ask(ex["question"])
    assert not turn.refused
    (source,) = _cited(turn)
    assert display_answer(turn.answer, {source["chunk_id"]: 1}) == f"- {ex['answer']} [1]"
    assert (source["document_name"], source["page"]) == (home.SAMPLE_DOC, ex["page"])
    assert f"{ex['answer']} {ex.get('after', '')}".strip() in " ".join(source["text"].split())


def test_home_traces_match_the_workspace(samples):
    """Every passage, page, score and citation in the hero's traces is what the workspace returns.

    Passages with equal fusion scores are ordered by a per-session document id, so equals are
    compared as a group; the cited passage must be at exactly the recorded rank.
    """
    from app.ui.pages import home
    from app.ui.pages.pdf_playground import cited_sentences, tidy_answer

    assert home.REFUSED_QUESTION in home.TRACES and len(home.TRACES) == 3
    for question, run in home.TRACES.items():
        turn = samples.ask(question)
        recorded = run["passages"]
        assert [f"{e['score']:.4f}" for e in turn.evidence] == [f"{p[2]:.4f}" for p in recorded], question
        left = list(turn.evidence)
        for doc, page, score, words in recorded:
            match = next(e for e in left if (e["document_name"], e["page"]) == (doc, page)
                         and f"{e['score']:.4f}" == f"{score:.4f}" and words in " ".join(e["text"].split()))
            left.remove(match)
        assert not left, question
        assert turn.refused is (run["cited"] is None)
        if run["cited"]:
            (source,) = _cited(turn)
            assert turn.evidence.index(source) + 1 == run["cited"]
            assert cited_sentences(tidy_answer(turn), source["chunk_id"]) == run["answer"]


def test_home_refusal_matches_the_workspace(samples):
    from app.ui.pages import home

    turn = samples.ask(home.REFUSED_QUESTION)
    assert turn.refused and turn.evidence


def test_cited_sentences_are_marked_without_changing_the_passage():
    from app.ui.pages.pdf_playground import cited_sentences, drop_heading, split_passage

    text = "PAID TIME OFF\nEmployees get 28 days of\npaid vacation. Sick leave is separate."
    answer = "Grounded extractive answer:\n- Employees get 28 days of paid vacation. [chunk_id=a]\n- Other. [chunk_id=b]"
    assert cited_sentences(answer, "a") == ["Employees get 28 days of paid vacation."]
    parts = split_passage(text, cited_sentences(answer, "a"))
    assert [hit for _, hit in parts] == [False, True, False]
    assert " ".join(" ".join(t for t, _ in parts).split()) == " ".join(text.split())
    assert split_passage(text, ["Not in the passage."]) == [(text, False)]
    assert drop_heading("PAID TIME OFF Employees get 28 days.", text) == "Employees get 28 days."
    assert drop_heading("NASA Employees get 28 days.", text) == "NASA Employees get 28 days."
    glued = "3. PAID TIME OFF Employees get 28 days."
    assert drop_heading("PAID TIME OFF Employees get 28 days.", glued) == "Employees get 28 days."
