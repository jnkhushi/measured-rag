"""Answer quality and grounding for visitor PDFs (public demo "Try with your own PDF").

Covers: PDF text normalisation before chunking, document-level (overview) and
vague question routing, and the retrieval rank-1 passage. PDFs are generated in
memory by tests/pdf_factory.py (test inputs, not real deployment results).
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("pypdf")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf_factory import make_pdf  # noqa: E402

from measured_rag.visitor_pdf import VisitorPdfError, VisitorWorkspace  # noqa: E402
from measured_rag.visitor_pdf_text import (  # noqa: E402
    QUESTION_OVERVIEW,
    QUESTION_SPECIFIC,
    QUESTION_VAGUE,
    build_overview,
    classify_question,
    normalize_page_text,
)


def _wrap(par: str) -> str:
    return "\n".join(textwrap.wrap(par, 88))


OVERVIEW_DOC = make_pdf([
    "LLM Privacy Firewall - Project Overview\n" + _wrap(
        "This project builds a privacy firewall that sits between users and large language models. "
        "It inspects prompts before they leave the organisation and removes or masks personal data."),
    "Background\n" + _wrap(
        "Simple redaction tools remove names, phone numbers and email addresses. However, a prompt that "
        "contains no direct identifiers can still reveal who a person is. This contextual "
        "re-identification risk is not caught by pattern-based filters, because each detail looks "
        "harmless on its own.") + "\n\x07 Quasi-identifiers combine across sentences.",
    "Objectives\n" + _wrap(
        "The firewall must detect direct identifiers and quasi-identifiers, score the combined linkage "
        "risk of a prompt, and apply masking or generalisation before the prompt is forwarded."),
    "Architecture\n" + _wrap(
        "Requests pass through a detection stage, a risk scoring stage and a policy stage. Each decision "
        "is logged with the rule that triggered it so that auditors can review outcomes."),
    "Conclusion\n" + _wrap(
        "In summary, the firewall reduces the chance that sensitive information reaches external models."),
])


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _answer_sentences(answer: str) -> list[tuple[str, str]]:
    return re.findall(r"^- (.+?) \[chunk_id=([^\]]+)\]$", answer, flags=re.M)


def _assert_grounded(ws: VisitorWorkspace, turn) -> None:
    """Every answer sentence is verbatim in the chunk it cites; citations are evidence IDs."""
    ev_ids = {e["chunk_id"] for e in turn.evidence}
    assert set(turn.citations) <= ev_ids
    chunks = {c["id"]: c["text"] for c in ws.index.all_chunks()}
    pairs = _answer_sentences(turn.answer)
    if turn.refused:
        assert turn.citations == [] and pairs == []
        return
    assert pairs, turn.answer
    assert [cid for cid in dict.fromkeys(cid for _, cid in pairs)] == list(dict.fromkeys(turn.citations))
    for sentence, cid in pairs:
        assert cid in chunks, cid
        assert _collapse(sentence) in _collapse(chunks[cid]), (sentence, cid)


# ------------------------------------------------------------------ 1. normalisation


def test_wrapped_lines_are_rejoined_and_headings_kept():
    raw = ("Background\nSimple redaction tools remove names. However, a\nprompt that contains no direct\n"
           "identifiers can still reveal who a person is.\nObjectives\nThe firewall must detect identifiers.")
    assert normalize_page_text(raw) == (
        "Background\nSimple redaction tools remove names. However, a prompt that contains no direct "
        "identifiers can still reveal who a person is.\nObjectives\nThe firewall must detect identifiers."
    )


@pytest.mark.parametrize("marker", ["\x07", "", "•", "▪", "\x07\x07"])
def test_bullet_glyphs_and_control_characters_become_list_items(marker):
    out = normalize_page_text(f"Risks include:\n{marker} linkage of quasi-identifiers\n{marker} prompt leakage")
    assert out == "Risks include:\n- linkage of quasi-identifiers\n- prompt leakage"


def test_control_characters_never_survive():
    out = normalize_page_text("A\x00B\x07C\x1fD​E﻿F.\x0bG")
    assert not any(ord(c) < 32 and c != "\n" for c in out)
    assert not any(c in out for c in "​﻿￼")


def test_hyphen_at_line_end_and_soft_hyphen_and_ligatures():
    assert normalize_page_text("pattern-\nbased filters") == "pattern-based filters"
    assert normalize_page_text("identi­fication") == "identification"
    assert normalize_page_text("ﬁrewall") == "firewall"  # NFKC: "ﬁ" ligature


def test_blank_lines_separate_paragraphs():
    assert normalize_page_text("First para line one\nline two.\n\nSecond para.") == (
        "First para line one line two.\nSecond para."
    )


def test_extracted_pdf_chunks_have_whole_sentences_and_no_control_chars():
    ws = VisitorWorkspace()
    doc = ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    chunks = ws.index.all_chunks()
    assert doc.pages_indexed == 5 and {c["metadata"]["page"] for c in chunks} == {1, 2, 3, 4, 5}
    text = "\n".join(c["text"] for c in chunks)
    assert not any(ord(ch) < 32 and ch != "\n" for ch in text)
    assert "This contextual re-identification risk is not caught by pattern-based filters," in text
    assert "- Quasi-identifiers combine across sentences." in text
    assert doc.char_count == sum(len(c["text"]) for c in chunks)


def test_text_budget_still_applies_after_normalisation():
    from measured_rag.visitor_pdf import VisitorPdfLimits

    ws = VisitorWorkspace(VisitorPdfLimits(max_chars_per_document=80))
    doc = ws.add_pdf("x.pdf", OVERVIEW_DOC)
    assert doc.char_count <= 80


def test_retrieval_answers_are_complete_sentences():
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask("Where is each decision logged?")
    assert turn.mode == "retrieval" and not turn.refused
    for sentence, _ in _answer_sentences(turn.answer):
        assert sentence[-1] in ".!?", sentence
    assert "Each decision is logged with the rule that triggered it" in turn.answer
    _assert_grounded(ws, turn)


# ------------------------------------------------------------------ 2. question routing


@pytest.mark.parametrize(
    "question",
    [
        "what is it all about",
        "What is this about?",
        "What is this document about?",
        "What is the main objective of this document?",
        "What's the purpose of the paper?",
        "Summarize this",
        "Give me an overview",
        "What are the key takeaways?",
        "What is the main idea?",
        "tl;dr",
    ],
)
def test_document_level_questions_are_overview(question):
    assert classify_question(question) == QUESTION_OVERVIEW


@pytest.mark.parametrize(
    "question",
    [
        "What is the central problem this project is trying to solve?",
        "What is the objective of the risk scoring stage?",
        "What does the document say about quasi-identifiers?",
        "Summarize the architecture",
        "Where is each decision logged?",
        "What is contextual re-identification?",
    ],
)
def test_specific_questions_use_retrieval(question):
    assert classify_question(question) == QUESTION_SPECIFIC


@pytest.mark.parametrize("question", ["what is it?", "Why?", "and this?", "What is that?", "how?"])
def test_vague_questions(question):
    assert classify_question(question) == QUESTION_VAGUE


def test_vague_question_is_refused_without_using_a_question():
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("what is it?")
    assert exc.value.code == "vague_question" and ws.questions_asked == 0 and ws.chat == []


# ------------------------------------------------------------------ 2. overview answers


@pytest.mark.parametrize(
    "question", ["what is it all about", "What is the main objective of this document?", "what is this about"]
)
def test_overview_answers_are_positional_cited_and_verbatim(question):
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask(question)
    assert turn.mode == "overview" and not turn.refused and turn.top_passage is None
    assert "positional selection, not a relevance-ranked answer" in turn.answer
    pages = [e["page"] for e in turn.evidence]
    assert pages[0] == 1 and 3 in pages and 5 in pages  # opening, Objectives, Conclusion
    assert 4 not in pages  # Architecture is not a summary section
    assert "This project builds a privacy firewall" in turn.answer
    assert "Project Overview [" not in turn.answer  # titles/headings are not sentences
    _assert_grounded(ws, turn)


def test_overview_without_headings_falls_back_to_opening():
    ws = VisitorWorkspace()
    ws.add_pdf("plain.pdf", make_pdf(["Ferret colonies prefer warm burrows. Kits are weaned at eight weeks.",
                                      "Straw should be changed weekly."]))
    turn = ws.ask("What is this document about?")
    assert not turn.refused and [e["page"] for e in turn.evidence] == [1]
    assert "Ferret colonies prefer warm burrows." in turn.answer
    _assert_grounded(ws, turn)


def test_overview_refuses_when_no_complete_sentences_exist():
    ws = VisitorWorkspace()
    ws.add_pdf("headings.pdf", make_pdf(["Title Page\nTable of Contents\nAppendix A"]))
    turn = ws.ask("What is this about?")
    assert turn.refused and turn.refusal_reason == "insufficient_evidence" and turn.citations == []
    _assert_grounded(ws, turn)


def test_overview_covers_each_document_and_only_this_workspace():
    other = VisitorWorkspace()
    other.add_pdf("secret.pdf", make_pdf(["Other visitor text must never appear in overviews."]))
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    ws.add_pdf("ferrets.pdf", make_pdf(["Ferret colonies prefer warm burrows lined with straw."]))
    turn = ws.ask("Summarize this")
    assert {e["document_name"] for e in turn.evidence} == {"overview.pdf", "ferrets.pdf"}
    assert "Other visitor" not in turn.answer
    _assert_grounded(ws, turn)


def test_build_overview_ignores_chunks_of_unknown_documents():
    chunks = [{"id": "x:p1:c0", "document_id": "x", "text": "Foreign text is here.", "metadata": {"page": 1}}]
    out = build_overview(chunks, {"mine": "mine.pdf"})
    assert out["refused"] and out["citations"] == [] and out["evidence"] == []


# ------------------------------------------------------------------ 3. rank-1 passage


def test_rank1_passage_is_recorded_even_when_answer_does_not_use_it():
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask("What is the central problem this project is trying to solve?")
    assert turn.mode == "retrieval"
    top = turn.top_passage
    assert top is not None and top["rank"] == 1
    assert top["chunk_id"] in {e["chunk_id"] for e in turn.evidence}
    assert top == next(e for e in turn.evidence if e["rank"] == 1)
    # Item 3 surfaces whatever retrieval ranks first; it does not change ranking.
    _assert_grounded(ws, turn)


def test_rank1_passage_is_kept_on_refusal_but_not_cited():
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask("What colour are the ferrets?")
    assert turn.refused and turn.citations == []
    assert turn.top_passage is not None and turn.top_passage["chunk_id"] in {e["chunk_id"] for e in turn.evidence}


@pytest.mark.parametrize(
    "question",
    ["what is it all about", "Where is each decision logged?", "What colour are the ferrets?",
     "What is the central problem this project is trying to solve?"],
)
def test_citation_invariants_hold_on_every_route(question):
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    _assert_grounded(ws, ws.ask(question))


# ------------------------------------------------------------------ UI (public entry point)


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def public(monkeypatch, tmp_path):
    from measured_rag.config.settings import get_settings

    monkeypatch.setenv("MEASURED_RAG_MODE", "public_demo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_dir"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_page_labels_overview_mode_and_shows_rank1_passage(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(REPO / "app/streamlit_public.py"), default_timeout=120)
    at.run()
    nav = at.sidebar.radio[0]
    nav.set_value(next(o for o in nav.options if "Try with your own PDF" in o)).run()
    at.file_uploader[0].upload("overview.pdf", OVERVIEW_DOC, "application/pdf").run()
    assert not at.exception and not at.error

    at.chat_input[0].set_value("what is it all about").run()
    captions = " ".join(str(c.value) for c in at.caption)
    assert "Overview mode: positional selection" in captions

    at.chat_input[0].set_value("What is the central problem this project is trying to solve?").run()
    assert not at.exception and not at.error
    captions = " ".join(str(c.value) for c in at.caption)
    assert "Highest-ranked evidence (retrieval rank 1)" in captions

    at.chat_input[0].set_value("what is it?").run()
    assert any("more specific question" in str(e.value) for e in at.error)
