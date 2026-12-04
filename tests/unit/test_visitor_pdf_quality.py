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
    FOCUS_GENERAL,
    FOCUS_OBJECTIVE,
    FOCUS_TAKEAWAYS,
    QUESTION_OVERVIEW,
    QUESTION_SPECIFIC,
    QUESTION_VAGUE,
    _parse_heading,
    build_overview,
    classify_question,
    normalize_page_text,
    overview_focus,
    strip_answer_headings,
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


def _passages(ws: VisitorWorkspace) -> dict:
    """Retrieval chunks and the section passages that overview answers cite, by ID."""
    out = {c["id"]: c for c in ws.index.all_chunks()}
    out.update({p["id"]: p for ps in ws.section_passages.values() for p in ps})
    return out


def _assert_grounded(ws: VisitorWorkspace, turn) -> None:
    """Every answer sentence is verbatim in the chunk it cites; citations are evidence IDs."""
    ev_ids = {e["chunk_id"] for e in turn.evidence}
    assert set(turn.citations) <= ev_ids
    chunks = {c["id"]: c["text"] for c in _passages(ws).values()}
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


@pytest.mark.parametrize("question", ["what is it all about", "what is this about", "Summarize this"])
def test_overview_answers_are_positional_cited_and_verbatim(question):
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask(question)
    assert turn.mode == "overview" and not turn.refused and turn.top_passage is None
    assert "positional selection, not a relevance-ranked answer" in turn.answer
    # Opening, then Background (problem), Objectives, Architecture (approach), Conclusion.
    assert [e["page"] for e in turn.evidence] == [1, 2, 3, 4, 5]
    assert "This project builds a privacy firewall" in turn.answer
    assert "Project Overview [" not in turn.answer  # titles/headings are not sentences
    _assert_grounded(ws, turn)


def test_objective_question_uses_the_objectives_section():
    ws = VisitorWorkspace()
    ws.add_pdf("overview.pdf", OVERVIEW_DOC)
    turn = ws.ask("What is the main objective of this document?")
    assert turn.mode == "overview" and not turn.refused
    assert [e["page"] for e in turn.evidence] == [3]
    assert "The firewall must detect direct identifiers" in turn.answer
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


# ------------------------------------------------- 2b. structured overview (CleanAir Watch)
#
# Same structure and line layout as the measured_rag_overview_test.pdf fixture: a
# title block (label, name, tagline), an untitled introduction, numbered sections
# 1-6 across two pages and a labelled test-fixture note at the end.

CLEANAIR_PAGES = [
    "\n".join([
        "CITY AIR QUALITY MONITORING",
        "CleanAir Watch",
        "A pilot project for understanding neighbourhood air pollution",
        "CleanAir Watch is a community air-quality project that helps residents understand when and where",
        "local air pollution becomes unhealthy. It combines hourly readings from low-cost air sensors with",
        "weather observations and public health guidance. The project turns these measurements into",
        "neighbourhood reports that explain pollution patterns in plain language.",
        "The pilot focuses on three neighbourhoods in one city and studies particulate matter (PM2.5),",
        "temperature, humidity and wind. Residents can use the reports to identify recurring pollution",
        "periods, while local planners can use the same evidence to decide where further monitoring is",
        "needed.",
        "1. Main Objective",
        "The main objective of CleanAir Watch is to make local air-quality information understandable and",
        "useful for residents and city planners. It aims to identify repeated pollution hotspots, communicate",
        "uncertainty in sensor readings, and support evidence-based decisions about where monitoring and",
        "mitigation efforts should be focused.",
        "2. The Problem",
        "Official monitoring stations provide valuable measurements, but they are often too sparse to",
        "describe differences between nearby streets and neighbourhoods. Residents may therefore",
        "experience pollution that is not reflected by the nearest official station. Low-cost sensors can add",
        "local detail, but their readings vary with placement, humidity and sensor quality.",
        "3. How the Project Works",
        "Each sensor records particulate matter and basic environmental conditions every hour. A validation",
        "process flags missing values, implausible readings and periods when humidity may distort particle",
        "measurements. The system then aggregates validated readings by neighbourhood and compares",
        "them with weather conditions.",
        "A dashboard presents daily trends, recurring peaks and data-quality warnings. It does not claim",
        "that a sensor reading proves the source of pollution or establishes a medical risk for an individual.",
        "Reports include the number of valid observations and explain the limitations of the pilot.",
    ]),
    "\n".join([
        "4. Expected Outcomes",
        "The pilot is expected to produce a public dashboard, a monthly neighbourhood report and a",
        "documented dataset-quality assessment. It will also identify locations where additional calibrated",
        "monitoring would provide the greatest benefit.",
        "5. Limitations",
        "Low-cost sensors are not substitutes for regulatory reference instruments. The pilot covers only",
        "three neighbourhoods, so its findings cannot automatically be generalized to the entire city.",
        "Weather, traffic and nearby construction may influence readings, and the project cannot attribute a",
        "pollution event to a specific source without additional evidence.",
        "6. Conclusion",
        "CleanAir Watch demonstrates how local sensor data, careful quality checks and clear",
        "communication can help communities understand neighbourhood air pollution. Its value is not to",
        "replace official monitoring, but to reveal local patterns, show where evidence is uncertain and guide",
        "better-targeted follow-up monitoring.",
        "TEST FIXTURE - This document is fictional and was created only to test PDF extraction, document-overview",
        "selection, section detection and citation behaviour in Measured RAG. It contains no real measurements or claims",
        "about an actual city.",
    ]),
]
CLEANAIR_DOC = make_pdf(CLEANAIR_PAGES)

PURPOSE = ("CleanAir Watch is a community air-quality project that helps residents understand when and where "
           "local air pollution becomes unhealthy.")
OBJECTIVE = ("The main objective of CleanAir Watch is to make local air-quality information understandable and "
             "useful for residents and city planners.")
OBJECTIVE_2 = "It aims to identify repeated pollution hotspots, communicate uncertainty in sensor readings,"
PROBLEM = "Official monitoring stations provide valuable measurements, but they are often too sparse"
APPROACH = "Each sensor records particulate matter and basic environmental conditions every hour."
OUTCOME = "The pilot is expected to produce a public dashboard, a monthly neighbourhood report"
CONCLUSION = "CleanAir Watch demonstrates how local sensor data, careful quality checks and clear communication"


def _cleanair() -> VisitorWorkspace:
    ws = VisitorWorkspace()
    ws.add_pdf("measured_rag_overview_test.pdf", CLEANAIR_DOC)
    return ws


def _header_lines(answer: str) -> list[str]:
    return [ln for ln in answer.split("\n")[1:] if ln and not ln.startswith("- ")]


@pytest.mark.parametrize("question", ["What is it all about?", "What is this document about?", "Give me an overview"])
def test_cleanair_general_overview_uses_purpose_and_labelled_sections(question):
    ws = _cleanair()
    turn = ws.ask(question)
    assert turn.mode == "overview" and not turn.refused
    sentences = [s for s, _ in _answer_sentences(turn.answer)]
    # Project purpose first, then one sentence per labelled section, in document order.
    assert sentences[0] == PURPOSE
    for i, expected in enumerate([OBJECTIVE, PROBLEM, APPROACH, OUTCOME, CONCLUSION], start=2):
        assert sentences[i].startswith(expected), (i, sentences[i])
    assert len(sentences) == 7
    headers = _header_lines(turn.answer)
    assert headers == [
        "Opening (measured_rag_overview_test.pdf, page 1):",
        'Objective ("1. Main Objective", measured_rag_overview_test.pdf, page 1):',
        'Problem ("2. The Problem", measured_rag_overview_test.pdf, page 1):',
        'Approach ("3. How the Project Works", measured_rag_overview_test.pdf, page 1):',
        'Outcomes ("4. Expected Outcomes", measured_rag_overview_test.pdf, page 2):',
        'Conclusion ("6. Conclusion", measured_rag_overview_test.pdf, page 2):',
    ]
    _assert_grounded(ws, turn)


def test_cleanair_overview_excludes_titles_tagline_metadata_and_limitations():
    turn = _cleanair().ask("What is it all about?")
    sentences = [s for s, _ in _answer_sentences(turn.answer)]
    body = "\n".join(sentences)
    assert "CITY AIR QUALITY MONITORING" not in body
    assert "A pilot project for understanding" not in body  # tagline, not a sentence
    assert not any(s.startswith(("CleanAir Watch A ", "A pilot")) for s in sentences)
    assert "TEST FIXTURE" not in turn.answer and "fictional" not in turn.answer
    assert "It contains no real measurements" not in turn.answer  # text after the note
    assert "regulatory reference instruments" not in turn.answer  # Limitations: not an overview section
    assert not any(re.match(r"^\d+\.\s", s) for s in sentences)  # numbered headings are not sentences
    assert len({s.lower() for s in sentences}) == len(sentences)  # no duplicates


@pytest.mark.parametrize(
    "question",
    ["What is the main objective of this document?", "What is the main objective?",
     "What's the purpose of the project?", "What are the goals?"],
)
def test_cleanair_objective_questions_select_main_objective_section(question):
    ws = _cleanair()
    turn = ws.ask(question)
    general = ws.ask("What is it all about?")
    assert turn.mode == "overview" and not turn.refused
    assert turn.answer != general.answer
    sentences = [s for s, _ in _answer_sentences(turn.answer)]
    assert sentences[0] == OBJECTIVE and sentences[1].startswith(OBJECTIVE_2)
    assert len(sentences) == 2  # the section has two sentences; nothing from other sections
    assert _header_lines(turn.answer) == ['Objective ("1. Main Objective", measured_rag_overview_test.pdf, page 1):']
    assert turn.answer.startswith("Document objective:")
    assert {e["section"] for e in turn.evidence} == {"1. Main Objective"}
    _assert_grounded(ws, turn)


def test_cleanair_takeaways_use_conclusion_then_outcomes():
    ws = _cleanair()
    turn = ws.ask("What are the key takeaways?")
    sentences = [s for s, _ in _answer_sentences(turn.answer)]
    assert sentences[0].startswith(CONCLUSION) and sentences[1].startswith("Its value is not to replace")
    assert sentences[2].startswith(OUTCOME) and len(sentences) == 3
    assert "TEST FIXTURE" not in turn.answer
    _assert_grounded(ws, turn)


def test_cleanair_citations_name_page_and_passage_and_sentences_are_verbatim():
    ws = _cleanair()
    chunks = _passages(ws)
    for question in ("What is it all about?", "What is the main objective?", "What are the key takeaways?"):
        turn = ws.ask(question)
        _assert_grounded(ws, turn)
        by_id = {e["chunk_id"]: e for e in turn.evidence}
        current_page = None
        for line in turn.answer.split("\n")[1:]:
            header = re.search(r", page (\d+)\):$", line)
            if header:
                current_page = int(header.group(1))
                continue
            sentence, cid = re.match(r"^- (.+) \[chunk_id=([^\]]+)\]$", line).groups()
            ev = by_id[cid]
            assert ev["page"] == current_page == chunks[cid]["metadata"]["page"]
            assert re.search(rf":p{current_page}:s\d+$", cid)  # section passage IDs carry their page
            assert ev["text"] == chunks[cid]["text"][:2000]
            assert _collapse(sentence) in _collapse(chunks[cid]["text"])


def test_cleanair_specific_questions_still_use_retrieval():
    ws = _cleanair()
    problem = ws.ask("What problem does it solve?")
    works = ws.ask("How does it work?")
    assert problem.mode == works.mode == "retrieval" and not problem.refused and not works.refused
    assert PROBLEM in problem.answer
    assert APPROACH in works.answer
    _assert_grounded(ws, problem)
    _assert_grounded(ws, works)


def test_cleanair_normalisation_separates_title_block_and_keeps_numbered_headings_attached():
    text = normalize_page_text(CLEANAIR_PAGES[0])
    lines = text.split("\n")
    assert lines[:4] == ["CITY AIR QUALITY MONITORING", "CleanAir Watch",
                         "A pilot project for understanding neighbourhood air pollution", lines[3]]
    assert lines[3].startswith(PURPOSE)
    # Kept attached, as before: the shared extractive selector matches question words against them.
    assert "1. Main Objective The main objective of CleanAir Watch" in text


@pytest.mark.parametrize(
    ("line", "text", "role", "body_start"),
    [
        ("1. Main Objective", "1. Main Objective", "objective", ""),
        ("6. Conclusion", "6. Conclusion", "conclusion", ""),
        ("3. How the Project Works", "3. How the Project Works", "approach", ""),
        ("2. The Problem Official monitoring stations are sparse.", "2. The Problem", "problem", "Official"),
        ("4. Expected Outcomes The pilot is expected to produce a report.", "4. Expected Outcomes", "outcomes",
         "The pilot"),
        ("6. Conclusion CleanAir Watch demonstrates value.", "6. Conclusion", "conclusion", "CleanAir Watch"),
        ("Objectives", "Objectives", "objective", ""),
        ("Executive Summary:", "Executive Summary", "summary", ""),
        ("Background", "Background", "problem", ""),
    ],
)
def test_section_headings_are_recognised(line, text, role, body_start):
    h = _parse_heading(line)
    assert h is not None and h.text == text and h.role == role
    assert h.body.startswith(body_start) if body_start else h.body == ""


@pytest.mark.parametrize(
    "line",
    [
        "The problem is that official stations are sparse.",
        "Objective measurements show a clear pattern.",
        "The main objective of CleanAir Watch is to make information useful.",
        "Conclusion of the pilot is expected next year.",
        "Residents may therefore experience pollution that is not reflected by the station.",
        "Risks include:",
        "- linkage of quasi-identifiers",
    ],
)
def test_ordinary_sentences_are_not_section_headings(line):
    h = _parse_heading(line)
    assert h is None or h.role is None


def test_overview_focus():
    assert overview_focus("What is the main objective of this document?") == FOCUS_OBJECTIVE
    assert overview_focus("What's the purpose of the paper?") == FOCUS_OBJECTIVE
    assert overview_focus("What are the key takeaways?") == FOCUS_TAKEAWAYS
    assert overview_focus("What is it all about?") == FOCUS_GENERAL
    assert overview_focus("Summarize this") == FOCUS_GENERAL


def _chunk(cid, text, page=1, index=0, start=None):
    md = {"page": page, "chunk_index": index}
    if start is not None:
        md.update(start_char=start, end_char=start + len(text))
    return {"id": cid, "document_id": "d", "text": text, "metadata": md}


def test_attached_headings_in_raw_chunks_are_split_off():
    chunks = [_chunk("d:p1:c0", "Field Guide\nThis guide describes how volunteers count birds in parks.\n"
                     "Objectives The survey aims to estimate the number of nesting pairs each spring.\n"
                     "Conclusion Counts were consistent between volunteers across all parks.")]
    general = build_overview(chunks, {"d": "guide.pdf"})
    assert "- Objectives The survey" not in general["answer"]
    assert "- The survey aims to estimate the number of nesting pairs each spring." in general["answer"]
    objective = build_overview(chunks, {"d": "guide.pdf"}, focus=FOCUS_OBJECTIVE)
    assert [ln for ln in objective["answer"].split("\n") if ln.startswith("- ")] == [
        "- The survey aims to estimate the number of nesting pairs each spring. [chunk_id=d:p1:c0]"]


def test_metadata_dates_and_labelled_notes_are_excluded():
    chunks = [_chunk("d:p1:c0", "Annual Garden Report\nPublished: 3 March 2025\nVersion 2.1 was released on 3 March 2025.\n"
                     "Author: Jane Example prepared this report for the committee.\n"
                     "NOTE - This copy is a draft and must not be cited.\n"
                     "The community garden grew vegetables for forty families this year.")]
    out = build_overview(chunks, {"d": "garden.pdf"})
    sentences = [ln for ln in out["answer"].split("\n") if ln.startswith("- ")]
    assert sentences == ["- The community garden grew vegetables for forty families this year. [chunk_id=d:p1:c0]"]


def test_duplicate_sentences_are_shown_once():
    repeated = "The library lends tools to residents free of charge."
    chunks = [_chunk("d:p1:c0", f"Tool Library\n{repeated} Members borrow drills and ladders every week.\n"
                     f"Conclusion\n{repeated}")]
    out = build_overview(chunks, {"d": "tools.pdf"})
    assert out["answer"].count(repeated) == 1


def test_sentences_spanning_a_chunk_boundary_are_never_shown():
    page = "Cats sleep for most of the afternoon. Older cats prefer warm sunny windowsills in winter."
    chunks = [_chunk("d:p1:c0", page[:50], index=0, start=0), _chunk("d:p1:c1", page[45:], index=1, start=45)]
    out = build_overview(chunks, {"d": "cats.pdf"})
    lines = [ln for ln in out["answer"].split("\n") if ln.startswith("- ")]
    assert lines == ["- Cats sleep for most of the afternoon. [chunk_id=d:p1:c0]"]


def test_sections_do_not_merge_text_across_pages():
    chunks = [_chunk("d:p1:c0", "1. Main Objective\nThe trial aims to reduce", page=1, start=0),
              _chunk("d:p2:c0", "waiting times in clinics by half within a year.", page=2, start=0)]
    # The only objective sentence is split across pages: neither page holds it whole.
    out = build_overview(chunks, {"d": "trial.pdf"}, focus=FOCUS_OBJECTIVE)
    assert out["refused"] and "The trial aims" not in out["answer"]


def test_objective_question_without_objective_section_refuses_instead_of_borrowing():
    # The opening sentence states an aim, but it is not in a section labelled as an objective.
    chunks = [_chunk("d:p1:c0", "Composting Guide\nThis guide aims to help households compost kitchen waste safely. "
                     "Compost needs a balance of green and brown material.\nMethod\nTurn the heap every week.")]
    out = build_overview(chunks, {"d": "compost.pdf"}, focus=FOCUS_OBJECTIVE)
    assert out["refused"] and out["refusal_reason"] == "insufficient_evidence" and out["citations"] == []
    assert "No section labelled as an objective" in out["answer"]
    assert "Nothing from other sections is shown in its place." in out["answer"]
    assert "aims to help" not in out["answer"]


def test_objective_answer_names_documents_without_an_objective_section():
    chunks = [_chunk("a:p1:c0", "Plan\n1. Objectives\nThe plan aims to plant two hundred trees by spring.", start=0),
              _chunk("b:p1:c0", "Notes\nThe volunteers met on Tuesday to discuss the planting schedule.", start=0)]
    for c in chunks:
        c["document_id"] = c["id"].split(":")[0]
    out = build_overview(chunks, {"a": "plan.pdf", "b": "notes.pdf"}, focus=FOCUS_OBJECTIVE)
    lines = out["answer"].split("\n")
    assert [ln for ln in lines if ln.startswith("- ")] == [
        "- The plan aims to plant two hundred trees by spring. [chunk_id=a:p1:c0]"]
    assert lines[-1].startswith("notes.pdf: No section labelled as an objective")
    assert "volunteers" not in out["answer"]


# --------------------------------------------- 2c. headings, section passages, rank 1


@pytest.mark.parametrize(
    ("question", "expected"),
    [("What problem does it solve?", PROBLEM), ("How does it work?", APPROACH)],
)
def test_specific_answers_contain_no_heading_text(question, expected):
    ws = _cleanair()
    turn = ws.ask(question)
    assert turn.mode == "retrieval" and not turn.refused
    sentences = [s for s, _ in _answer_sentences(turn.answer)]
    assert any(s.startswith(expected) for s in sentences), sentences
    for s in sentences:
        assert not re.match(r"^(\d+\.\s*)?(The Problem|How the Project Works|Main Objective|Expected Outcomes|"
                            r"Limitations|Conclusion)\b", s), s
    assert "The Problem Official" not in turn.answer and "How the Project Works" not in turn.answer
    _assert_grounded(ws, turn)  # the remaining sentence is still verbatim in its cited passage


def test_strip_answer_headings_only_removes_numbered_headings_found_in_the_passage():
    passages = {"x": "2. The Problem Official stations are sparse in most districts.",
                "y": "Design Patterns are reused across the codebase in many modules."}
    answer = ("Grounded extractive answer:\n"
              "- The Problem Official stations are sparse in most districts. [chunk_id=x]\n"
              "- Design Patterns are reused across the codebase in many modules. [chunk_id=y]\n\nCitations: [x, y]")
    out = strip_answer_headings(answer, passages).split("\n")
    assert out[1] == "- Official stations are sparse in most districts. [chunk_id=x]"
    assert out[2] == "- Design Patterns are reused across the codebase in many modules. [chunk_id=y]"  # unchanged
    assert out[0] == "Grounded extractive answer:" and out[-1] == "Citations: [x, y]"


def test_objective_answer_cites_only_objective_section_passages():
    ws = _cleanair()
    turn = ws.ask("What is the main objective?")
    passages = _passages(ws)
    assert turn.citations and all(re.search(r":p1:s\d+$", cid) for cid in turn.citations)
    for cid in turn.citations:
        text = passages[cid]["text"]
        assert text.startswith("1. Main Objective")
        for other in ("2. The Problem", "Official monitoring", "The pilot focuses", "3. How the Project Works"):
            assert other not in text
    assert {e["section"] for e in turn.evidence} == {"1. Main Objective"}
    assert [e["text"] for e in turn.evidence] == [passages[c]["text"] for c in turn.citations]
    _assert_grounded(ws, turn)


def test_section_passages_never_span_two_sections_and_cover_each_page():
    ws = _cleanair()
    passages = [p for ps in ws.section_passages.values() for p in ps]
    headings = re.compile(r"(?m)^\d\. (Main Objective|The Problem|How the Project Works|Expected Outcomes|"
                          r"Limitations|Conclusion)")
    for p in passages:
        assert len(headings.findall(p["text"])) <= 1, p["text"]
        assert len(p["text"]) <= 560
    by_page: dict = {}
    for p in sorted(passages, key=lambda p: (p["metadata"]["page"], p["metadata"]["chunk_index"])):
        by_page.setdefault(p["metadata"]["page"], []).append(p)
    for ps in by_page.values():
        assert ps[0]["metadata"]["start_char"] == 0
        for a, b in zip(ps, ps[1:], strict=False):
            assert b["metadata"]["start_char"] <= a["metadata"]["end_char"]  # no gaps


def test_section_passages_are_separate_from_retrieval_and_wiped_with_the_workspace():
    ws = _cleanair()
    other = _cleanair()
    retrieval_ids = {c["id"] for c in ws.index.all_chunks()}
    section_ids = {p["id"] for ps in ws.section_passages.values() for p in ps}
    assert section_ids and not (section_ids & retrieval_ids)
    assert not (section_ids & {p["id"] for ps in other.section_passages.values() for p in ps})
    doc_id = next(iter(ws.documents))
    ws.remove_document(doc_id)
    assert ws.section_passages == {}
    other.reset()
    assert other.section_passages == {}


def _turn(**kw):
    from measured_rag.visitor_pdf import ChatTurn

    base = dict(question="q", answer="a", refused=False, refusal_reason=None, citations=["c2"], evidence=[],
                mode="retrieval", top_passage={"chunk_id": "c1", "rank": 1})
    base.update(kw)
    return ChatTurn(**base)


def test_rank1_caption_does_not_claim_an_uncited_passage_is_more_relevant():
    from app.ui.pages.pdf_playground import rank1_caption

    uncited = rank1_caption(_turn())
    assert "more relevant" not in uncited
    assert "does not cite it" in uncited and "may not support the answer" in uncited
    assert "by retrieval score only" in uncited
    cited = rank1_caption(_turn(citations=["c1"]))
    assert "cites this passage" in cited and "more relevant" not in cited
    refused = rank1_caption(_turn(refused=True, citations=[]))
    assert "No answer is claimed" in refused and "more relevant" not in refused


def test_cleanair_how_does_it_work_rank1_is_uncited_and_labelled_so():
    from app.ui.pages.pdf_playground import rank1_caption

    ws = _cleanair()
    turn = ws.ask("How does it work?")
    # Retrieval ranks a Limitations/Conclusion passage first; the answer cites the Approach passage.
    top = turn.top_passage
    assert top is not None and top["chunk_id"] not in turn.citations
    assert "How the Project Works" not in top["text"]
    cited_text = " ".join(e["text"] for e in turn.evidence if e["chunk_id"] in turn.citations)
    assert APPROACH in cited_text
    caption = rank1_caption(turn)
    assert "does not cite it" in caption and "more relevant" not in caption


def test_overview_refuses_when_only_titles_and_metadata_exist():
    chunks = [_chunk("d:p1:c0", "Quarterly Report\nPublished: 3 March 2025\nTable of Contents\n1. Objectives")]
    for focus in (FOCUS_GENERAL, FOCUS_OBJECTIVE, FOCUS_TAKEAWAYS):
        out = build_overview(chunks, {"d": "q.pdf"}, focus=focus)
        assert out["refused"] and out["citations"] == [] and out["refusal_reason"] == "insufficient_evidence"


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
    assert "Highest-ranked retrieved passage (retrieval rank 1" in captions

    at.chat_input[0].set_value("what is it?").run()
    assert any("more specific question" in str(e.value) for e in at.error)
