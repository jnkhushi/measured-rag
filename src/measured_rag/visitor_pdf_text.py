"""Text handling for visitor PDFs (public demo "Try with your own PDF" only).

Three deterministic, evidence-preserving steps. None of them is used by the
NIST pipeline, the benchmarks or the shared extractive generator.

1. ``normalize_page_text``: undo PDF layout artefacts before chunking. pypdf
   returns a line break at every visual line end and passes through control
   characters (for example a Word bullet glyph extracted as U+0007). The shared
   extractive selector splits sentences on line breaks, so unwrapped lines
   reached visitors as sentence fragments.
2. ``classify_question``: recognise document-level questions ("what is this
   about?", "what is the main objective of this document?") and questions with
   no content words. Lexical retrieval cannot answer the first kind, and for the
   second the shared relevance check has nothing to measure.
3. ``build_overview``: answer document-level questions from the document's
   structure: its opening paragraph and its labelled sections (objective,
   problem, approach, outcomes, conclusion), including numbered headings and
   headings glued to their paragraph. Objective and takeaway questions get the
   matching section (``overview_focus``). Every sentence is copied verbatim
   from, and cited to, a single chunk of the visitor's own index; titles,
   taglines, metadata, labelled notes and duplicates are left out. The result is
   labelled as positional, not relevance-ranked.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from measured_rag.generation.extractives import (
    _candidate_quality,
    _clean_candidate,
    _meaningful_terms,
    _split_sentences,
)

# --- 1. normalisation ---------------------------------------------------------

# Characters that commonly encode list bullets in extracted PDF text.
_BULLET_CHARS = "•‣⁃∙▪▫●◦■□–·"
_BULLET_LINE_RE = re.compile(rf"^\s*(?:[{_BULLET_CHARS}]|[-*+]|\d+[.)])\s+")
_TERMINAL = ".!?:;"
_HEADING_MAX_CHARS = 60


def _is_private_use(ch: str) -> bool:
    return unicodedata.category(ch) == "Co"


_SENTINEL = "\ufffc"  # stands in for a control/format/private-use code point


def _clean_chars(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for ch in text:
        if ch == "\n":
            out.append(ch)
        elif ch == "\u00ad":  # soft hyphen: invisible, never part of the text
            continue
        elif ch == "\t":
            out.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf") or _is_private_use(ch):
            # Control/format/private-use code points (e.g. U+0007, Symbol-font
            # bullets in U+F0xx) carry no text. At a line start they mark a list
            # item; anywhere else they become a space (see _clean_line).
            out.append(_SENTINEL)
        else:
            out.append(ch)
    return "".join(out)


_LEADING_MARKS_RE = re.compile(rf"^[\s{_SENTINEL}{_BULLET_CHARS}]+")


def _clean_line(line: str) -> str:
    m = _LEADING_MARKS_RE.match(line)
    if m and (_SENTINEL in m.group(0) or any(ch in _BULLET_CHARS for ch in m.group(0))):
        rest = line[m.end():].replace(_SENTINEL, " ")
        line = "- " + rest if rest.strip() else "-"
    line = line.replace(_SENTINEL, " ")
    return re.sub(r" {2,}", " ", line).strip()


def _is_bullet(line: str) -> bool:
    return bool(_BULLET_LINE_RE.match(line))


_MINOR_WORDS = frozenset({"a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "with", "by",
                          "at", "vs", "from", "&", "-", "–", "—"})
_SHORT_LINE_RATIO = 0.7
_SHORT_LINE_MIN_WIDTH = 50
_SHORT_LINE_MAX_CHARS = 120


def _title_like(text: str, max_words: int = 8) -> bool:
    """Heading-style wording: every word of 4+ letters is capitalised ("How the Project Works")."""
    words = text.split()
    if not words or len(words) > max_words or not (words[0][0].isupper() or words[0][0].isdigit()):
        return False
    for w in words:
        core = w.strip(":()\"'")
        if not core or core.lower() in _MINOR_WORDS:
            continue
        if len(core) >= 4 and core[0].isalpha() and not core[0].isupper():
            return False
    return True


def _starts_upper(line: str | None) -> bool:
    s = (line or "").strip()
    return not s or s[0].isupper() or s[0].isdigit()


def _looks_like_heading(line: str, prev: str | None, nxt: str | None, width: float = 0.0) -> bool:
    s = line.strip()
    if not s or s[-1] in _TERMINAL + ",":
        return False
    nxt_starts = _starts_upper(nxt)
    # Numbered headings ("1. Main Objective") stay attached to their paragraph, as before:
    # the shared extractive selector matches question words against them. The overview
    # parser (_parse_heading) splits them off.
    if _is_bullet(s) or not (s[0].isupper() or s[0].isdigit()):
        return False
    prev_s = (prev or "").strip()
    prev_ends = not prev_s or prev_s[-1] in _TERMINAL
    if len(s) <= _HEADING_MAX_CHARS and prev_ends and nxt_starts:
        return True
    # A line much shorter than the page's text width that ends without punctuation is a
    # standalone line (title, tagline, long heading), not part of a wrapped paragraph.
    if width >= _SHORT_LINE_MIN_WIDTH and not s.endswith("-"):
        short = width * _SHORT_LINE_RATIO
        prev_ok = prev_ends or len(prev_s) <= short
        return len(s) <= min(short, _SHORT_LINE_MAX_CHARS) and prev_ok and nxt_starts
    return False


def _text_width(lines: list[str]) -> float:
    """Typical full line length on a page (median of the non-trivial lines)."""
    lengths = sorted(len(ln) for ln in lines if len(ln) >= 25)
    if len(lengths) < 3:
        return 0.0
    mid = len(lengths) // 2
    return float(lengths[mid]) if len(lengths) % 2 else (lengths[mid - 1] + lengths[mid]) / 2.0


def normalize_page_text(text: str) -> str:
    """Rejoin visually wrapped lines; keep headings, list items and paragraphs.

    Words broken across lines with a hyphen are joined keeping the hyphen
    ("pattern-\\nbased" -> "pattern-based"): a genuine compound is never lost,
    at the cost of keeping a rare word-break hyphen.
    """
    text = _clean_chars(text or "")
    lines = [_clean_line(ln) for ln in text.split("\n")]
    width = _text_width(lines)
    blocks: list[str] = []
    current = ""
    for i, line in enumerate(lines):
        prev = lines[i - 1] if i > 0 else None
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if not line:
            if current:
                blocks.append(current)
                current = ""
            continue
        if line == "-":  # bare bullet glyph on its own line: attach to the next line
            if current:
                blocks.append(current)
            current = "-"
            continue
        starts_block = (
            not current
            or _is_bullet(line)
            or _looks_like_heading(line, prev, nxt, width)
            or _looks_like_heading(current, None, line, width)
        )
        if current == "-":
            current = "- " + line
        elif starts_block:
            if current:
                blocks.append(current)
            current = line
        elif current.endswith("-") and line[:1].isalpha():
            current = current + line
        else:
            current = current + " " + line
    if current:
        blocks.append(current)
    return "\n".join(blocks).strip()


# --- 2. question classification ----------------------------------------------

# Content words that, on their own, only point at the document as a whole.
_DOCUMENT_TERMS = {
    "all", "document", "doc", "paper", "pdf", "file", "report", "text", "project", "overview",
    "summary", "summarize", "summarise", "summariz", "summaris", "main", "purpose", "objective",
    "goal", "aim", "point", "idea", "topic", "gist", "key", "takeaway", "central", "theme", "them",
    "overall", "general", "whole", "high-level", "brief", "briefly", "short", "content",
    "subject", "thing", "intent", "intention", "focu", "focus", "core", "big", "picture",
}
# At least one of these must appear for a question to count as document-level.
_OVERVIEW_CUE_RE = re.compile(
    r"\b(about|summar\w*|overview|gist|purpose|objectives?|goals?|aims?|main\s+(idea|point|topic|focus)s?|"
    r"key\s+(points?|takeaways?|ideas?)|takeaways?|themes?|tl;?dr|high-level)\b",
    re.IGNORECASE,
)

QUESTION_SPECIFIC = "specific"
QUESTION_OVERVIEW = "overview"
QUESTION_VAGUE = "vague"


def classify_question(question: str) -> str:
    terms = _meaningful_terms(question or "")
    if _OVERVIEW_CUE_RE.search(question or "") and terms <= _DOCUMENT_TERMS:
        return QUESTION_OVERVIEW
    if not terms:
        return QUESTION_VAGUE
    return QUESTION_SPECIFIC


# --- 3. structural overview -----------------------------------------------------
#
# Document-level answers are assembled from the document's structure: its opening
# paragraph and its labelled sections (objective, problem, approach, outcomes,
# conclusion). Sentences are copied verbatim from the visitor's own chunks and cited
# to the chunk that contains them; nothing is paraphrased or generated.

ROLE_INTRO = "intro"
ROLE_SUMMARY = "summary"
ROLE_OBJECTIVE = "objective"
ROLE_PROBLEM = "problem"
ROLE_APPROACH = "approach"
ROLE_OUTCOMES = "outcomes"
ROLE_LIMITATIONS = "limitations"
ROLE_CONCLUSION = "conclusion"
ROLE_OTHER = "other"

# First match wins ("Summary and Conclusion" is a conclusion).
_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern))
    for role, pattern in (
        (ROLE_CONCLUSION, r"\b(conclusions?|concluding|closing remarks|final remarks)\b"),
        (ROLE_SUMMARY, r"\b(abstract|executive summary|summary|introduction|overview)\b"),
        (ROLE_OBJECTIVE, r"\b(objectives?|aims?|goals?|purpose|mission)\b"),
        (ROLE_PROBLEM, r"\b(problems?|challenges?|motivation|background|rationale)\b"),
        (ROLE_APPROACH, r"\b(approach|methods?|methodology|solution|design|architecture|implementation)\b"
                        r"|\bhow\b.*\bworks?\b"),
        (ROLE_OUTCOMES, r"\b(outcomes?|results?|findings|deliverables|impact|benefits)\b"),
        (ROLE_LIMITATIONS, r"\b(limitations?|risks?|caveats?)\b"),
    )
)
# A heading glued to its paragraph ("2. The Problem Official stations ...") is only split
# off when the heading ends in one of these words.
_HEADING_LAST_WORDS = frozenset({
    "abstract", "summary", "introduction", "overview", "conclusion", "conclusions", "remarks",
    "objective", "objectives", "aim", "aims", "goal", "goals", "purpose", "mission", "problem",
    "problems", "challenge", "challenges", "motivation", "background", "rationale", "approach",
    "method", "methods", "methodology", "solution", "design", "architecture", "implementation",
    "work", "works", "outcome", "outcomes", "result", "results", "findings", "deliverables",
    "impact", "benefits", "limitation", "limitations", "risks", "caveats",
})
_ROLE_TITLES = {
    ROLE_INTRO: "Opening",
    ROLE_SUMMARY: "Summary",
    ROLE_OBJECTIVE: "Objective",
    ROLE_PROBLEM: "Problem",
    ROLE_APPROACH: "Approach",
    ROLE_OUTCOMES: "Outcomes",
    ROLE_LIMITATIONS: "Limitations",
    ROLE_CONCLUSION: "Conclusion",
}

_SECTION_NUMBER_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+(?=\S)")
_TITLE_BLOCK_MAX_WORDS = 5  # before any body text, longer role-bearing lines are titles
_MIN_SENTENCE_WORDS = 5

# Labelled notes, disclaimers and metadata: never overview sentences.
_LABELLED_NOTE_RE = re.compile(
    r"^(?:[A-Z][A-Z0-9&/]+\s+){0,4}[A-Z][A-Z0-9&/]+\s*[:|\-–—�]\s"
)
_METADATA_RE = re.compile(
    r"^(?:published|publication date|date|version|revision|author|authors|prepared by|written by|"
    r"copyright|©|all rights reserved|page \d|last updated|updated|doi|isbn|issn|keywords|"
    r"contact|email|tel|phone)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4})\b",
    re.IGNORECASE,
)
_NO_OBJECTIVE_NOTE = "No section labelled as an objective, with a complete sentence that can be cited, was found."

FOCUS_GENERAL = "general"
FOCUS_OBJECTIVE = "objective"
FOCUS_TAKEAWAYS = "takeaways"

_FOCUS_OBJECTIVE_RE = re.compile(r"\b(objectives?|aims?|goals?|purpose|intent(?:ion)?|mission)\b", re.IGNORECASE)
_FOCUS_TAKEAWAYS_RE = re.compile(r"\b(takeaways?|conclusions?|conclude)\b", re.IGNORECASE)

_POSITIONAL = "positional selection, not a relevance-ranked answer"
OVERVIEW_LABEL = (
    "Document overview: sentences copied from each document's opening and from its labelled "
    f"sections (objective, problem, approach, outcomes, conclusion); {_POSITIONAL}."
)
OBJECTIVE_LABEL = (
    "Document objective: sentences copied from the section each document labels as its "
    f"objective; {_POSITIONAL}."
)
TAKEAWAYS_LABEL = (
    f"Key takeaways: sentences copied from each document's conclusion and outcomes sections; {_POSITIONAL}."
)


def overview_focus(question: str) -> str:
    """Which part of the document an overview question asks for."""
    q = question or ""
    if _FOCUS_OBJECTIVE_RE.search(q):
        return FOCUS_OBJECTIVE
    if _FOCUS_TAKEAWAYS_RE.search(q):
        return FOCUS_TAKEAWAYS
    return FOCUS_GENERAL


def _role_of(phrase: str) -> str | None:
    low = phrase.lower()
    for role, pattern in _ROLE_PATTERNS:
        if pattern.search(low):
            return role
    return None


def _heading_word(word: str) -> bool:
    core = word.strip(":()\"'")
    return bool(core) and (core[0].isupper() or core[0].isdigit() or core.lower() in _MINOR_WORDS)


class _Heading:
    __slots__ = ("text", "role", "number", "body", "words")

    def __init__(self, text: str, role: str | None, number: tuple[int, ...] | None, body: str, words: int):
        self.text, self.role, self.number, self.body, self.words = text, role, number, body, words


def _parse_heading(line: str) -> _Heading | None:
    """Recognise a heading line, or a heading glued to the start of its paragraph."""
    s = line.strip()
    m = _SECTION_NUMBER_RE.match(s)
    number = tuple(int(x) for x in m.group(1).split(".")) if m else None
    rest = s[m.end():] if m else s
    if not rest or not (rest[0].isupper() or rest[0].isdigit()):
        return None
    words = rest.split()
    # Whole line: short, no sentence punctuation. A colon only ends a heading in title case
    # ("Risks include:" introduces a list).
    if (
        rest[-1] not in ".!?,;"
        and len(words) <= 10
        and len(s) <= 90
        and (not rest.endswith(":") or _title_like(rest, max_words=10))
    ):
        return _Heading(s.rstrip(":").strip(), _role_of(rest), number, "", len(words))
    # Glued heading: title-case words ending in a section word, then a capitalised sentence.
    max_words = 6 if number else 4
    for k in range(min(max_words, len(words) - 1), 0, -1):
        head = words[:k]
        if not all(_heading_word(w) for w in head):
            continue
        if head[-1].strip(":").lower() not in _HEADING_LAST_WORDS:
            continue
        if not _starts_upper(words[k]):
            continue
        role = _role_of(" ".join(head))
        if role is None:
            continue
        body = rest.split(None, k)[k]
        prefix = s[: len(s) - len(rest)]
        return _Heading((prefix + " ".join(head)).rstrip(":").strip(), role, number, body, k)
    if number:
        return _Heading("", None, number, rest, 0)  # numbered paragraph or list item
    return None


def _continues(number: tuple[int, ...], last: tuple[int, ...] | None) -> bool:
    if last is None:
        return number[0] == 1
    if len(number) > 1:
        return number[0] in (last[0], last[0] + 1)
    return number[0] == last[0] + 1


def _is_note_or_metadata(sentence: str) -> bool:
    s = sentence.strip()
    if _LABELLED_NOTE_RE.match(s) or _METADATA_RE.match(s):
        return True
    return bool(_DATE_RE.search(s)) and len(s.split()) < 12


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _chunk_id(c: Mapping[str, Any]) -> str:
    return str(c.get("id") or c.get("chunk_id") or "")


def _md(c: Mapping[str, Any]) -> Mapping[str, Any]:
    return c.get("metadata") or {}


def _page_units(doc_chunks: list[Mapping[str, Any]]) -> list[tuple[int, str, list[Mapping[str, Any]]]]:
    """(page, page text, chunks) per page, the page text rebuilt from chunk offsets.

    If the offsets are missing or inconsistent, each chunk is its own unit, so a
    sentence is never assembled from text that no single chunk contains.
    """
    pages: dict[int, list[Mapping[str, Any]]] = {}
    for c in doc_chunks:
        pages.setdefault(int(_md(c).get("page") or 0), []).append(c)
    units: list[tuple[int, str, list[Mapping[str, Any]]]] = []
    for page in sorted(pages):
        cs = sorted(pages[page], key=lambda c: int(_md(c).get("chunk_index") or 0))
        text = _rebuild(cs)
        if text is None:
            units.extend((page, str(c.get("text") or ""), [c]) for c in cs)
        else:
            units.append((page, text, cs))
    return units


def _rebuild(cs: list[Mapping[str, Any]]) -> str | None:
    spans = []
    for c in cs:
        start, end, text = _md(c).get("start_char"), _md(c).get("end_char"), str(c.get("text") or "")
        if not isinstance(start, int) or not isinstance(end, int) or end - start != len(text) or start < 0:
            return None
        spans.append((start, text))
    size = max(start + len(text) for start, text in spans)
    buf: list[str | None] = [None] * size
    for start, text in spans:
        for i, ch in enumerate(text):
            if buf[start + i] is not None and buf[start + i] != ch:
                return None
            buf[start + i] = ch
    return "".join(ch if ch is not None else " " for ch in buf)


class _Sentence:
    __slots__ = ("role", "heading", "section", "page", "chunk", "text")

    def __init__(self, role: str, heading: str, section: int, page: int, chunk: Mapping[str, Any], text: str):
        self.role, self.heading, self.section = role, heading, section
        self.page, self.chunk, self.text = page, chunk, text


def _document_sentences(doc_chunks: list[Mapping[str, Any]]) -> list[_Sentence]:
    """Complete, citable sentences of one document, each tagged with its section."""
    out: list[_Sentence] = []
    role, heading, section = ROLE_INTRO, "", 0
    seen_body = False
    numbered_doc = False
    last_number: tuple[int, ...] | None = None
    for page, text, cs in _page_units(doc_chunks):
        hay = [(c, _collapse(str(c.get("text") or ""))) for c in cs]
        for line in text.split("\n"):
            if not line.strip():
                continue
            closed = False  # a labelled note ends the rest of its paragraph
            h = _parse_heading(line)
            body = line
            if h is not None:
                body = h.body
                new_role: str | None = None
                if h.role and h.text:
                    if seen_body or h.words <= _TITLE_BLOCK_MAX_WORDS:
                        new_role = h.role
                elif seen_body and h.text and h.number and _continues(h.number, last_number):
                    new_role = ROLE_OTHER
                elif seen_body and h.text and not h.number and not numbered_doc:
                    new_role = ROLE_OTHER
                elif seen_body and not h.text and h.number and last_number and _continues(h.number, last_number):
                    new_role = ROLE_OTHER  # unrecognised numbered section glued to its text
                if new_role is not None:
                    role, heading, section = new_role, h.text, section + 1
                    if h.number:
                        last_number = h.number
                        numbered_doc = True
            if not body.strip():
                continue
            seen_body = True
            for raw in _split_sentences(body):
                cleaned = _clean_candidate(raw)
                if not cleaned or closed:
                    continue
                if _is_note_or_metadata(cleaned):
                    closed = True  # what follows a note belongs to the note
                    continue
                if (
                    cleaned[-1] not in ".!?"
                    or not (cleaned[0].isupper() or cleaned[0].isdigit())
                    or len(cleaned.split()) < _MIN_SENTENCE_WORDS
                    or _candidate_quality(raw, cleaned, 0) is None
                ):
                    continue
                needle = _collapse(cleaned)
                chunk = next((c for c, h_text in hay if needle in h_text), None)
                if chunk is None:
                    continue  # spans a chunk boundary: no single passage can be cited
                out.append(_Sentence(role, heading, section, page, chunk, cleaned))
    return out


def _take(sentences: list[_Sentence], roles: tuple[str, ...], limit: int) -> list[_Sentence]:
    return [s for s in sentences if s.role in roles][:limit]


def _general(sentences: list[_Sentence]) -> list[_Sentence]:
    picks = _take(sentences, (ROLE_INTRO,), 2) or _take(sentences, (ROLE_SUMMARY,), 2)
    for role in (ROLE_OBJECTIVE, ROLE_PROBLEM, ROLE_APPROACH, ROLE_OUTCOMES, ROLE_CONCLUSION):
        picks += _take(sentences, (role,), 1)
    position = {id(s): i for i, s in enumerate(sentences)}
    return sorted(picks, key=lambda s: position[id(s)]) or sentences[:2]  # document order


def _select(sentences: list[_Sentence], focus: str) -> tuple[list[_Sentence], str | None]:
    """Sentences for one document, and a note when the requested section is missing."""
    if focus == FOCUS_OBJECTIVE:
        # Only the labelled objective section: sentences from other sections are never
        # borrowed, even when they mention an aim.
        picks = _take(sentences, (ROLE_OBJECTIVE,), 3)
        if picks:
            return picks, None
        return [], _NO_OBJECTIVE_NOTE
    if focus == FOCUS_TAKEAWAYS:
        picks = _take(sentences, (ROLE_CONCLUSION,), 2) + _take(sentences, (ROLE_OUTCOMES,), 1)
        if picks:
            return picks, None
        return _general(sentences), "No conclusion or outcomes section was found; showing the general overview."
    return _general(sentences), None


def _dedupe(picks: list[_Sentence], seen: list[str]) -> list[_Sentence]:
    out = []
    for s in picks:
        key = _collapse(s.text).lower()
        if any(key in k or k in key for k in seen):
            continue
        seen.append(key)
        out.append(s)
    return out


def build_overview(
    chunks: Iterable[Mapping[str, Any]],
    document_names: Mapping[str, str],
    *,
    focus: str = FOCUS_GENERAL,
) -> dict[str, Any]:
    """Select cited sentences from the visitor's own chunks.

    Returns {"label", "answer", "citations", "evidence", "refused", "refusal_reason"}.
    Every sentence is verified to occur verbatim (whitespace-collapsed) in the
    chunk it cites; unverifiable sentences are dropped.
    """
    by_doc: dict[str, list[Mapping[str, Any]]] = {}
    for c in chunks:
        doc_id = str(c.get("document_id") or "")
        if doc_id in document_names:
            by_doc.setdefault(doc_id, []).append(c)

    lines_out: list[str] = []
    citations: list[str] = []
    evidence: dict[str, dict[str, Any]] = {}
    seen: list[str] = []
    missing: list[str] = []
    for doc_id, doc_name in document_names.items():  # document upload order
        sentences = _document_sentences(by_doc.get(doc_id, []))
        picks, note = _select(sentences, focus)
        picks = _dedupe(picks, seen)
        if not picks:
            if note and doc_id in by_doc:
                missing.append(f"{doc_name}: {note}")
            continue
        if note:
            lines_out.append(f"{doc_name}: {note}")
        group: tuple[int, int] | None = None
        for s in picks:
            cid = _chunk_id(s.chunk)
            haystack = _collapse(str(s.chunk.get("text") or ""))
            if not cid or _collapse(s.text) not in haystack:
                continue  # defensive: never show a sentence its cited passage lacks
            if group != (s.section, s.page):
                group = (s.section, s.page)
                title = _ROLE_TITLES.get(s.role, "Section")
                where = '"' + s.heading + '", ' if s.heading else ""
                page = s.page if s.page else "—"
                lines_out.append(f"{title} ({where}{doc_name}, page {page}):")
            lines_out.append(f"- {s.text} [chunk_id={cid}]")
            if cid not in evidence:
                citations.append(cid)
                evidence[cid] = {
                    "chunk_id": cid,
                    "rank": len(evidence) + 1,
                    "score": None,
                    "document_name": doc_name,
                    "page": _md(s.chunk).get("page"),
                    "section": s.heading or _ROLE_TITLES.get(s.role, ""),
                    "text": str(s.chunk.get("text") or "")[:2000],
                }
            elif s.heading and s.heading not in str(evidence[cid]["section"]):
                evidence[cid]["section"] = f"{evidence[cid]['section']}; {s.heading}"

    label = {FOCUS_OBJECTIVE: OBJECTIVE_LABEL, FOCUS_TAKEAWAYS: TAKEAWAYS_LABEL}.get(focus, OVERVIEW_LABEL)
    if not citations:
        if focus == FOCUS_OBJECTIVE:
            message = (f"{_NO_OBJECTIVE_NOTE} Nothing from other sections is shown in its place. "
                       "Ask \"What is this document about?\" for an overview, or ask a more specific question.")
        else:
            message = ("No overview could be assembled: no complete sentences were found in the "
                       "documents' opening or labelled sections. Try a more specific question.")
        return {
            "label": label,
            "answer": message,
            "citations": [],
            "evidence": [],
            "refused": True,
            "refusal_reason": "insufficient_evidence",
        }
    return {
        "label": label,
        "answer": "\n".join(lines_out + missing),
        "citations": citations,
        "evidence": list(evidence.values()),
        "refused": False,
        "refusal_reason": None,
    }


# --- 4. section-aligned passages and answer presentation --------------------------


def _is_section_boundary(line: str) -> bool:
    """A line that starts a labelled section: a whole-line heading, or a numbered one glued to its text.

    Unnumbered glued headings are not boundaries: "Design Patterns are used ..." could be
    an ordinary sentence.
    """
    h = _parse_heading(line)
    return bool(h and h.text and h.role and (not h.body or h.number))


def split_sections(text: str) -> list[tuple[int, str]]:
    """Split normalised page text at labelled section headings.

    Returns (offset, segment) pairs that cover the text exactly, so a passage chunked
    from one segment never spans two sections ("1. Main Objective" and "2. The Problem").
    """
    starts = [0]
    pos = 0
    for line in text.split("\n"):
        if pos and _is_section_boundary(line):
            starts.append(pos)
        pos += len(line) + 1
    bounds = starts + [len(text)]
    return [(bounds[i], text[bounds[i]:bounds[i + 1]]) for i in range(len(starts)) if bounds[i] < bounds[i + 1]]


_ANSWER_LINE_RE = re.compile(r"^(- )(.+?)( \[chunk_id=([^\]]+)\])$")


def strip_answer_headings(answer: str, passages: Mapping[str, str]) -> str:
    """Remove section headings that the shared extractive selector kept in answer sentences.

    The shared selector treats a line as a sentence, so a numbered heading glued to its
    paragraph ("2. The Problem Official monitoring stations ...") reaches the answer as
    "The Problem Official monitoring stations ...". A heading is removed only when the
    cited passage has it as a numbered heading at the start of a line, directly before
    the sentence; the rest of the sentence is kept word for word. Other lines are unchanged.
    """
    out = []
    for line in (answer or "").split("\n"):
        m = _ANSWER_LINE_RE.match(line)
        passage = passages.get(m.group(4)) if m else None
        if m and passage:
            sentence = m.group(2)
            h = _parse_heading(sentence)
            if h and h.text and h.role and h.body:
                name = _SECTION_NUMBER_RE.sub("", h.text, count=1)
                body_words = h.body.split()[:3]
                pattern = (
                    r"(?m)^[ \t]*\d{1,2}(?:\.\d{1,2})*\.?[ \t]+" + re.escape(name) + r":?\s+"
                    + r"\s+".join(re.escape(w) for w in body_words)
                )
                if re.search(pattern, passage) and _collapse(h.body) in _collapse(passage):
                    line = m.group(1) + h.body + m.group(3)
        out.append(line)
    return "\n".join(out)