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
   opening and explicitly headed summary sections (positional selection). Every
   sentence is copied verbatim from, and cited to, a chunk in the visitor's own
   index. The result is labelled as positional, not relevance-ranked.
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


def _looks_like_heading(line: str, prev: str | None, nxt: str | None) -> bool:
    s = line.strip()
    if not s or len(s) > _HEADING_MAX_CHARS or s[-1] in _TERMINAL + ",":
        return False
    if _is_bullet(s) or not (s[0].isupper() or s[0].isdigit()):
        return False
    prev_ends = prev is None or not prev.strip() or prev.strip()[-1] in _TERMINAL
    nxt_starts = nxt is None or not nxt.strip() or nxt.strip()[0].isupper() or nxt.strip()[0].isdigit()
    return prev_ends and nxt_starts


def normalize_page_text(text: str) -> str:
    """Rejoin visually wrapped lines; keep headings, list items and paragraphs.

    Words broken across lines with a hyphen are joined keeping the hyphen
    ("pattern-\\nbased" -> "pattern-based"): a genuine compound is never lost,
    at the cost of keeping a rare word-break hyphen.
    """
    text = _clean_chars(text or "")
    lines = [_clean_line(ln) for ln in text.split("\n")]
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
            or _looks_like_heading(line, prev, nxt)
            or _looks_like_heading(current, None, line)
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


# --- 3. positional overview -----------------------------------------------------

_LEAD_SECTIONS = ("abstract", "executive summary", "summary", "overview", "introduction", "purpose",
                  "objective", "objectives", "goal", "goals", "aim", "aims", "scope")
_CLOSING_SECTIONS = ("conclusion", "conclusions", "in summary", "summary and conclusion", "closing remarks")
_SECTION_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(" + "|".join(re.escape(s) for s in _LEAD_SECTIONS + _CLOSING_SECTIONS)
    + r")\s*:?\s*$",
    re.IGNORECASE,
)

OVERVIEW_LABEL = (
    "Document overview: sentences taken from the opening of each document and from sections "
    "headed as summaries, objectives or conclusions (positional selection, not a "
    "relevance-ranked answer)."
)


def _sentences_after(text: str, start_line: int, limit: int) -> list[str]:
    body = "\n".join(text.split("\n")[start_line:])
    picked: list[str] = []
    for raw in _split_sentences(body):
        cleaned = _clean_candidate(raw)
        # Complete sentences only: titles and headings carry no terminal punctuation.
        if _candidate_quality(raw, cleaned, 0) is None or cleaned[-1:] not in ".!?":
            continue
        picked.append(cleaned)
        if len(picked) >= limit:
            break
    return picked


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def build_overview(
    chunks: Iterable[Mapping[str, Any]],
    document_names: Mapping[str, str],
    *,
    max_passages: int = 5,
) -> dict[str, Any]:
    """Select cited overview sentences from the visitor's own chunks.

    Returns {"answer", "citations", "evidence", "refused", "refusal_reason"}.
    Every sentence is verified to occur verbatim (whitespace-collapsed) in the
    chunk it cites; unverifiable sentences are dropped.
    """
    by_doc: dict[str, list[Mapping[str, Any]]] = {}
    for c in chunks:
        doc_id = str(c.get("document_id") or "")
        if doc_id in document_names:
            by_doc.setdefault(doc_id, []).append(c)

    def order(c: Mapping[str, Any]) -> tuple[int, int]:
        md = c.get("metadata") or {}
        return (int(md.get("page") or 0), int(md.get("chunk_index") or 0))

    picks: list[tuple[Mapping[str, Any], list[str], str]] = []
    for doc_id in document_names:  # document upload order
        doc_chunks = sorted(by_doc.get(doc_id, []), key=order)
        if not doc_chunks:
            continue
        lead, closing = [], []
        for c in doc_chunks:
            lines = str(c.get("text") or "").split("\n")
            for i, line in enumerate(lines):
                m = _SECTION_RE.match(line)
                if not m:
                    continue
                name = m.group(1).lower()
                target = closing if name in _CLOSING_SECTIONS else lead
                sents = _sentences_after(str(c.get("text") or ""), i + 1, 1)
                if sents:
                    target.append((c, sents, m.group(1).strip()))
                break
        first = doc_chunks[0]
        opening = (first, _sentences_after(str(first.get("text") or ""), 0, 2), "opening")
        doc_picks = [opening] + lead[:2] + closing[-1:]
        seen_ids: set[str] = set()
        for c, sents, label in doc_picks:
            cid = str(c.get("id") or c.get("chunk_id") or "")
            if not sents or cid in seen_ids:
                continue
            seen_ids.add(cid)
            picks.append((c, sents, label))

    picks = picks[:max_passages]
    lines_out: list[str] = []
    citations: list[str] = []
    evidence: list[dict[str, Any]] = []
    for rank, (c, sents, label) in enumerate(picks, start=1):
        cid = str(c.get("id") or c.get("chunk_id") or "")
        chunk_text = str(c.get("text") or "")
        haystack = _collapse(chunk_text)
        verified = [s for s in sents if _collapse(s) and _collapse(s) in haystack]
        if not verified:
            continue
        md = c.get("metadata") or {}
        for s in verified:
            lines_out.append(f"- {s} [chunk_id={cid}]")
        citations.append(cid)
        evidence.append(
            {
                "chunk_id": cid,
                "rank": rank,
                "score": None,
                "document_name": document_names.get(str(c.get("document_id")), "document"),
                "page": md.get("page"),
                "section": label,
                "text": chunk_text[:2000],
            }
        )
    if not lines_out:
        return {
            "answer": "No overview could be assembled: no complete sentences were found in the "
                      "documents' opening or summary sections. Try a more specific question.",
            "citations": [],
            "evidence": evidence,
            "refused": True,
            "refusal_reason": "insufficient_evidence",
        }
    return {
        "answer": "\n".join(lines_out),
        "citations": citations,
        "evidence": evidence,
        "refused": False,
        "refusal_reason": None,
    }
