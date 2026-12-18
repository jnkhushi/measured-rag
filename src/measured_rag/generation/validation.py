"""Deterministic, reusable validation primitives for query reliability (P2 Stage A).

This module provides heuristic/lexical baseline helpers for:
- evidence relevance assessment,
- citation normalization and validation,
- conservative grounding assessment.

Important limitations (explicit, by design):
- Lexical overlap is a baseline signal only; it does not prove semantic relevance,
  entailment, factual correctness, or completeness.
- Raw retriever scores (dense/BM25/RRF) are not used as universal confidence
  thresholds because they are not calibrated equivalently across strategies.
- Grounding checks are heuristic (plausible lexical support), not semantic
  entailment verification. No LLM-based verifier is used.

No existing pipelines/generators/UI are modified by this module in Stage A.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "with", "by", "is", "are", "was",
    "were", "be", "been", "being", "what", "how", "why", "when", "where", "which", "who", "whom",
    "do", "does", "did", "can", "could", "should", "would", "about", "into", "from", "as", "at",
    "it", "its", "this", "that", "these", "those", "i", "you", "we", "they", "me", "my", "your",
    "please", "tell", "explain", "define", "describe", "give",
}

_RELEVANCE_METHOD = "lexical_overlap_heuristic"
_GROUNDING_METHOD = "lexical_support_heuristic"
_RELEVANCE_LIMITATIONS = (
    "Lexical-overlap baseline: does not capture semantic relevance, negation, or sufficiency; "
    "retriever scores are intentionally not used as cross-strategy confidence thresholds."
)
_GROUNDING_LIMITATIONS = (
    "Heuristic grounding only: verifies citation resolution and plausible lexical support in cited "
    "evidence; does not prove semantic entailment or factual correctness."
)


def _safe_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:
        return None


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _normalize_term(token: str) -> str:
    t = token.lower().strip("-_")
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("es"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s"):
        t = t[:-1]
    return t


def _meaningful_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for tok in _tokenize(text):
        if len(tok) < 3 or tok in _STOPWORDS:
            continue
        norm = _normalize_term(tok)
        if len(norm) < 3 or norm in _STOPWORDS:
            continue
        terms.add(norm)
    return terms


def _term_overlap(question_terms: set[str], text: str) -> tuple[int, list[str]]:
    """Return (overlap_count, matched_question_terms) with light variation tolerance."""
    if not question_terms:
        return (0, [])
    e_terms = _meaningful_terms(text)
    matched = set(question_terms & e_terms)
    # variation-tolerant prefix fallback for longer terms (aligned with extractive baseline)
    for qt in question_terms - matched:
        for et in e_terms:
            if len(qt) >= 5 and len(et) >= 5 and (qt.startswith(et[:4]) or et.startswith(qt[:4])):
                matched.add(qt)
                break
    matched_list = sorted(matched)
    return (len(matched_list), matched_list)


def _coerce_evidence_items(evidence: Any) -> tuple[list[dict[str, Any]], bool]:
    """Coerce evidence into normalized items. Returns (items, malformed_input)."""
    if evidence is None:
        return ([], False)
    # treat string/bytes as malformed container (not iterable evidence)
    if isinstance(evidence, (str, bytes)):
        return ([], True)
    if not isinstance(evidence, Iterable):
        return ([], True)
    items: list[dict[str, Any]] = []
    malformed = False
    for idx, ev in enumerate(evidence):
        if isinstance(ev, Mapping):
            cid_raw = ev.get("chunk_id", ev.get("id"))
            cid = _safe_str(cid_raw)
            text_raw = ev.get("text", ev.get("chunk_text", ""))
            text = _safe_str(text_raw)
            items.append(
                {
                    "chunk_id": cid if cid is not None else "",
                    "text": text if text is not None else "",
                    "index": idx,
                }
            )
        else:
            malformed = True
    return (items, malformed)


def assess_evidence_relevance(
    question: Any,
    evidence: Any,
    *,
    min_overlap: int = 1,
    min_chunks_with_overlap: int = 1,
    treat_no_meaningful_terms_as_relevant: bool = True,
) -> dict[str, Any]:
    """Assess question-evidence relevance using a deterministic lexical-overlap baseline.

    Thresholds (configurable, safe defaults):
    - min_overlap: minimum matched meaningful question terms (aggregate across a chunk)
      required for a chunk to count as overlapping.
    - min_chunks_with_overlap: minimum number of chunks meeting min_overlap.
    - treat_no_meaningful_terms_as_relevant: when the question yields no meaningful
      terms, relevance cannot be assessed lexically; default True avoids forcing refusal
      in ambiguous cases (aligned with existing behavior) but is reported explicitly.

    Retriever scores are not used as confidence thresholds. Result is heuristic.
    """
    malformed_question = not isinstance(question, str) and question is not None
    q_text = question if isinstance(question, str) else (_safe_str(question) or "")
    items, malformed_evidence = _coerce_evidence_items(evidence)

    # normalize thresholds defensively
    try:
        min_overlap_n = int(min_overlap)
    except Exception:
        min_overlap_n = 1
    try:
        min_chunks_n = int(min_chunks_with_overlap)
    except Exception:
        min_chunks_n = 1
    if min_overlap_n < 0:
        min_overlap_n = 0
    if min_chunks_n < 1:
        min_chunks_n = 1

    q_terms = _meaningful_terms(q_text)
    thresholds = {
        "min_overlap": min_overlap_n,
        "min_chunks_with_overlap": min_chunks_n,
        "treat_no_meaningful_terms_as_relevant": bool(treat_no_meaningful_terms_as_relevant),
    }

    if not items:
        return {
            "relevant": False,
            "reason": "no_evidence",
            "question_terms": sorted(q_terms),
            "matched_terms": [],
            "max_overlap": 0,
            "total_overlap": 0,
            "chunk_overlap_counts": [],
            "chunks_with_overlap": [],
            "thresholds": thresholds,
            "method": _RELEVANCE_METHOD,
            "heuristic": True,
            "limitations": _RELEVANCE_LIMITATIONS,
            "malformed_input": bool(malformed_question or malformed_evidence),
        }

    if not q_terms:
        relevant = bool(treat_no_meaningful_terms_as_relevant)
        reason = "no_meaningful_question_terms"
        return {
            "relevant": relevant,
            "reason": reason,
            "question_terms": [],
            "matched_terms": [],
            "max_overlap": 0,
            "total_overlap": 0,
            "chunk_overlap_counts": [{"chunk_id": it["chunk_id"], "overlap": 0, "matched_terms": []} for it in items],
            "chunks_with_overlap": [],
            "thresholds": thresholds,
            "method": _RELEVANCE_METHOD,
            "heuristic": True,
            "limitations": _RELEVANCE_LIMITATIONS,
            "malformed_input": bool(malformed_question or malformed_evidence),
        }

    chunk_overlap_counts: list[dict[str, Any]] = []
    chunks_with_overlap: list[str] = []
    all_matched: set[str] = set()
    max_overlap = 0
    total_overlap = 0
    for it in items:
        overlap, matched = _term_overlap(q_terms, it.get("text") or "")
        total_overlap += overlap
        if overlap > max_overlap:
            max_overlap = overlap
        all_matched.update(matched)
        meets = overlap >= min_overlap_n and (overlap > 0 or min_overlap_n == 0)
        if meets:
            chunks_with_overlap.append(str(it.get("chunk_id") or ""))
        chunk_overlap_counts.append(
            {
                "chunk_id": str(it.get("chunk_id") or ""),
                "overlap": overlap,
                "matched_terms": matched,
            }
        )

    relevant = len(chunks_with_overlap) >= min_chunks_n and max_overlap >= min_overlap_n
    reason = "meaningful_term_overlap" if relevant else "insufficient_relevant_evidence"
    return {
        "relevant": relevant,
        "reason": reason,
        "question_terms": sorted(q_terms),
        "matched_terms": sorted(all_matched),
        "max_overlap": max_overlap,
        "total_overlap": total_overlap,
        "chunk_overlap_counts": chunk_overlap_counts,
        "chunks_with_overlap": chunks_with_overlap,
        "thresholds": thresholds,
        "method": _RELEVANCE_METHOD,
        "heuristic": True,
        "limitations": _RELEVANCE_LIMITATIONS,
        "malformed_input": bool(malformed_question or malformed_evidence),
    }


def _coerce_id_list(values: Any) -> tuple[list[str], bool]:
    """Return (list of stringified ids, malformed). None/empty -> ([], False)."""
    if values is None:
        return ([], False)
    if isinstance(values, (str, bytes)):
        # treat a single id string as one citation for convenience? or malformed container?
        # Be safe and explicit: accept string as a single id value.
        s = _safe_str(values)
        return ([s] if s is not None else [], s is None)
    if isinstance(values, Mapping):
        return ([], True)
    if not isinstance(values, Iterable):
        return ([], True)
    out: list[str] = []
    malformed = False
    for v in values:
        s = _safe_str(v)
        if s is None:
            malformed = True
            continue
        out.append(s)
    return (out, malformed)


def validate_citations(
    citations: Any,
    evidence_chunk_ids: Any,
) -> dict[str, Any]:
    """Normalize and validate citation IDs against retrieved evidence chunk IDs.

    - Normalization is safe string coercion only; IDs are never invented or repaired.
    - Valid citations are those present in retrieved evidence (exact string match).
    - Duplicates are detected; deterministic unique lists preserve first-seen order.
    - Valid citations are a subset of retrieved evidence IDs by construction.
    """
    raw_citations, malformed_citations = _coerce_id_list(citations)
    evidence_ids, malformed_evidence = _coerce_id_list(evidence_chunk_ids)

    # evidence set preserves deterministic unique order of first appearance
    evidence_seen: set[str] = set()
    evidence_unique: list[str] = []
    for eid in evidence_ids:
        if eid not in evidence_seen:
            evidence_seen.add(eid)
            evidence_unique.append(eid)
    evidence_set = set(evidence_unique)

    seen: set[str] = set()
    counts: dict[str, int] = {}
    normalized_unique: list[str] = []
    valid_citations: list[str] = []
    invalid_citations: list[str] = []
    duplicate_citations: list[str] = []
    for cid in raw_citations:
        counts[cid] = counts.get(cid, 0) + 1
        if cid in seen:
            if cid not in duplicate_citations:
                duplicate_citations.append(cid)
            continue
        seen.add(cid)
        normalized_unique.append(cid)
        if cid in evidence_set:
            valid_citations.append(cid)
        else:
            invalid_citations.append(cid)

    missing_citations = len(normalized_unique) == 0
    total_unique = len(normalized_unique)
    citation_precision = (len(valid_citations) / total_unique) if total_unique > 0 else None
    all_valid = total_unique > 0 and len(invalid_citations) == 0
    # by construction valid_citations ⊆ evidence_set
    subset_ok = all(cid in evidence_set for cid in valid_citations)

    return {
        "normalized_citations": normalized_unique,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "duplicate_citations": duplicate_citations,
        "missing_citations": missing_citations,
        "counts": {
            "input_total": len(raw_citations),
            "unique_total": total_unique,
            "valid": len(valid_citations),
            "invalid": len(invalid_citations),
            "duplicate_unique": len(duplicate_citations),
        },
        "citation_precision": citation_precision,
        "all_valid": all_valid,
        "valid_subset_of_evidence": subset_ok,
        "evidence_chunk_ids": evidence_unique,
        "malformed_input": bool(malformed_citations or malformed_evidence),
    }


def assess_grounding(
    answer: Any,
    citations: Any,
    evidence: Any,
    *,
    require_citations_for_nonempty_answer: bool = True,
    min_support_overlap: int = 1,
    treat_no_meaningful_answer_terms_as_supported: bool = False,
) -> dict[str, Any]:
    """Conservative heuristic grounding assessment.

    Verifies that citations resolve to retrieved evidence and checks for plausible
    lexical support of the answer in cited evidence text. This is NOT semantic
    entailment verification and does not prove factual correctness.
    """
    malformed_answer = not isinstance(answer, str) and answer is not None
    a_text = answer if isinstance(answer, str) else (_safe_str(answer) or "")
    items, malformed_evidence = _coerce_evidence_items(evidence)
    evidence_ids = [str(it.get("chunk_id") or "") for it in items]
    citation_result = validate_citations(citations, evidence_ids)

    try:
        min_support_n = int(min_support_overlap)
    except Exception:
        min_support_n = 1
    if min_support_n < 0:
        min_support_n = 0

    # index evidence by chunk_id (first occurrence)
    by_id: dict[str, dict[str, Any]] = {}
    for it in items:
        cid = str(it.get("chunk_id") or "")
        if cid and cid not in by_id:
            by_id[cid] = it

    a_terms = _meaningful_terms(a_text)
    valid = citation_result["valid_citations"]
    invalid = citation_result["invalid_citations"]
    missing = citation_result["missing_citations"]
    answer_nonempty = bool(a_text.strip())

    support_by_citation: list[dict[str, Any]] = []
    supported_valid: list[str] = []
    unsupported_valid: list[str] = []
    for cid in valid:
        ev_text = (by_id.get(cid) or {}).get("text") or ""
        if not a_terms:
            overlap = 0
            matched: list[str] = []
            supported = bool(treat_no_meaningful_answer_terms_as_supported)
        else:
            overlap, matched = _term_overlap(a_terms, ev_text)
            supported = overlap >= min_support_n
        rec = {
            "chunk_id": cid,
            "overlap": overlap,
            "matched_terms": matched,
            "supported": supported,
        }
        support_by_citation.append(rec)
        if supported:
            supported_valid.append(cid)
        else:
            unsupported_valid.append(cid)

    issues: list[str] = []
    reason = "grounded_heuristic"
    grounded = False

    if not items:
        grounded = False
        reason = "no_evidence"
        issues.append("no_evidence")
    elif missing:
        grounded = False
        reason = "missing_citations"
        issues.append("missing_citations")
    elif invalid:
        grounded = False
        reason = "invalid_citations"
        issues.append("invalid_citations")
    elif require_citations_for_nonempty_answer and answer_nonempty and not valid:
        grounded = False
        reason = "missing_citations"
        if "missing_citations" not in issues:
            issues.append("missing_citations")
    elif not a_terms and not treat_no_meaningful_answer_terms_as_supported and answer_nonempty:
        grounded = False
        reason = "insufficient_lexical_support"
        issues.append("no_meaningful_answer_terms")
    elif valid and len(unsupported_valid) == len(valid):
        grounded = False
        reason = "insufficient_lexical_support"
        issues.append("insufficient_lexical_support")
    elif valid and len(supported_valid) > 0:
        grounded = True
        reason = "plausible_lexical_support"
        if unsupported_valid:
            issues.append("partial_lexical_support")
    elif not answer_nonempty and not require_citations_for_nonempty_answer:
        grounded = True
        reason = "no_answer_text"
    else:
        grounded = False
        reason = "insufficient_lexical_support"
        issues.append("insufficient_lexical_support")

    return {
        "grounded": grounded,
        "heuristic": True,
        "method": _GROUNDING_METHOD,
        "limitations": _GROUNDING_LIMITATIONS,
        "reason": reason,
        "issues": issues,
        "answer_nonempty": answer_nonempty,
        "answer_terms": sorted(a_terms),
        "citations": citation_result,
        "support": {
            "by_citation": support_by_citation,
            "supported_citations": supported_valid,
            "unsupported_citations": unsupported_valid,
            "min_support_overlap": min_support_n,
        },
        "malformed_input": bool(malformed_answer or malformed_evidence or citation_result.get("malformed_input")),
    }
