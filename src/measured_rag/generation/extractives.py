"""Deterministic extractive fallback generator (stdlib-only, not an LLM).

This module provides grounded, evidence-based responses by selecting relevant
sentences from retrieved chunks. It is a local fallback for CPU-only/no-service
setups and must not be described as equivalent to an LLM.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from measured_rag.domain.entities import RankedResult

from .base import GenerationResult, LLMProvider
from .validation import (
    assess_evidence_relevance as validate_evidence_relevance,
)
from .validation import (
    assess_grounding,
    validate_citations,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "with", "by", "is", "are", "was",
    "were", "be", "been", "being", "what", "how", "why", "when", "where", "which", "who", "whom",
    "do", "does", "did", "can", "could", "should", "would", "about", "into", "from", "as", "at",
    "it", "its", "this", "that", "these", "those", "i", "you", "we", "they", "me", "my", "your",
    "please", "tell", "explain", "define", "describe", "give",
}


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


def _split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    # Split on sentence-ending punctuation and on newlines (to expose headings/list items)
    chunks: list[str] = [text]
    for pattern in (_SENTENCE_SPLIT_RE, re.compile(r"\n+")):
        next_chunks: list[str] = []
        for chunk in chunks:
            parts = [p for p in pattern.split(chunk) if p and p.strip()]
            if parts:
                next_chunks.extend(parts)
            elif chunk and chunk.strip():
                next_chunks.append(chunk)
        chunks = next_chunks
    parts = [p.strip() for p in chunks if p and p.strip()]
    if parts:
        return parts
    return [text]


def _clean_candidate(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if _HEADING_RE.match(s):
        s = _HEADING_RE.sub("", s, count=1).strip()
    # Strip list markers to preserve useful sentence content in markdown lists
    if _BULLET_RE.match(s):
        s = _BULLET_RE.sub("", s, count=1).strip()
    # Remove common emphasis wrappers for evaluation/answer cleanliness
    s = s.strip().strip("*").strip("_").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _is_heading(raw: str) -> bool:
    return bool(_HEADING_RE.match((raw or "").strip()))


def _is_incomplete_fragment(raw: str, cleaned: str) -> bool:
    s = (cleaned or "").strip()
    if not s:
        return True
    # Very short/low-information fragments (common chunk-boundary artifacts)
    if len(s) < 20 or len(_tokenize(s)) < 3:
        return True
    if len(_meaningful_terms(s)) == 0:
        return True
    # Likely dangling fragment: starts lowercase and lacks sentence-ending punctuation
    if s[0].islower() and s[-1] not in ".!?":
        return True
    # Cut-off token artifacts (e.g. "Restor" from boundary split)
    words = _TOKEN_RE.findall(s)
    if words:
        last = words[-1]
        if len(last) <= 2 and s[-1] not in ".!?":
            return True
    return False


def _candidate_quality(raw: str, cleaned: str, overlap: int) -> int | None:
    """Return deterministic quality score; None means reject as answer candidate."""
    raw_s = (raw or "").strip()
    cleaned_s = (cleaned or "").strip()
    if not cleaned_s:
        return None
    if _is_heading(raw_s):
        return None
    if _is_incomplete_fragment(raw_s, cleaned_s):
        return None

    score = 0
    # Prefer complete, informative sentences
    if cleaned_s[-1] in ".!?":
        score += 3
    if len(cleaned_s) >= 40:
        score += 2
    if len(cleaned_s) >= 80:
        score += 1
    if len(_meaningful_terms(cleaned_s)) >= 4:
        score += 1
    if overlap >= 2:
        score += 1
    # Mild preference for declarative/definition-like content when relevant
    lower = cleaned_s.lower()
    if any(cue in lower for cue in (" is ", " are ", " provides ", " guidance ", " framework ", " help ", " helps ")):
        score += 1
    return score


def _sentence_term_overlap(q_terms: set[str], sentence: str) -> tuple[int, list[str]]:
    if not q_terms:
        return (1 if sentence.strip() else 0, [])
    s_terms = _meaningful_terms(sentence)
    matched = sorted(q_terms & s_terms)
    # light variation tolerance: short prefix match for longer terms
    if not matched:
        for qt in q_terms:
            for st in s_terms:
                if len(qt) >= 5 and len(st) >= 5 and (qt.startswith(st[:4]) or st.startswith(qt[:4])):
                    matched.append(qt)
                    break
    # dedupe while keeping deterministic order
    seen: set[str] = set()
    uniq: list[str] = []
    for m in matched:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return (len(uniq), uniq)


def _assess_evidence_relevance(
    question: str,
    evidence: list[dict[str, Any]],
    *,
    min_overlap: int = 1,
    min_chunks_with_overlap: int = 1,
    treat_no_meaningful_question_terms_as_relevant: bool = True,
) -> dict[str, Any]:
    """Assess evidence relevance via Stage A deterministic lexical-overlap baseline.

    Delegates to validation.assess_evidence_relevance while preserving the existing
    key semantics (relevant/reason/question_terms/max_overlap/matched_terms) and
    default behavior. Additional fields returned are additive heuristic metadata.
    """
    result = validate_evidence_relevance(
        question,
        evidence,
        min_overlap=min_overlap,
        min_chunks_with_overlap=min_chunks_with_overlap,
        treat_no_meaningful_terms_as_relevant=treat_no_meaningful_question_terms_as_relevant,
    )
    # Preserve canonical keys/values expected by existing consumers; keep extras additive.
    return result


def _normalize_evidence(
    evidence: Sequence[Mapping[str, Any]] | None,
    retrieved: Iterable[RankedResult] | None,
    chunk_texts: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if evidence:
        for ev in evidence:
            if not isinstance(ev, Mapping):
                continue
            cid = str(ev.get("chunk_id") or ev.get("id") or "")
            if not cid:
                continue
            items.append(
                {
                    "chunk_id": cid,
                    "text": str(ev.get("text") or ""),
                    "score": float(ev.get("score", 0.0) or 0.0),
                    "rank": int(ev.get("rank", len(items) + 1) or (len(items) + 1)),
                    "metadata": dict(ev.get("metadata") or {}),
                    "provenance": ev.get("provenance"),
                    "document_id": ev.get("document_id"),
                }
            )
        return items
    texts = chunk_texts or {}
    for i, r in enumerate(retrieved or [], start=1):
        cid = r.chunk_id
        if not cid:
            continue
        items.append(
            {
                "chunk_id": cid,
                "text": str(texts.get(cid, "")),
                "score": float(getattr(r, "score", 0.0) or 0.0),
                "rank": int(getattr(r, "rank", i) or i),
                "metadata": dict(getattr(r, "metadata", None) or {}),
                "provenance": None,
                "document_id": (getattr(r, "metadata", None) or {}).get("document_id"),
            }
        )
    return items


@dataclass
class ExtractiveGenerator(LLMProvider):
    """Grounded extractive answer generator (fallback, not an LLM).

    Selects relevant sentences from provided evidence and cites chunk IDs.
    Refuses explicitly when evidence is missing or insufficient.
    """

    max_sentences: int = 3
    min_overlap: int = 1
    min_score: float = float("-inf")
    model_name: str = "extractive-v1"
    provider_name: str = "extractive"
    # Backward-compatible additive thresholds (defaults preserve existing behavior).
    relevance_min_chunks_with_overlap: int = 1
    treat_no_meaningful_question_terms_as_relevant: bool = True
    grounding_min_support_overlap: int = 1

    def _select_supporting(
        self, question: str, evidence: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        q_terms = _meaningful_terms(question)
        candidates: list[dict[str, Any]] = []
        for ev in evidence:
            score = float(ev.get("score", 0.0) or 0.0)
            if score < self.min_score:
                continue
            text = str(ev.get("text") or "")
            if not text.strip():
                continue
            best_candidate: dict[str, Any] | None = None
            for idx, raw in enumerate(_split_sentences(text)):
                cleaned = _clean_candidate(raw)
                overlap, _ = _sentence_term_overlap(q_terms, cleaned or raw)
                if q_terms and overlap < self.min_overlap:
                    continue
                quality = _candidate_quality(raw, cleaned, overlap)
                if quality is None:
                    continue
                effective_overlap = overlap if q_terms else max(overlap, 1)
                cand = {
                    **ev,
                    "selected_sentence": cleaned.strip(),
                    "overlap": effective_overlap,
                    "quality": quality,
                    "_sentence_index": idx,
                }
                if best_candidate is None:
                    best_candidate = cand
                else:
                    better = (
                        cand["overlap"],
                        cand["quality"],
                        -cand["_sentence_index"],
                    ) > (
                        best_candidate["overlap"],
                        best_candidate["quality"],
                        -best_candidate["_sentence_index"],
                    )
                    if better:
                        best_candidate = cand
            if best_candidate is not None:
                candidates.append(best_candidate)
        # deterministic: higher overlap, higher quality, higher retrieval score, earlier rank, chunk_id, sentence index
        candidates.sort(
            key=lambda x: (
                -int(x.get("overlap", 0)),
                -int(x.get("quality", 0)),
                -float(x.get("score", 0.0)),
                int(x.get("rank", 10**9)),
                str(x.get("chunk_id", "")),
                int(x.get("_sentence_index", 10**9)),
            )
        )
        return candidates[: max(0, int(self.max_sentences))]

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        start = time.perf_counter()
        question = str(kwargs.get("question") or "")
        evidence = _normalize_evidence(
            kwargs.get("evidence"),
            kwargs.get("retrieved"),
            kwargs.get("chunk_texts"),
        )
        if not question:
            # best-effort extract question from prompt
            m = re.search(r"Question:\s*(.*?)\n\s*Context:", prompt or "", flags=re.S | re.I)
            question = m.group(1).strip() if m else (prompt or "").strip()

        relevance = _assess_evidence_relevance(
            question,
            evidence,
            min_overlap=1,
            min_chunks_with_overlap=self.relevance_min_chunks_with_overlap,
            treat_no_meaningful_question_terms_as_relevant=self.treat_no_meaningful_question_terms_as_relevant,
        )

        selected = self._select_supporting(question, evidence)
        citations = [str(s["chunk_id"]) for s in selected if s.get("chunk_id")]
        refused = False
        refusal_reason: str | None = None

        if not evidence:
            refused = True
            refusal_reason = "no_evidence"
            text = (
                "Answer is not supported by the provided context: no retrieved evidence was available. "
                "Citations: []"
            )
        elif not relevance.get("relevant", False):
            refused = True
            refusal_reason = "insufficient_relevant_evidence"
            available = [str(e.get("chunk_id")) for e in evidence if e.get("chunk_id")]
            text = (
                "Answer is not supported by the provided context: retrieved evidence does not appear relevant "
                "to the question. "
                f"Retrieved chunk_ids: {available}"
            )
            citations = []
            selected = []
        elif not selected:
            refused = True
            refusal_reason = "insufficient_evidence"
            available = [str(e.get("chunk_id")) for e in evidence if e.get("chunk_id")]
            text = (
                "Answer is not supported by the provided context: retrieved evidence was insufficient "
                "to answer the question. "
                f"Retrieved chunk_ids: {available}"
            )
            citations = []
        else:
            lines = []
            for s in selected:
                cid = str(s.get("chunk_id"))
                sent = str(s.get("selected_sentence") or "").strip()
                lines.append(f"- {sent} [chunk_id={cid}]")
            used = ", ".join(citations)
            text = (
                "Grounded extractive answer (selected from retrieved evidence; not an LLM-generated answer):\n"
                + "\n".join(lines)
                + f"\n\nCitations: [{used}]"
            )

        evidence_chunk_ids = [str(ev.get("chunk_id")) for ev in evidence if ev.get("chunk_id") is not None]
        citation_validation = validate_citations(citations, evidence_chunk_ids)
        grounding = assess_grounding(
            text,
            citations,
            evidence,
            require_citations_for_nonempty_answer=True,
            min_support_overlap=self.grounding_min_support_overlap,
            treat_no_meaningful_answer_terms_as_supported=False,
        )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return GenerationResult(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            usage=None,
            latency_ms=latency_ms,
            raw={
                "mode": "extractive",
                "refused": refused,
                "refusal_reason": refusal_reason,
                "citations": citations,
                "selected_chunk_ids": citations,
                "question": question,
                "relevance": relevance,
                "citation_validation": citation_validation,
                "grounding": grounding,
            },
        )

