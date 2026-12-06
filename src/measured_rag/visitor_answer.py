"""Answer refinement for the visitor AI Workspace only.

The shared extractive generator (used unchanged by the NIST pipeline and the published
evaluation) selects up to a few sentences from the retrieved passages and cites each one.
For visitor documents it can keep sentences that share only a common word with the
question, repeat a sentence that appears in two overlapping chunks, or combine unrelated
passages. This module post-processes that output for the visitor workspace:

* a sentence is kept only if its cited passage actually contains it (support check);
* near-duplicate sentences are dropped (the first, best-cited one is kept);
* sentences are weighted by the question terms they contain, where each term counts by
  how rare it is in the visitor's own searched passages (an IDF weight, so words that
  occur everywhere in these documents carry little weight), and a sentence is kept only
  if its weight is at least half of the best sentence's (relative, not a fixed overlap
  threshold);
* the coverage check used to refuse off-topic questions ignores conversational filler
  and maps a small set of common synonyms, so paraphrased questions are not refused
  merely for different wording.

Nothing here generates text: every kept sentence is copied verbatim from the generator's
answer, with its original citation. Diagnostic details are logged, not shown to visitors.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence

from measured_rag.generation.validation import _meaningful_terms

log = logging.getLogger(__name__)

ANSWER_LINE_RE = re.compile(r"^- (.+?) \[chunk_id=([^\]]+)\]$")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Conversational filler that carries no information about the documents.
FILLER = frozenset({
    "many", "much", "get", "got", "have", "has", "had", "know", "want", "like", "need", "show",
    "simple", "simply", "term", "exactly", "actually", "basically", "kind", "sort", "really",
    "just", "also", "there", "their", "them", "some", "any", "all", "more", "most", "other",
    "doe", "make", "made", "say", "said", "way", "thing", "one", "will", "shall", "may", "might",
    "must", "hey", "hello", "curious", "wondering", "wonder", "question", "quick", "anyone",
    "someone", "something", "anything", "everything", "document", "pdf", "file", "here",
    "our", "us", "let", "please", "thank", "thanks", "able", "going", "into", "per", "under",
})

# A small set of everyday synonyms, mapped to one canonical term (after plural/suffix
# normalisation). Deliberately short and general-purpose.
SYNONYMS = {
    "staff": "employee", "worker": "employee", "personnel": "employee", "employe": "employee",
    "holiday": "vacation", "pto": "vacation",
    "downtime": "outage", "down": "outage",
    "reason": "cause", "caus": "cause", "why": "cause",
    "start": "begin", "commence": "begin",
    "purchase": "buy", "bought": "buy",
    "vehicle": "car", "automobile": "car",
    "repair": "fix", "failure": "fault", "error": "fault",
    "computer": "laptop", "notebook": "laptop",
    "rule": "policy", "guideline": "policy",
    "stipend": "allowance", "budget": "allowance",
    "yearly": "year", "annual": "year", "annually": "year",
}


def _canon(term: str) -> str:
    return SYNONYMS.get(term, term)


def key_terms(question: str) -> set[str]:
    """Informative question terms: shared normalisation, minus filler, synonyms mapped."""
    return {_canon(t) for t in _meaningful_terms(question) if t not in FILLER}


def text_terms(text: str) -> set[str]:
    return {_canon(t) for t in _meaningful_terms(text)}


def _matches(term: str, terms: set[str]) -> bool:
    if term in terms:
        return True
    # Same light variation tolerance as the shared validator (5+ letters, 4-letter prefix).
    return len(term) >= 5 and any(len(t) >= 5 and (term[:4] == t[:4]) for t in terms)


def coverage(question: str, text: str) -> tuple[int, int]:
    """(key question terms found in ``text``, key question terms)."""
    q = key_terms(question)
    if not q:
        return 0, 0
    t = text_terms(text)
    return sum(1 for term in q if _matches(term, t)), len(q)


def idf_weights(terms: Iterable[str], corpus: Sequence[str]) -> dict[str, float]:
    sets = [text_terms(p) for p in corpus]
    n = len(sets)
    return {t: math.log((n + 1) / (sum(1 for s in sets if _matches(t, s)) + 0.5)) + 1e-6 for t in terms}


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def supported(sentence: str, passage: str) -> bool:
    """True if the passage contains the sentence (word for word, whitespace/case-insensitive)."""
    s, p = " ".join(_words(sentence)), " ".join(_words(passage))
    return bool(s) and s in p


def _near_duplicate(a: str, b: str) -> bool:
    wa, wb = set(_words(a)), set(_words(b))
    if not wa or not wb:
        return False
    inter = len(wa & wb)
    return inter / len(wa | wb) >= 0.8 or inter / min(len(wa), len(wb)) >= 0.9


def refine_answer(question: str, answer: str, passages: Mapping[str, str],
                  corpus: Sequence[str]) -> tuple[str, list[str] | None]:
    """Return (answer, citations) keeping only supported, relevant, non-duplicate sentences.

    Lines that are not cited answer sentences (the generator's header, its citation list)
    are rebuilt around the kept sentences. If no sentence survives, the answer is returned
    with no sentences and no citations, and the caller reports insufficient evidence.
    """
    lines = (answer or "").split("\n")
    cand = []
    for line in lines:
        m = ANSWER_LINE_RE.match(line)
        if m:
            cand.append((m.group(1), m.group(2)))
    if not cand:  # not the generator's sentence format: leave unchanged
        return answer, None
    q = key_terms(question)
    weights = idf_weights(q, corpus or list(passages.values()))
    scored = []
    for sentence, cid in cand:
        if not supported(sentence, passages.get(cid, "")):
            log.info("visitor answer: dropped unsupported sentence (citation %s)", cid)
            continue
        st = text_terms(sentence)
        scored.append((sum(w for t, w in weights.items() if _matches(t, st)), sentence, cid))
    best = max((s for s, _, _ in scored), default=0.0)
    kept: list[tuple[str, str]] = []
    for score, sentence, cid in scored:
        # With no key term in any sentence (short generic questions such as "How does it
        # work?") there is no relevance signal to compare: keep the generator's choice and
        # leave the decision to the caller's coverage check on the cited passages.
        if best > 0 and score < 0.5 * best:
            log.info("visitor answer: dropped weakly related sentence (citation %s)", cid)
            continue
        if any(_near_duplicate(sentence, k) for k, _ in kept):
            log.info("visitor answer: dropped duplicate sentence (citation %s)", cid)
            continue
        kept.append((sentence, cid))
    citations = list(dict.fromkeys(cid for _, cid in kept))
    header = [ln for ln in lines if ln and not ANSWER_LINE_RE.match(ln) and not ln.startswith("Citations:")]
    body = [f"- {s} [chunk_id={c}]" for s, c in kept]
    out = header[:1] + body + ([f"\nCitations: [{', '.join(citations)}]"] if citations else [])
    return "\n".join(out), citations
