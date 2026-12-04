"""C4: Ask Documents UI plumbing tests.

Covers refusal derivation helpers and diagnostic formatting without Streamlit runtime.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.ui.pages.ask_documents import (
    _answer_metadata,
    derive_refusal_state,
    format_reliability_diagnostics,
)


def test_normalized_refusal_true_respected():
    result = {"refused": True, "answer": "unsupported"}
    meta = {"refused": True, "refusal_reason": "no_evidence"}
    refused, reason = derive_refusal_state(result, meta, result["answer"])
    assert refused is True
    assert reason == "no_evidence"


def test_explicit_normalized_refusal_false_not_overridden_by_lexical_irrelevance():
    result = {"refused": False, "answer": "Chocolate cake uses flour."}
    meta = {
        "refused": False,
        "refusal_reason": None,
        "relevance": {"relevant": False, "reason": "insufficient_relevant_evidence", "heuristic": True},
    }
    refused, reason = derive_refusal_state(result, meta, result["answer"])
    assert refused is False
    assert reason is None

    diagnostics = format_reliability_diagnostics(meta)
    joined = "\n".join(f"{k}: {v}" for k, v in diagnostics)
    assert "Relevance" in joined
    assert "Lexical heuristic diagnostic" in joined
    assert "relevant=false" in joined


def test_canonical_refusal_reason_handled_consistently():
    result = {"refused": False, "answer": "ok"}
    meta = {"refused": True, "refusal_reason": "insufficient_evidence"}
    refused, reason = derive_refusal_state(result, meta, result["answer"])
    assert refused is True
    assert reason == "insufficient_evidence"


def test_legacy_results_missing_refusal_metadata_degrade_gracefully():
    # No explicit normalized refusal fields -> remain non-refused by default for legacy-safe behavior.
    refused, reason = derive_refusal_state({"answer": "legacy answer"}, {}, "legacy answer")
    assert refused is False
    assert reason is None

    # Canonical reason without explicit refused field is treated as legacy refusal signal.
    refused2, reason2 = derive_refusal_state({"answer": "x", "refusal_reason": "no_evidence"}, {}, "x")
    assert refused2 is True
    assert reason2 == "no_evidence"

    # Optional diagnostics absent -> no crash/lines.
    assert format_reliability_diagnostics(None) == []
    assert format_reliability_diagnostics({}) == []


def test_legacy_unsupported_text_fallback_only_when_no_explicit_normalized_refusal():
    text = "Answer is not supported by the provided context."
    refused, reason = derive_refusal_state({}, {}, text)
    assert refused is True
    assert reason == "insufficient_relevant_evidence"

    # Explicit normalized non-refusal must not be overridden by legacy text fallback.
    refused2, reason2 = derive_refusal_state({"refused": False, "answer": text}, {"refused": False}, text)
    assert refused2 is False
    assert reason2 is None


def test_optional_diagnostic_metadata_absent_or_malformed_does_not_crash():
    assert format_reliability_diagnostics({"relevance": "bad"}) == []
    assert format_reliability_diagnostics({"citation_validation": 123}) == []
    assert format_reliability_diagnostics({"grounding": [1, 2]}) == []
    assert format_reliability_diagnostics({"selected_chunk_ids": "c1"}) == []
    assert format_reliability_diagnostics({"selected_chunk_ids": [None, "c1", "c2"]}) == [
        ("Selected chunk IDs", "Verified/selected citation IDs: c1, c2")
    ]


def test_invalid_duplicate_diagnostics_never_become_effective_citations():
    meta = {
        "refused": False,
        "citation_validation": {
            "claimed_citations": ["c1", "c1", "bad-id"],
            "valid_citations": ["c1"],
            "invalid_citations": ["bad-id"],
            "duplicate_citations": ["c1"],
            "missing_citations": False,
        },
    }
    diagnostics = format_reliability_diagnostics(meta)
    joined = "\n".join(v for _, v in diagnostics)
    assert "verified/effective=1" in joined
    assert "invalid=1" in joined
    assert "duplicates=1" in joined
    assert "not effective citations" in joined
    assert "claimed=3" in joined


def test_valid_citation_ids_not_described_as_proof_of_support():
    meta = {
        "citation_validation": {"valid_citations": ["c1"], "invalid_citations": [], "duplicate_citations": []},
        "grounding": {"grounded": True, "heuristic": True, "reason": "answer_term_support"},
        "relevance": {"relevant": True, "reason": "meaningful_term_overlap"},
    }
    diagnostics = format_reliability_diagnostics(meta)
    joined = "\n".join(v for _, v in diagnostics)
    assert "proof" not in joined.lower()
    assert "confidence score" not in joined.lower()
    assert "Lexical heuristic diagnostic" in joined
    assert "reporting-only" in joined


def test_answer_metadata_prefers_artifact_and_falls_back_to_result():
    artifact = SimpleNamespace(answer_metadata={"refused": False, "refusal_reason": None})
    assert _answer_metadata({"answer_metadata": {"refused": True}}, artifact) == {
        "refused": False,
        "refusal_reason": None,
    }
    assert _answer_metadata({"answer_metadata": {"refused": True, "refusal_reason": "no_evidence"}}, None) == {
        "refused": True,
        "refusal_reason": "no_evidence",
    }
    assert _answer_metadata(None, SimpleNamespace(answer_metadata="bad")) == {}
