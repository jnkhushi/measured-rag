from measured_rag.generation.extractives import ExtractiveGenerator


def _nist_evidence():
    return [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
            "score": 0.42,
            "rank": 1,
            "metadata": {"source": "nist"},
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "text": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
            "score": 0.31,
            "rank": 2,
            "metadata": {"source": "nist"},
        },
    ]


def _unrelated_cyber_evidence():
    return [
        {
            "chunk_id": "cisa-ir::chunk-0",
            "text": "Incident response plans help organizations prepare for, detect, and recover from cybersecurity incidents.",
            "score": 999.0,
            "rank": 1,
            "metadata": {"source": "cisa"},
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-2",
            "text": "The Protect function supports safeguards to manage cybersecurity risks.",
            "score": 500.0,
            "rank": 2,
            "metadata": {"source": "nist"},
        },
    ]


def test_supported_question_returns_extractive_answer_with_valid_citations():
    gen = ExtractiveGenerator()
    evidence = _nist_evidence()
    valid_ids = {ev["chunk_id"] for ev in evidence}

    result = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert result.raw["refusal_reason"] is None
    assert result.raw["citations"]
    assert all(cid in valid_ids for cid in result.raw["citations"])
    assert result.raw["selected_chunk_ids"] == result.raw["citations"]
    assert "Citations:" in result.text
    assert "nist-csf-2.0-overview::chunk-0" in result.text


def test_unrelated_question_is_refused_with_insufficient_relevant_evidence():
    gen = ExtractiveGenerator()

    result = gen.generate(
        "prompt",
        question="What is the recipe for chocolate cake?",
        evidence=_unrelated_cyber_evidence(),
    )

    assert result.raw["refused"] is True
    assert result.raw["refusal_reason"] == "insufficient_relevant_evidence"
    assert result.raw["citations"] == []
    assert result.raw["selected_chunk_ids"] == []


def test_empty_evidence_is_refused_with_no_evidence():
    gen = ExtractiveGenerator()

    result = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=[],
    )

    assert result.raw["refused"] is True
    assert result.raw["refusal_reason"] == "no_evidence"
    assert result.raw["citations"] == []
    assert result.raw["selected_chunk_ids"] == []


def test_relevant_evidence_with_no_selectable_supporting_sentence_handled_safely():
    # Chunk-level relevance finds a meaningful overlap ("nist"), but sentence selection
    # requires at least two overlapping meaningful terms, so no sentence is selectable.
    gen = ExtractiveGenerator(min_overlap=2)
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": "The NIST publication provides cybersecurity guidance for organizations.",
            "score": 0.9,
            "rank": 1,
        }
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=evidence,
    )

    assert result.raw["relevance"]["relevant"] is True
    assert result.raw["relevance"]["max_overlap"] >= 1
    assert result.raw["refused"] is True
    assert result.raw["refusal_reason"] == "insufficient_evidence"
    assert result.raw["citations"] == []
    assert result.raw["selected_chunk_ids"] == []


def test_refusal_responses_contain_no_citations():
    gen = ExtractiveGenerator()
    cases = [
        ("What is the recipe for chocolate cake?", _unrelated_cyber_evidence()),
        ("What is the NIST CSF?", []),
    ]

    for question, evidence in cases:
        result = gen.generate("prompt", question=question, evidence=evidence)
        assert result.raw["refused"] is True
        assert result.raw["citations"] == []
        assert result.raw["selected_chunk_ids"] == []


def test_generation_metadata_records_mode_refusal_state_and_reason():
    gen = ExtractiveGenerator()

    refused = gen.generate(
        "prompt",
        question="What is the recipe for chocolate cake?",
        evidence=_unrelated_cyber_evidence(),
    )
    assert refused.raw["mode"] == "extractive"
    assert refused.raw["refused"] is True
    assert refused.raw["refusal_reason"] == "insufficient_relevant_evidence"
    assert refused.raw["question"] == "What is the recipe for chocolate cake?"
    relevance = refused.raw["relevance"]
    assert relevance["relevant"] is False
    assert relevance["reason"] == "insufficient_relevant_evidence"
    assert set(relevance.keys()) >= {"relevant", "reason", "question_terms", "max_overlap", "matched_terms"}
    assert refused.raw["citation_validation"]["valid_subset_of_evidence"] is True
    assert refused.raw["grounding"]["heuristic"] is True

    answered = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=_nist_evidence(),
    )
    assert answered.raw["mode"] == "extractive"
    assert answered.raw["refused"] is False
    assert answered.raw["refusal_reason"] is None
    answered_relevance = answered.raw["relevance"]
    assert answered_relevance["relevant"] is True
    assert set(answered_relevance.keys()) >= {"relevant", "reason", "question_terms", "max_overlap", "matched_terms"}
    assert answered.raw["citation_validation"]["all_valid"] is True
    assert answered.raw["citation_validation"]["valid_subset_of_evidence"] is True
    assert answered.raw["grounding"]["heuristic"] is True


def test_retrieval_score_and_rank_alone_cannot_make_unrelated_evidence_relevant():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "cisa-ir::chunk-9",
            "text": "Containment, eradication, and recovery are phases of incident response handling.",
            "score": 99999.0,
            "rank": 1,
        }
    ]

    result = gen.generate(
        "prompt",
        question="What is the recipe for chocolate cake?",
        evidence=evidence,
    )

    assert result.raw["refused"] is True
    assert result.raw["refusal_reason"] == "insufficient_relevant_evidence"
    assert result.raw["citations"] == []
    assert result.raw["relevance"]["relevant"] is False


def test_nist_definition_question_selects_complete_sentence_with_provides_guidance():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": (
                "# NIST Cybersecurity Framework (CSF) 2.0 — Starter Overview (M1)\n"
                "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance for organizations to "
                "understand, assess, prioritize, and communicate cybersecurity risk."
            ),
            "score": 0.5,
            "rank": 1,
        }
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST Cybersecurity Framework?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert result.raw["refusal_reason"] is None
    assert "provides guidance" in result.text
    assert "# NIST Cybersecurity Framework" not in result.text


def test_heading_not_selected_when_complete_relevant_sentence_available():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": (
                "## NIST Cybersecurity Framework Overview\n"
                "- **Respond (RS):** Take action regarding a detected cybersecurity incident.\n"
                "The NIST Cybersecurity Framework helps organizations manage and reduce cybersecurity risk."
            ),
            "score": 0.8,
            "rank": 1,
        }
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST Cybersecurity Framework?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert "helps organizations manage and reduce cybersecurity risk" in result.text
    assert "## NIST Cybersecurity Framework Overview" not in result.text


def test_incomplete_boundary_fragment_not_preferred_over_complete_sentence():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-2",
            "text": "cybersecurity incident.",
            "score": 10.0,
            "rank": 1,
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": (
                "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance for organizations to "
                "understand, assess, prioritize, and communicate cybersecurity risk."
            ),
            "score": 0.1,
            "rank": 2,
        },
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST Cybersecurity Framework?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert "nist-csf-2.0-overview::chunk-0" in result.raw["citations"]
    assert "provides guidance for organizations" in result.text
    assert "nist-csf-2.0-overview::chunk-2" not in result.raw["citations"]


def test_citations_trace_to_chunks_of_selected_sentences():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "text": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
            "score": 0.9,
            "rank": 1,
        },
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "text": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
            "score": 0.8,
            "rank": 2,
        },
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST CSF?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert result.raw["citations"] == result.raw["selected_chunk_ids"]
    assert result.raw["citations"]
    for cid in result.raw["citations"]:
        assert f"[chunk_id={cid}]" in result.text
    # every cited sentence line in the answer carries a cited chunk id
    answer_lines = [ln for ln in result.text.splitlines() if ln.startswith("- ")]
    assert answer_lines
    assert all(any(f"[chunk_id={cid}]" in ln for cid in result.raw["citations"]) for ln in answer_lines)


def test_markdown_list_evidence_with_relevant_sentence_is_not_discarded():
    gen = ExtractiveGenerator()
    evidence = [
        {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "text": "- The NIST Cybersecurity Framework provides guidance to help organizations manage cybersecurity risk.",
            "score": 0.7,
            "rank": 1,
        }
    ]

    result = gen.generate(
        "prompt",
        question="What is the NIST Cybersecurity Framework?",
        evidence=evidence,
    )

    assert result.raw["refused"] is False
    assert "provides guidance to help organizations manage cybersecurity risk" in result.text
    assert result.raw["citations"] == ["nist-csf-2.0-overview::chunk-1"]

