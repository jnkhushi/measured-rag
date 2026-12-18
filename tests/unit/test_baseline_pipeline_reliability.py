"""C2: BaselineRAGPipeline reliability integration tests.

Deterministic, isolated tests using fake retriever/generator. No I/O/network,
no index rebuilds/benchmarks, no artifact writes unless explicitly via tmp_path.
"""

from __future__ import annotations

from typing import Any

from measured_rag.domain.entities import RankedResult
from measured_rag.generation.base import GenerationResult, LLMProvider
from measured_rag.pipeline import reliability
from measured_rag.pipeline.query import (
    BaselineRAGPipeline,
    RunArtifact,
    assess_question_evidence_relevance,
)


class FakeRetriever:
    def __init__(self, results: list[RankedResult]):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        self.calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        return list(self.results[:top_k])


class FakeGenerator(LLMProvider):
    def __init__(self, text: str = "answer", raw: dict[str, Any] | None = None, provider: str = "mock", model: str = "mock-model", latency_ms: float = 1.0, usage: dict[str, Any] | None = None):
        self.text = text
        self.raw = raw if raw is not None else {}
        self.provider = provider
        self.model = model
        self.latency_ms = latency_ms
        self.usage = usage
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        return GenerationResult(
            text=self.text,
            model=self.model,
            provider=self.provider,
            usage=self.usage,
            latency_ms=self.latency_ms,
            raw=dict(self.raw),
        )


def _nist_chunks():
    return {
        "nist-csf-2.0-overview::chunk-0": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
        "nist-csf-2.0-overview::chunk-1": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
    }


def _nist_retrieved():
    return [
        RankedResult(chunk_id="nist-csf-2.0-overview::chunk-0", score=0.42, rank=1, source="dense", metadata={"document_id": "nist-csf"}),
        RankedResult(chunk_id="nist-csf-2.0-overview::chunk-1", score=0.31, rank=2, source="dense", metadata={"document_id": "nist-csf"}),
    ]


def _irrelevant_retrieved():
    return [
        RankedResult(chunk_id="cisa-ir::chunk-0", score=0.9, rank=1, source="dense", metadata={"document_id": "cisa"}),
    ]


def _irrelevant_chunks():
    return {
        "cisa-ir::chunk-0": "Incident response plans help organizations prepare for, detect, and recover from cybersecurity incidents.",
    }


def test_runartifact_contract_and_measurement_preservation(tmp_path):
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(text="ok", raw={"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False}, provider="ollama", model="m1", latency_ms=7.5, usage={"total_tokens": 10})
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks(), strategy_name="dense", experiment_id="exp1", default_top_k=2)
    art = pipeline.run("What is the NIST CSF?", top_k=2, config={"k": 2})

    assert isinstance(art, RunArtifact)
    for field in ("run_id", "timestamp_utc", "experiment_id", "strategy", "question", "config", "retrieved", "prompt", "answer", "answer_metadata", "measurements"):
        assert hasattr(art, field)
    assert art.experiment_id == "exp1"
    assert art.strategy == "dense"
    assert art.question == "What is the NIST CSF?"
    assert art.config == {"k": 2}
    assert isinstance(art.run_id, str) and art.run_id
    assert isinstance(art.timestamp_utc, str) and "T" in art.timestamp_utc
    assert len(art.retrieved) == 2
    assert art.retrieved[0]["chunk_id"] == "nist-csf-2.0-overview::chunk-0"
    assert "text" in art.retrieved[0]
    assert art.measurements["top_k"] == 2
    assert art.measurements["retrieved_count"] == 2
    assert "retrieval_latency_ms" in art.measurements
    assert "end_to_end_latency_ms" in art.measurements
    assert art.measurements["model_token_usage"] == {"total_tokens": 10}
    assert art.measurements["indexing_cost"] == "N/A (separate indexing run)"
    assert art.prompt and "Question:" in art.prompt and "Context:" in art.prompt


def test_policy_called_exactly_once(monkeypatch):
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(text="ok", raw={"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False}, provider="ollama")
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks())
    calls = {"n": 0}
    real = reliability.apply_reliability_policy

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(reliability, "apply_reliability_policy", wrapped)
    import measured_rag.pipeline.query as query_mod
    monkeypatch.setattr(query_mod, "apply_reliability_policy", wrapped)

    pipeline.run("What is the NIST CSF?")
    assert calls["n"] == 1
    assert len(gen.calls) == 1


def test_no_evidence_refusal():
    retriever = FakeRetriever([])
    gen = FakeGenerator(text="llm answer", raw={"citations": ["fake"], "refused": False}, provider="ollama")
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup={})
    art = pipeline.run("What is the NIST CSF?")

    assert art.answer_metadata["refused"] is True
    assert art.answer_metadata["refusal_reason"] == "no_evidence"
    assert art.answer_metadata["citations"] == []
    assert art.answer_metadata["selected_chunk_ids"] == []
    assert "no retrieved evidence" in art.answer.lower()
    assert art.measurements["retrieved_count"] == 0
    assert "citation_validation" in art.answer_metadata
    assert art.answer_metadata["grounding"]["heuristic"] is True


def test_extractive_irrelevance_refusal():
    retriever = FakeRetriever(_irrelevant_retrieved())
    gen = FakeGenerator(
        text="candidate",
        raw={"mode": "extractive", "refused": False, "citations": []},
        provider="extractive",
        model="extractive-v1",
    )
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_irrelevant_chunks())
    art = pipeline.run("What is the recipe for chocolate cake?")

    assert art.answer_metadata["refused"] is True
    assert art.answer_metadata["refusal_reason"] == "insufficient_relevant_evidence"
    assert art.answer_metadata["citations"] == []
    assert art.answer_metadata["selected_chunk_ids"] == []
    assert art.answer_metadata["relevance"]["relevant"] is False
    assert art.answer_metadata["grounding"]["heuristic"] is True


def test_non_extractive_irrelevance_remains_non_enforcing():
    retriever = FakeRetriever(_irrelevant_retrieved())
    original_answer = "Chocolate cake uses flour and sugar."
    gen = FakeGenerator(text=original_answer, raw={"citations": ["cisa-ir::chunk-0"], "refused": False}, provider="ollama")
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_irrelevant_chunks())
    art = pipeline.run("What is the recipe for chocolate cake?")

    assert art.answer == original_answer
    assert art.answer_metadata["refused"] is False
    assert art.answer_metadata["refusal_reason"] is None
    assert art.answer_metadata["relevance"]["relevant"] is False
    assert art.answer_metadata["relevance"]["reason"] == "insufficient_relevant_evidence"
    assert art.answer_metadata["citations"] == ["cisa-ir::chunk-0"]
    assert set(art.answer_metadata["citations"]).issubset({"cisa-ir::chunk-0"})
    assert art.answer_metadata["citation_validation"]["invalid_citations"] == []


def test_valid_duplicate_and_fabricated_citation_handling_non_extractive():
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(
        text="The NIST CSF provides guidance.",
        raw={
            "citations": [
                "nist-csf-2.0-overview::chunk-0",
                "nist-csf-2.0-overview::chunk-0",
                "fabricated-id",
                "nist-csf-2.0-overview::chunk-1",
            ],
            "refused": False,
        },
        provider="ollama",
    )
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks())
    art = pipeline.run("What is the NIST CSF?")

    assert art.answer == "The NIST CSF provides guidance."
    assert art.answer_metadata["refused"] is False
    assert art.answer_metadata["refusal_reason"] is None
    assert art.answer_metadata["citations"] == [
        "nist-csf-2.0-overview::chunk-0",
        "nist-csf-2.0-overview::chunk-1",
    ]
    cv = art.answer_metadata["citation_validation"]
    assert "fabricated-id" in cv["invalid_citations"]
    assert "nist-csf-2.0-overview::chunk-0" in cv["duplicate_citations"]
    assert set(art.answer_metadata["citations"]).issubset(set(_nist_chunks().keys()))


def test_generator_owned_insufficient_evidence_preserved():
    retriever = FakeRetriever(_nist_retrieved())
    raw = {
        "mode": "extractive",
        "refused": True,
        "refusal_reason": "insufficient_evidence",
        "citations": [],
        "selected_chunk_ids": [],
        "relevance": {"relevant": True, "reason": "meaningful_term_overlap"},
    }
    ans = "Answer is not supported by the provided context: retrieved evidence was insufficient to answer the question."
    gen = FakeGenerator(text=ans, raw=raw, provider="extractive", model="extractive-v1")
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks())
    art = pipeline.run("What is the NIST CSF?")

    assert art.answer == ans
    assert art.answer_metadata["refused"] is True
    assert art.answer_metadata["refusal_reason"] == "insufficient_evidence"
    assert art.answer_metadata["citations"] == []
    assert art.answer_metadata["selected_chunk_ids"] == []


def test_original_generator_metadata_preserved_and_metadata_contract():
    retriever = FakeRetriever(_nist_retrieved())
    original_raw = {
        "citations": ["nist-csf-2.0-overview::chunk-0"],
        "refused": False,
        "custom_trace": {"step": 1},
    }
    gen = FakeGenerator(text="ok", raw=original_raw, provider="ollama", model="m1", latency_ms=3.0)
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks())
    art = pipeline.run("What is the NIST CSF?")
    md = art.answer_metadata

    for key in ("provider", "model", "generation_latency_ms", "citations", "refused", "refusal_reason", "mode", "relevance", "raw_keys"):
        assert key in md
    for key in ("citation_validation", "grounding", "selected_chunk_ids", "generator_raw", "normalized_raw"):
        assert key in md

    assert md["provider"] == "ollama"
    assert md["model"] == "m1"
    assert md["generation_latency_ms"] == 3.0
    assert md["raw_keys"] == list(original_raw.keys())
    assert md["generator_raw"] == original_raw
    assert md["generator_raw"] is not original_raw
    assert original_raw == {"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False, "custom_trace": {"step": 1}}
    assert isinstance(md["normalized_raw"], dict)
    assert md["normalized_raw"].get("custom_trace") == {"step": 1}
    assert "relevance" in md["normalized_raw"] and "citation_validation" in md["normalized_raw"]


def test_verified_citations_subset_of_retrieved_chunk_ids():
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(
        text="x",
        raw={"citations": ["nist-csf-2.0-overview::chunk-0", "evil", "nist-csf-2.0-overview::chunk-1"], "refused": False},
        provider="ollama",
    )
    pipeline = BaselineRAGPipeline(retriever=retriever, generator=gen, chunk_text_lookup=_nist_chunks())
    art = pipeline.run("What is the NIST CSF?")
    retrieved_ids = {r["chunk_id"] for r in art.retrieved}
    assert set(art.answer_metadata["citations"]).issubset(retrieved_ids)
    assert "evil" not in art.answer_metadata["citations"]
    assert "evil" in art.answer_metadata["citation_validation"]["invalid_citations"]


def test_legacy_assess_question_evidence_relevance_still_defined():
    res = assess_question_evidence_relevance("nist csf", _nist_retrieved(), _nist_chunks())
    assert "relevant" in res and "reason" in res
