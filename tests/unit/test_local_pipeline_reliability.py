"""C3: run_local_query reliability integration tests.

Deterministic, isolated tests using fake store/retriever/generator. No I/O/network
beyond tmp_path persistence, no canonical index rebuilds/benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from measured_rag.domain.entities import RankedResult
from measured_rag.generation.base import GenerationResult, LLMProvider
from measured_rag.pipeline import reliability
from measured_rag.pipeline.local import run_local_query
from measured_rag.pipeline.query import RunArtifact


class FakeStore:
    def __init__(self, chunks: dict[str, dict[str, Any]], sources: dict[str, dict[str, Any]] | None = None):
        self._chunks = chunks
        self._sources = sources or {}

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        c = self._chunks.get(chunk_id)
        if c is None:
            return None
        return dict(c)

    def get_source(self, document_id: str) -> dict[str, Any] | None:
        s = self._sources.get(document_id)
        return dict(s) if isinstance(s, dict) else None

    def chunk_texts(self) -> dict[str, str]:
        return {cid: str(c.get("text") or "") for cid, c in self._chunks.items()}


class FakeRetriever:
    strategy_name = "fake_strategy"

    def __init__(self, results: list[RankedResult]):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RankedResult]:
        self.calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        return list(self.results[:top_k])


class FakeGenerator(LLMProvider):
    def __init__(
        self,
        text: str = "answer",
        raw: dict[str, Any] | None = None,
        provider: str = "mock",
        model: str = "mock-model",
        latency_ms: float = 1.0,
        usage: dict[str, Any] | None = None,
    ):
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


def _nist_store() -> FakeStore:
    chunks = {
        "nist-csf-2.0-overview::chunk-0": {
            "chunk_id": "nist-csf-2.0-overview::chunk-0",
            "document_id": "nist-csf",
            "text": "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance to help organizations manage cybersecurity risks.",
            "metadata": {"source_title": "NIST CSF 2.0", "chunk_index": 0},
        },
        "nist-csf-2.0-overview::chunk-1": {
            "chunk_id": "nist-csf-2.0-overview::chunk-1",
            "document_id": "nist-csf",
            "text": "The CSF Core includes Govern, Identify, Protect, Detect, Respond, and Recover functions.",
            "metadata": {"source_title": "NIST CSF 2.0", "chunk_index": 1},
        },
    }
    sources = {"nist-csf": {"document_id": "nist-csf", "provenance": {"title": "NIST CSF 2.0", "source_url": "https://example/nist"}}}
    return FakeStore(chunks, sources)


def _nist_retrieved() -> list[RankedResult]:
    return [
        RankedResult(chunk_id="nist-csf-2.0-overview::chunk-0", score=0.42, rank=1, source="dense", metadata={"document_id": "nist-csf", "retrieval_tag": "r0"}),
        RankedResult(chunk_id="nist-csf-2.0-overview::chunk-1", score=0.31, rank=2, source="dense", metadata={"document_id": "nist-csf", "retrieval_tag": "r1"}),
    ]


def _irrelevant_store() -> FakeStore:
    chunks = {
        "cisa-ir::chunk-0": {
            "chunk_id": "cisa-ir::chunk-0",
            "document_id": "cisa",
            "text": "Incident response plans help organizations prepare for, detect, and recover from cybersecurity incidents.",
            "metadata": {"source_title": "CISA IR"},
        }
    }
    sources = {"cisa": {"document_id": "cisa", "provenance": {"title": "CISA IR"}}}
    return FakeStore(chunks, sources)


def _irrelevant_retrieved() -> list[RankedResult]:
    return [RankedResult(chunk_id="cisa-ir::chunk-0", score=0.9, rank=1, source="dense", metadata={"document_id": "cisa"})]


def _run(question: str, store: FakeStore, retriever: FakeRetriever, gen: FakeGenerator, **kwargs: Any) -> dict[str, Any]:
    # strategy "bm25" avoids embedder resolution; inject fake retriever via monkeypatch at call site in tests that need it.
    # For convenience this helper expects monkeypatching to be done by caller when injecting retriever.
    raise AssertionError("use explicit run_local_query calls in tests")


def test_existing_return_keys_types_and_preservation(monkeypatch, tmp_path: Path):
    store = _nist_store()
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(
        text="ok",
        raw={"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False, "custom": 1},
        provider="ollama",
        model="m1",
        latency_ms=7.5,
        usage={"total_tokens": 10},
    )
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    question = "What is the NIST CSF?"
    result = run_local_query(
        question,
        strategy="bm25",
        store=store,
        generator=gen,
        top_k=2,
        config={"k": 2},
        persist_dir=tmp_path,
        experiment_id="exp1",
    )

    expected_top_keys = {"artifact", "artifact_path", "question", "strategy", "answer", "citations", "refused", "evidence", "retrieved", "measurements"}
    assert set(result.keys()) == expected_top_keys
    assert isinstance(result["artifact"], RunArtifact)
    assert isinstance(result["artifact_path"], str) and result["artifact_path"].endswith(".json")
    assert Path(result["artifact_path"]).exists()
    assert result["question"] == question
    assert result["strategy"] == "fake_strategy"
    assert isinstance(result["answer"], str)
    assert isinstance(result["citations"], list)
    assert isinstance(result["refused"], bool)
    assert isinstance(result["evidence"], list)
    assert isinstance(result["retrieved"], list)
    assert isinstance(result["measurements"], dict)

    art = result["artifact"]
    assert art.experiment_id == "exp1"
    assert art.strategy == "fake_strategy"
    assert art.config["k"] == 2
    assert art.config["strategy"] == "bm25"
    assert art.config["top_k"] == 2
    assert art.prompt and "Question:" in art.prompt and "Context:" in art.prompt
    assert art.measurements["top_k"] == 2
    assert art.measurements["retrieved_count"] == 2
    assert art.measurements["model_token_usage"] == {"total_tokens": 10}
    assert art.measurements["indexing_cost"] == "N/A (separate indexing run)"
    assert "retrieval_latency_ms" in art.measurements and "end_to_end_latency_ms" in art.measurements

    # artifact.retrieved compact, no text
    assert len(art.retrieved) == 2
    assert set(art.retrieved[0].keys()) == {"chunk_id", "score", "rank", "source", "metadata", "document_id"}
    assert "text" not in art.retrieved[0]
    assert art.retrieved[0]["source"] == "dense"

    # retrieved remains RankedResult objects
    assert all(isinstance(r, RankedResult) for r in result["retrieved"])
    assert [r.chunk_id for r in result["retrieved"]] == [r["chunk_id"] for r in art.retrieved]

    # evidence/provenance preserved
    assert result["evidence"][0]["chunk_id"] == "nist-csf-2.0-overview::chunk-0"
    assert result["evidence"][0]["document_id"] == "nist-csf"
    assert result["evidence"][0]["source_strategy"] == "dense"
    assert result["evidence"][0]["provenance"] == {"document_id": "nist-csf", "provenance": {"title": "NIST CSF 2.0", "source_url": "https://example/nist"}}
    assert result["evidence"][0]["metadata"]["source_title"] == "NIST CSF 2.0"
    assert result["evidence"][0]["metadata"]["retrieval_tag"] == "r0"  # merged retriever metadata


def test_policy_called_exactly_once(monkeypatch):
    store = _nist_store()
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(text="ok", raw={"citations": ["nist-csf-2.0-overview::chunk-0"], "refused": False}, provider="ollama")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    calls = {"n": 0}
    real = reliability.apply_reliability_policy

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(reliability, "apply_reliability_policy", wrapped)
    import measured_rag.pipeline.local as local_mod

    monkeypatch.setattr(local_mod, "apply_reliability_policy", wrapped)
    run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen, top_k=2)
    assert calls["n"] == 1
    assert len(gen.calls) == 1
    assert len(retriever.calls) == 1


def test_no_evidence_refusal(monkeypatch):
    store = FakeStore({})
    retriever = FakeRetriever([])
    gen = FakeGenerator(text="llm answer", raw={"citations": ["fake"], "refused": False}, provider="ollama")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen)

    assert result["refused"] is True
    assert result["citations"] == []
    assert "no retrieved evidence" in result["answer"].lower()
    md = result["artifact"].answer_metadata
    assert md["refused"] is True
    assert md["refusal_reason"] == "no_evidence"
    assert md["citations"] == []
    assert md["selected_chunk_ids"] == []
    assert result["measurements"]["retrieved_count"] == 0
    assert result["evidence"] == []


def test_extractive_irrelevance_refusal(monkeypatch):
    store = _irrelevant_store()
    retriever = FakeRetriever(_irrelevant_retrieved())
    gen = FakeGenerator(text="candidate", raw={"mode": "extractive", "refused": False, "citations": []}, provider="extractive", model="extractive-v1")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the recipe for chocolate cake?", strategy="bm25", store=store, generator=gen)

    md = result["artifact"].answer_metadata
    assert result["refused"] is True
    assert md["refused"] is True
    assert md["refusal_reason"] == "insufficient_relevant_evidence"
    assert result["citations"] == []
    assert md["citations"] == []
    assert md["selected_chunk_ids"] == []
    assert md["relevance"]["relevant"] is False


def test_non_extractive_irrelevance_remains_non_enforcing(monkeypatch):
    store = _irrelevant_store()
    retriever = FakeRetriever(_irrelevant_retrieved())
    original_answer = "Chocolate cake uses flour and sugar."
    gen = FakeGenerator(text=original_answer, raw={"citations": ["cisa-ir::chunk-0"], "refused": False}, provider="ollama")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the recipe for chocolate cake?", strategy="bm25", store=store, generator=gen)

    md = result["artifact"].answer_metadata
    assert result["answer"] == original_answer
    assert result["refused"] is False
    assert md["refused"] is False
    assert md["refusal_reason"] is None
    assert md["relevance"]["relevant"] is False
    assert md["relevance"]["reason"] == "insufficient_relevant_evidence"
    assert result["citations"] == ["cisa-ir::chunk-0"]
    assert set(result["citations"]).issubset({"cisa-ir::chunk-0"})
    assert md["citation_validation"]["invalid_citations"] == []


def test_verified_only_deduped_citations_fabricated_excluded(monkeypatch):
    store = _nist_store()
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
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen)
    md = result["artifact"].answer_metadata

    assert result["answer"] == "The NIST CSF provides guidance."
    assert result["refused"] is False
    assert result["citations"] == ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-1"]
    assert md["citations"] == result["citations"]
    cv = md["citation_validation"]
    assert "fabricated-id" in cv["invalid_citations"]
    assert "nist-csf-2.0-overview::chunk-0" in cv["duplicate_citations"]
    retrieved_ids = {"nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-1"}
    assert set(result["citations"]).issubset(retrieved_ids)
    assert "fabricated-id" not in result["citations"]


def test_generator_owned_insufficient_evidence_preserved(monkeypatch):
    store = _nist_store()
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
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen)
    md = result["artifact"].answer_metadata

    assert result["answer"] == ans
    assert result["refused"] is True
    assert md["refused"] is True
    assert md["refusal_reason"] == "insufficient_evidence"
    assert result["citations"] == []
    assert md["selected_chunk_ids"] == []


def test_metadata_contract_original_raw_and_normalized(monkeypatch):
    store = _nist_store()
    retriever = FakeRetriever(_nist_retrieved())
    original_raw = {
        "citations": ["nist-csf-2.0-overview::chunk-0"],
        "refused": False,
        "custom_trace": {"step": 1},
    }
    gen = FakeGenerator(text="ok", raw=original_raw, provider="ollama", model="m1", latency_ms=3.0)
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen)
    md = result["artifact"].answer_metadata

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
    assert "relevance" in md["normalized_raw"] and "citation_validation" in md["normalized_raw"] and "grounding" in md["normalized_raw"]


def test_evidence_provenance_and_prompt_preserved(monkeypatch):
    store = _nist_store()
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(text="ok", raw={"citations": [], "refused": False}, provider="ollama")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    question = "What is the NIST CSF?"
    result = run_local_query(question, strategy="bm25", store=store, generator=gen, top_k=2)

    ev = result["evidence"]
    assert len(ev) == 2
    assert ev[0]["provenance"]["provenance"]["title"] == "NIST CSF 2.0"
    assert ev[1]["provenance"]["provenance"]["title"] == "NIST CSF 2.0"
    assert ev[0]["text"].startswith("The NIST Cybersecurity Framework")
    assert "nist-csf-2.0-overview::chunk-0" in result["artifact"].prompt
    assert question in result["artifact"].prompt
    assert "Answer using ONLY the provided context" in result["artifact"].prompt
    assert gen.calls[0]["kwargs"]["question"] == question
    assert gen.calls[0]["kwargs"]["evidence"] is ev


def test_optional_persistence_tmp_path_only(monkeypatch, tmp_path: Path):
    store = _nist_store()
    retriever = FakeRetriever(_nist_retrieved())
    gen = FakeGenerator(text="ok", raw={"citations": [], "refused": False}, provider="ollama")
    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: retriever)
    result = run_local_query("What is the NIST CSF?", strategy="bm25", store=store, generator=gen, persist_dir=tmp_path)

    assert result["artifact_path"] is not None
    p = Path(result["artifact_path"])
    assert p.parent == tmp_path
    assert p.exists()
    assert p.read_text(encoding="utf-8").strip().startswith("{")
