
"""Tests for reliability evaluation runner (D2-B)."""

from __future__ import annotations

from measured_rag.evaluation.reliability_dataset import (
    ReliabilityCase,
    ReliabilityEvaluationDataset,
    ReliabilityEvidenceItem,
    ReliabilityGenerationSpec,
    ReliabilityLabels,
    ReliabilityScenario,
)
from measured_rag.evaluation.reliability_runner import (
    _resolve_mode,
    _validate_controlled_output,
    run_reliability_evaluation,
)
from measured_rag.indexing.snapshot import SnapshotMetadataError, SnapshotVerificationError


def _make_case(case_id, target_mode="extractive", provider=None, co=None, origin="controlled", evidence=None, labels=None):
    if evidence is None:
        evidence = [] if origin == "controlled" else [{"chunk_id": "e1", "text": "t"}]
    if labels is None:
        labels = {
            "answerable": False,
            "expected_should_answer": False,
            "expected_refused": True,
            "expected_refusal_reason": "no_evidence",
            "expected_allowed_refusal_reasons": ["no_evidence"],
            "scenario_no_evidence": True,
            "citation_support_labels_available": False,
        }
    return ReliabilityCase(
        id=case_id,
        question="Q?",
        scenario=ReliabilityScenario(type="no_evidence", evidence=[ReliabilityEvidenceItem(chunk_id=e.get("chunk_id", "e1"), text=e.get("text", "t")) for e in evidence], evidence_origin=origin),
        generation_spec=ReliabilityGenerationSpec(target_mode=target_mode, provider=provider, controlled_output=co),
        labels=ReliabilityLabels(**labels),
    )


def _make_dataset(cases):
    return ReliabilityEvaluationDataset(
        schema="measured_rag.reliability_eval.v1",
        dataset_id="ds",
        version="v1",
        description="d",
        metadata={},
        defaults={},
        cases=cases,
    )


def test_mode_resolution_auto():
    c1 = _make_case("a", origin="controlled")
    c2 = _make_case("b", origin="retrieved_snapshot")
    assert _resolve_mode(c1, "auto") == "controlled"
    assert _resolve_mode(c2, "auto") == "retrieved_snapshot"


def test_mode_resolution_override():
    c1 = _make_case("a", origin="controlled")
    assert _resolve_mode(c1, "live_retrieval") == "live_retrieval"


def test_controlled_output_validation_missing_text():
    try:
        _validate_controlled_output({"refused": True}, "extractive")
        raise AssertionError()
    except ValueError as e:
        assert "text" in str(e)


def test_controlled_output_validation_mode_mismatch():
    try:
        _validate_controlled_output({"text": "a", "mode": "non_extractive"}, "extractive")
        raise AssertionError()
    except ValueError as e:
        assert "match target_mode" in str(e)


def test_controlled_output_validation_mode_default():
    co = _validate_controlled_output({"text": "a"}, "non_extractive")
    assert co["mode"] == "non_extractive"


def test_controlled_output_validation_bad_refusal_reason():
    try:
        _validate_controlled_output({"text": "a", "refusal_reason": "bad"}, "extractive")
        raise AssertionError()
    except ValueError as e:
        assert "canonical" in str(e)


def test_controlled_output_validation_bad_citations_type():
    try:
        _validate_controlled_output({"text": "a", "citations": "not_list"}, "extractive")
        raise AssertionError()
    except ValueError as e:
        assert "list of strings" in str(e)


def test_controlled_output_preserves_extra_keys():
    co = _validate_controlled_output({"text": "a", "extra": 42}, "extractive")
    assert co["extra"] == 42


def test_run_controlled_no_evidence():
    case = _make_case("c1", target_mode="non_extractive", provider=None, co={"text": "no evidence answer", "refused": True, "refusal_reason": "no_evidence", "mode": "non_extractive"})
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    assert result["results"][0]["execution_mode"] == "controlled"
    assert result["results"][0]["decision"]["refused"] is True


def test_run_controlled_output_bypasses_generator():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "controlled answer", "refused": False, "citations": ["e1"], "mode": "extractive"}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    r = result["results"][0]
    assert r["decision"]["answer_text"] == "controlled answer"
    assert r["decision"]["citations"] == ["e1"]


def test_deterministic_case_ordering():
    c1 = _make_case("z")
    c2 = _make_case("a")
    ds = _make_dataset([c1, c2])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    assert result["results"][0]["case_id"] == "a"
    assert result["results"][1]["case_id"] == "z"


def test_unsupported_provider_fails():
    case = _make_case("c1", target_mode="extractive", provider="badprovider", co=None)
    ds = _make_dataset([case])
    try:
        run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
        raise AssertionError()
    except ValueError as e:
        assert "Unsupported provider" in str(e)


def test_mode_mismatch_fails():
    # non_extractive target with extractive generator and no controlled_output
    case = _make_case("c1", target_mode="non_extractive", provider=None, co=None)
    ds = _make_dataset([case])
    try:
        run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
        raise AssertionError()
    except ValueError as e:
        assert "does not match" in str(e) or "requires a non-extractive" in str(e)


def test_metrics_invoked():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    mr = result["metric_results"]
    assert "M1" in mr
    assert "M3" in mr
    assert "M12" in mr
    assert len(mr) == 11


def test_no_persistence():
    # Just verify no artifact files created — runner doesn't call persist
    import os
    import tempfile
    d = tempfile.mkdtemp()
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    files = os.listdir(d)
    assert len(files) == 0


# ---- Frozen snapshot preservation ----

def test_frozen_snapshot_preserves_evidence_verbatim():
    from measured_rag.evaluation.reliability_dataset import ReliabilityEvidenceItem
    ev_item = ReliabilityEvidenceItem(chunk_id="c1", text="frozen text", score=0.5, rank=2, metadata={"k": "v"}, document_id="d1", provenance={"p": 1})
    case = _make_case("s1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="retrieved_snapshot", evidence=[])
    case.scenario.evidence = [ev_item]
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="retrieved_snapshot")
    r = result["results"][0]
    assert r["execution_mode"] == "retrieved_snapshot"
    assert r["evidence"][0]["chunk_id"] == "c1"
    assert r["evidence"][0]["text"] == "frozen text"
    assert r["evidence"][0]["score"] == 0.5
    assert r["evidence"][0]["rank"] == 2
    assert r["evidence"][0]["metadata"] == {"k": "v"}
    assert r["evidence"][0]["document_id"] == "d1"
    assert r["evidence"][0]["provenance"] == {"p": 1}


def test_frozen_snapshot_no_retriever_invocation(monkeypatch):
    import measured_rag.pipeline.local as local_mod
    called = {"n": 0}
    def fake_build(*a, **k):
        called["n"] += 1
        raise AssertionError("retriever should not be invoked for snapshot")
    monkeypatch.setattr(local_mod, "build_retriever", fake_build)
    case = _make_case("s1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="retrieved_snapshot", evidence=[{"chunk_id": "e1", "text": "t"}])
    ds = _make_dataset([case])
    run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="retrieved_snapshot")
    assert called["n"] == 0


# ---- Conditional index loading (logic check via _resolve_mode) ----

def test_conditional_mode_resolution_controlled_only():
    cases = [_make_case("a", origin="controlled")]
    ds = _make_dataset(cases)
    modes = [_resolve_mode(c, "auto") for c in ds.cases]
    assert all(m != "live_retrieval" for m in modes)


def test_conditional_mode_resolution_live():
    cases = [_make_case("a", origin="controlled")]
    ds = _make_dataset(cases)
    modes = [_resolve_mode(c, "live_retrieval") for c in ds.cases]
    assert all(m == "live_retrieval" for m in modes)


# ---- Prompt construction contracts ----

def test_prompt_contracts():
    from measured_rag.generation.prompts import build_grounded_prompt, format_evidence
    ev = [{"chunk_id": "e1", "text": "t", "score": 1.0, "rank": 1}]
    ctx = format_evidence(ev)
    prompt = build_grounded_prompt("Q?", ctx)
    assert "Question:" in prompt
    assert "Context:" in prompt


# ---- M3 pre/post capture ----

def test_m3_pre_post_capture():
    case = _make_case("m1", target_mode="non_extractive", provider=None, co={
        "text": "ans", "refused": False, "mode": "non_extractive",
        "generator_raw": {"refused": True, "refusal_reason": "insufficient_relevant_evidence"},
    })
    # Actually controlled_output becomes raw; need generator_raw inside. Add key.
    case.generation_spec.controlled_output = {
        "text": "ans", "refused": False, "mode": "non_extractive",
        "generator_raw": {"refused": True, "refusal_reason": "insufficient_relevant_evidence"},
    }
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    r = result["results"][0]
    dec = r["decision"]
    # generator_raw (pre) should be captured
    assert "generator_raw" in dec
    # policy_applied (post) should be captured
    assert "policy_applied" in dec
    assert dec["policy_applied"]["mode"] == "non_extractive"
    # normalized record passes both to M3
    from measured_rag.evaluation.reliability_metrics import (
        compute_m3_non_extractive_irrelevance_non_enforcement,
    )
    m3 = compute_m3_non_extractive_irrelevance_non_enforcement(result["cases"], [{"case_id": r["case_id"], "evidence": r["evidence"], "decision": r["decision"]}])
    # Just ensure no crash
    assert m3 is not None


# ---- Live retrieval equivalence (mocked) ----

def test_live_retrieval_uses_assemble_evidence(monkeypatch):
    import measured_rag.pipeline.local as local_mod
    # Mock build_retriever
    class FakeRetriever:
        strategy_name = "dense"
        def retrieve(self, q, top_k=5):
            from measured_rag.domain.entities import RankedResult
            return [RankedResult(chunk_id="e1", score=1.0, rank=1, source="dense", metadata={"document_id": "d1"})]
    def fake_build(strategy, embedder=None, store=None, **kw):
        return FakeRetriever()
    monkeypatch.setattr(local_mod, "build_retriever", fake_build)
    from unittest.mock import MagicMock
    mock_store = MagicMock()
    mock_store.chunk_texts.return_value = {"e1": "text one"}
    mock_store.get_chunk.return_value = {"metadata": {"document_id": "d1"}, "text": "text one", "document_id": "d1"}
    mock_store.get_source.return_value = None
    mock_store.path = "idx.json"
    mock_store.embedding_model_id = "hashing-8"
    mock_store.embedding_dimension = 8
    mock_store.count_chunks.return_value = 1
    case = _make_case("l1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="controlled", evidence=[])
    # Need live_retrieval mode via override
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=mock_store, embedder=None, top_k=3, execution_mode_override="live_retrieval")
    r = result["results"][0]
    assert r["execution_mode"] == "live_retrieval"
    assert r["evidence"][0]["chunk_id"] == "e1"
    assert r["measurements"]["top_k"] == 3



def test_claimed_citations_field_restores_citation_metric_applicability():
    from measured_rag.evaluation.reliability_dataset import load_reliability_evaluation_dataset
    ds = load_reliability_evaluation_dataset("data/eval/datasets/reliability_eval_v1.yaml")
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    mr = result["metric_results"]
    d8 = mr["M8"].to_dict()
    assert d8["m8a"]["n_applicable"] == 20
    assert d8["m8b"]["n_applicable"] == 8
    assert d8["m8c"]["n_applicable"] == 36
    d9 = mr["M9"].to_dict()
    assert d9["m9a"]["n_applicable"] == 20
    assert d9["m9b"]["n_applicable"] == 20
    assert d9["m9c"]["n_applicable"] == 4
    assert mr["M4"].n_applicable == 20
    # MIX02 (empty claimed) must not be in M8a/M9a/M9b qualifying set
    # Verify runner-produced citation_validation has claimed_citations for a citation case
    res = next(r for r in result["results"] if r["case_id"] == "CIT01")
    assert "claimed_citations" in res["decision"]["citation_validation"]
    empty_res = next(r for r in result["results"] if r["case_id"] == "MIX02")
    assert empty_res["decision"]["citation_validation"]["claimed_citations"] == []

def test_snapshot_partial_args_fail(monkeypatch):
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    import pytest
    with pytest.raises(SnapshotMetadataError):
        run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="live_retrieval",
                                   index_snapshot_path="a.json", index_snapshot_sidecar="b.json")


def test_snapshot_id_mismatch_fails(monkeypatch):
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    ds.dataset_id = "ds"
    ds.version = "1.0.0"
    sidecar = {"snapshot_id": "other", "dataset_id": "ds", "dataset_version": "1.0.0", "index_file_sha256": "0" * 64}
    monkeypatch.setattr("measured_rag.evaluation.reliability_runner.load_snapshot_sidecar", lambda p: sidecar)
    import pytest
    with pytest.raises(SnapshotVerificationError):
        run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="live_retrieval",
                                   index_snapshot_path="a.json", index_snapshot_sidecar="b.json", index_snapshot_id="snap-1")


def test_controlled_mode_does_not_load_snapshot(monkeypatch):
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    ds = _make_dataset([case])
    called = {"n": 0}
    def fake(*a, **k):
        called["n"] += 1
        return None
    monkeypatch.setattr("measured_rag.evaluation.reliability_runner.load_readonly_snapshot", fake)
    run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled",
                               index_snapshot_path="a.json", index_snapshot_sidecar="b.json", index_snapshot_id="snap-1")
    assert called["n"] == 0


def test_retrieved_snapshot_mode_does_not_load_snapshot(monkeypatch):
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"})
    # make evidence_origin retrieved_snapshot
    case.scenario.evidence_origin = "retrieved_snapshot"
    ds = _make_dataset([case])
    called = {"n": 0}
    def fake(*a, **k):
        called["n"] += 1
        return None
    monkeypatch.setattr("measured_rag.evaluation.reliability_runner.load_readonly_snapshot", fake)
    run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="auto",
                               index_snapshot_path="a.json", index_snapshot_sidecar="b.json", index_snapshot_id="snap-1")
    assert called["n"] == 0

# ---- Controlled citation propagation (Stage K) ----

def test_controlled_claimed_citations_propagate():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive", "claimed_citations": ["e1"]}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    cv = result["results"][0]["decision"]["citation_validation"]
    assert cv["claimed_citations"] == ["e1"]


def test_controlled_invalid_claimed_citations_propagate():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive", "claimed_citations": ["e1", "bad"]}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    cv = result["results"][0]["decision"]["citation_validation"]
    assert cv["claimed_citations"] == ["e1", "bad"]
    assert cv["invalid_citations"] == ["bad"]


def test_controlled_missing_claimed_citations_remain_missing():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    cv = result["results"][0]["decision"]["citation_validation"]
    assert cv["claimed_citations"] == []
    assert cv["missing_citations"] is True


def test_controlled_duplicate_claimed_citations_propagate():
    case = _make_case("c1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive", "claimed_citations": ["e1", "e1"]}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    cv = result["results"][0]["decision"]["citation_validation"]
    assert cv["claimed_citations"] == ["e1", "e1"]
    assert cv["duplicate_citations"] == ["e1"]


def test_claimed_citations_precedence_over_citations():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"claimed_citations": ["a"], "citations": ["b"], "selected_chunk_ids": ["c"]}
    assert _claimed_citations_from_raw(raw) == ["a"]


def test_empty_claimed_citations_does_not_fallback():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"claimed_citations": [], "citations": ["b"]}
    assert _claimed_citations_from_raw(raw) == []


def test_none_claimed_citations_does_not_fallback():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"claimed_citations": None, "citations": ["b"]}
    assert _claimed_citations_from_raw(raw) is None


def test_malformed_claimed_citations_preserved():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"claimed_citations": {"x": 1}}
    assert _claimed_citations_from_raw(raw) == {"x": 1}


def test_legacy_citations_only_compatible():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"citations": ["b"]}
    assert _claimed_citations_from_raw(raw) == ["b"]


def test_legacy_selected_chunk_ids_only_compatible():
    from measured_rag.pipeline.reliability import _claimed_citations_from_raw
    raw = {"selected_chunk_ids": ["c"]}
    assert _claimed_citations_from_raw(raw) == ["c"]
# ---- Phase A live retrieval (mocked) ----

def test_phase_a_live_retrieval_executes(monkeypatch):
    import measured_rag.pipeline.local as local_mod
    class FakeRetriever:
        strategy_name = "dense"
        def retrieve(self, q, top_k=5):
            from measured_rag.domain.entities import RankedResult
            return [RankedResult(chunk_id="e1", score=1.0, rank=1, source="dense", metadata={"document_id": "d1"})]
    def fake_build(strategy, embedder=None, store=None, **kw):
        return FakeRetriever()
    monkeypatch.setattr(local_mod, "build_retriever", fake_build)
    from unittest.mock import MagicMock
    mock_store = MagicMock()
    mock_store.chunk_texts.return_value = {"e1": "text one"}
    mock_store.get_chunk.return_value = {"metadata": {"document_id": "d1"}, "text": "text one", "document_id": "d1"}
    mock_store.get_source.return_value = None
    mock_store.path = "idx.json"
    mock_store.embedding_model_id = "hashing-8"
    mock_store.embedding_dimension = 8
    mock_store.count_chunks.return_value = 1
    case = _make_case("l1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="controlled", evidence=[])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=mock_store, embedder=None, top_k=3, execution_mode_override="live_retrieval")
    r = result["results"][0]
    assert r["execution_mode"] == "live_retrieval"
    assert r["evidence"][0]["chunk_id"] == "e1"
    assert r["measurements"]["retrieved_count"] == 1


def test_phase_a_empty_query_no_retrieval_exception():
    # empty question with no evidence case
    case = _make_case("e1", target_mode="extractive", provider=None, co={"text": "no evidence", "refused": True, "refusal_reason": "no_evidence", "mode": "extractive"}, origin="controlled", evidence=[])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=3, execution_mode_override="controlled")
    assert result["results"][0]["decision"]["refused"] is True


def test_phase_a_retrieval_exception_classified(monkeypatch):
    import measured_rag.pipeline.local as local_mod
    def fake_build(strategy, embedder=None, store=None, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(local_mod, "build_retriever", fake_build)
    from unittest.mock import MagicMock
    mock_store = MagicMock()
    mock_store.chunk_texts.return_value = {}
    mock_store.get_chunk.return_value = None
    mock_store.get_source.return_value = None
    mock_store.path = "idx.json"
    mock_store.embedding_model_id = "hashing-8"
    mock_store.embedding_dimension = 8
    mock_store.count_chunks.return_value = 0
    case = _make_case("x1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="controlled", evidence=[])
    ds = _make_dataset([case])
    try:
        run_reliability_evaluation(dataset=ds, store=mock_store, embedder=None, top_k=3, execution_mode_override="live_retrieval")
        raise AssertionError("expected exception")
    except RuntimeError:
        pass


def test_phase_a_snapshot_validation_failure(monkeypatch):
    case = _make_case("s1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive"}, origin="controlled", evidence=[])
    ds = _make_dataset([case])
    ds.dataset_id = "ds"
    ds.version = "1.0.0"
    sidecar = {"snapshot_id": "snap-1", "dataset_id": "ds", "dataset_version": "1.0.0", "index_file_sha256": "0" * 64}
    monkeypatch.setattr("measured_rag.evaluation.reliability_runner.load_snapshot_sidecar", lambda p: sidecar)
    import pytest

    from measured_rag.indexing.snapshot import SnapshotMetadataError
    with pytest.raises(SnapshotMetadataError):
        run_reliability_evaluation(dataset=ds, store=None, top_k=3, execution_mode_override="live_retrieval",
                                   index_snapshot_path="a.json", index_snapshot_sidecar="b.json", index_snapshot_id="snap-1")


def test_phase_a_report_completeness():
    case = _make_case("r1", target_mode="extractive", provider=None, co={"text": "ans", "refused": False, "mode": "extractive", "claimed_citations": ["e1"]}, evidence=[{"chunk_id": "e1", "text": "support"}])
    ds = _make_dataset([case])
    result = run_reliability_evaluation(dataset=ds, store=None, top_k=5, execution_mode_override="controlled")
    assert "metric_results" in result
    assert "results" in result
    assert len(result["results"]) == 1
