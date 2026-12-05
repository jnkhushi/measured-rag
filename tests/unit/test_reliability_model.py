"""Explore Reliability view models: sample sizes, value states and comparisons on published data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ui import reliability_model as rm
from measured_rag.published_reports import load_published_reports


@pytest.fixture(scope="module")
def pub():
    return load_published_reports()


@pytest.fixture(scope="module")
def ev(pub):
    return rm.load_retrieval_eval(pub.reports["retrieval_eval"].data)


# --- value states -----------------------------------------------------------------


@pytest.mark.parametrize("value,applicable,state", [
    (0.75, True, rm.VALUE), (1, True, rm.VALUE), (0.0, True, rm.ZERO), (0, True, rm.ZERO),
    (None, True, rm.MISSING), ("0.5", True, rm.MISSING), (True, True, rm.MISSING),
    (0.0, False, rm.NOT_APPLICABLE), (None, False, rm.NOT_APPLICABLE),
])
def test_value_state(value, applicable, state):
    assert rm.value_state(value, applicable=applicable) == state


def test_zero_and_not_applicable_are_displayed_differently():
    assert rm.fmt_value(0.0, rm.ZERO) == "0.000"
    assert rm.fmt_value(None, rm.NOT_APPLICABLE) == "n/a"
    assert rm.fmt_value(None, rm.MISSING) == "—"
    assert len(set(rm.STATE_LABELS.values())) == len(rm.STATE_LABELS)


# --- retrieval evaluation ------------------------------------------------------------


def test_retrieval_eval_sample_sizes(ev):
    assert ev.snapshot_id == "nist-only-snapshot-v1" and ev.top_k == 5
    assert len(ev.queries) == 6 and len(ev.answerable_queries) == 5
    assert ev.strategies == ("dense", "bm25", "hybrid")
    assert len(ev.rows) == 18


def test_summary_excludes_no_answer_query_and_reports_n(ev):
    for s in rm.strategy_summary(ev, "mrr"):
        assert s.n == s.answerable == 5
        assert s.latency_n == 6
        assert s.missing == 0
        rows = [r for r in ev.rows if r.strategy == s.strategy and r.answerable]
        assert s.mean == pytest.approx(sum(r.metrics["mrr"] for r in rows) / 5)


def test_summary_mean_uses_recorded_values_only(ev):
    for metric in rm.RETRIEVAL_METRICS:
        for s in rm.strategy_summary(ev, metric):
            recorded = [r.metrics[metric] for r in ev.rows if r.strategy == s.strategy and r.answerable]
            assert s.mean == pytest.approx(sum(recorded) / len(recorded))


def test_relevant_rank_agrees_with_recorded_mrr(ev):
    for r in ev.rows:
        if r.answerable:
            expected = 0.0 if r.relevant_rank is None else 1.0 / r.relevant_rank
            assert r.metrics["mrr"] == pytest.approx(expected)


def test_rank_matrix_marks_no_answer_query(ev):
    rows = {r["query_id"]: r for r in rm.rank_matrix(ev)}
    assert rows["q-noanswer-001"]["answerable"] is False
    assert all(rows["q-noanswer-001"][s] is None for s in ev.strategies)
    assert len(rows) == 6


def test_pair_comparison_counts_cover_every_answerable_query(ev):
    for a in ev.strategies:
        for b in ev.strategies:
            if a == b:
                continue
            cmp = rm.compare_pair(ev, a, b, "mrr")
            assert cmp.a_better + cmp.b_better + cmp.tied + cmp.not_comparable == 5
            for q in cmp.per_query:
                assert q["diff"] == pytest.approx(q["a"] - q["b"])
            mirror = rm.compare_pair(ev, b, a, "mrr")
            assert (mirror.a_better, mirror.b_better, mirror.tied) == (cmp.b_better, cmp.a_better, cmp.tied)


def test_pair_comparison_never_marks_missing_values_as_ties():
    ev = rm.load_retrieval_eval({"snapshot_id": "x", "top_k": 5, "results": [
        {"query_id": "q1", "query": "a", "strategy": "dense", "retrieved_ids": [], "relevant_ids": ["c"],
         "latency_ms": 1.0, "metrics": {"mrr": None}},
        {"query_id": "q1", "query": "a", "strategy": "bm25", "retrieved_ids": [], "relevant_ids": ["c"],
         "latency_ms": 1.0, "metrics": {"mrr": 0.0}},
    ]})
    cmp = rm.compare_pair(ev, "dense", "bm25", "mrr")
    assert cmp.not_comparable == 1 and cmp.tied == 0
    summary = {s.strategy: s for s in rm.strategy_summary(ev, "mrr")}
    assert summary["dense"].mean is None and summary["dense"].missing == 1
    assert summary["bm25"].mean == 0.0 and summary["bm25"].n == 1


def test_metric_equivalences_are_stated_for_single_label_queries(ev):
    notes = " ".join(rm.metric_equivalences(ev))
    assert ev.single_relevant_label
    assert "Recall@5 and Hit rate@5 are identical" in notes
    assert "Precision@5" in notes


# --- reliability metrics -------------------------------------------------------------


def test_every_reported_metric_is_described(pub):
    for rid in ("reliability_initial", "reliability_postfix"):
        assert rm.unknown_metric_ids(pub.reports[rid].data) == []


def test_reliability_measures_carry_sample_sizes_and_states(pub):
    rerun = pub.reports["reliability_postfix"].data["metrics"]
    by_key = {(m.metric_id, m.key): m for mid in rerun for m in rm.metric_measures(mid, rerun[mid])}
    m4 = by_key[("M4", "rate")]
    assert (m4.numerator, m4.denominator, m4.state, m4.direction) == (0, 11, rm.ZERO, "lower")
    for mid in ("M2b", "M3"):
        m = by_key[(mid, "rate")]
        assert m.denominator == 0 and m.state == rm.NOT_APPLICABLE and rm.fmt_value(m.value, m.state) == "n/a"
    m12 = by_key[("M12", "rate")]
    assert (m12.numerator, m12.denominator, m12.value) == (3, 4, 0.75)
    m5r = by_key[("M5", "recall")]
    assert (m5r.numerator, m5r.denominator, m5r.value) == (3, 4, 0.75)
    for m in by_key.values():
        assert m.state != rm.MISSING, (m.metric_id, m.key)


def test_run_comparison_flags_only_m8_and_m9(pub):
    cmp = rm.compare_reliability_runs(pub.reports["reliability_initial"].data,
                                      pub.reports["reliability_postfix"].data)
    assert {c.spec.metric_id for c in cmp if c.changed} == {"M8", "M9"}
    m8 = next(c for c in cmp if c.spec.metric_id == "M8")
    initial_8b = next(m for m in m8.initial if m.key == "m8b")
    rerun_8b = next(m for m in m8.rerun if m.key == "m8b")
    assert initial_8b.state == rm.NOT_APPLICABLE and initial_8b.denominator == 0
    assert (rerun_8b.numerator, rerun_8b.denominator, rerun_8b.state) == (1, 1, rm.VALUE)
    assert len(m8.exclusions_initial) == 1 and len(m8.exclusions_rerun) == 0


# --- configuration ablation ----------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
VALID = {"chunk500_overlap50_fixed_dim128", "chunk500_overlap50_fixed_dim384"}


@pytest.fixture(scope="module")
def raw_ablation(pub):
    return pub.reports["ablation"].data


@pytest.fixture(scope="module")
def ab(raw_ablation, ev):
    return rm.load_ablation(raw_ablation, ev)


def test_ablation_uses_every_row_and_configuration(ab, raw_ablation):
    assert len(ab.rows) == len(raw_ablation) == 972
    assert len(ab.configs) == 54 == len({r["experiment_id"] for r in raw_ablation})
    assert len(ab.query_ids) == 6 and len(ab.answerable_query_ids) == 5
    assert ab.strategies == ("dense", "bm25", "hybrid")
    assert ab.values("chunk_size") == [250, 500, 1000] and ab.values("overlap") == [0, 50, 100]
    assert ab.values("chunker") == ["fixed", "sentence", "paragraph"] and ab.values("embedding_dim") == [128, 384]
    for c in ab.configs:
        assert len(ab.rows_for(c.experiment_id)) == 18


def test_label_validity_is_derived_from_the_reproduced_retrieval_eval(ab):
    assert ab.reference_config == "chunk500_overlap50_fixed_dim384"
    assert ab.deployed_chunking == (500, 50, "fixed")
    assert {c.experiment_id for c in ab.valid_configs} == VALID


def test_derived_chunking_matches_the_pinned_index_metadata(ab):
    pinned = json.loads((REPO / "data/index/snapshots/nist-only-reliability-v1/nist-only-index.json")
                        .read_text(encoding="utf-8"))["chunking"]
    assert (pinned["chunk_size"], pinned["chunk_overlap"], pinned["strategy"]) == ab.deployed_chunking


def test_label_validity_agrees_with_chunk_text_where_local_indexes_exist(ab, ev):
    """Local-only cross-check: valid configurations are exactly those whose labelled chunk IDs hold
    the same text as in the deployed index (the ablation indexes are not published)."""
    ablation_dir = REPO / "data/index/ablation"
    if not ablation_dir.is_dir() or len(list(ablation_dir.glob("*.json"))) < len(ab.configs):
        pytest.skip("local ablation indexes are not available")
    pinned = json.loads((REPO / "data/index/snapshots/nist-only-reliability-v1/nist-only-index.json")
                        .read_text(encoding="utf-8"))["chunks"]
    labels = {i for q in ev.answerable_queries for i in q.relevant_ids}
    for c in ab.configs:
        chunks = json.loads((ablation_dir / f"{c.experiment_id}.json").read_text(encoding="utf-8"))["chunks"]
        same = all(lab in chunks and chunks[lab]["text"] == pinned[lab]["text"] for lab in labels)
        assert same == c.labels_valid, c.experiment_id


def test_no_reproducing_configuration_fails_closed(raw_ablation, ev):
    altered = [{**r, "metrics": {**r["metrics"], "mrr": 0.123}} for r in raw_ablation]
    ab2 = rm.load_ablation(altered, ev)
    assert ab2.deployed_chunking is None and ab2.reference_config is None
    assert not ab2.valid_configs
    a, b = ab2.configs[:2]
    assert not rm.compare_configs(ab2, a, b, "mrr", "dense").comparable
    assert rm.compare_configs(ab2, a, b, "index_size_bytes").comparable


@pytest.mark.parametrize("kwargs,expected", [
    ({}, 54), ({"dims": [384]}, 27), ({"chunk_sizes": [500]}, 18), ({"chunkers": ["sentence"]}, 18),
    ({"overlaps": [0, 100]}, 36), ({"chunk_sizes": [1000], "overlaps": [50], "chunkers": ["fixed"]}, 2),
    ({"labels_valid_only": True}, 2), ({"dims": []}, 0),
])
def test_filter_configs(ab, kwargs, expected):
    got = rm.filter_configs(ab, **kwargs)
    assert len(got) == expected
    for c in got:
        for field_name, key in (("chunk_size", "chunk_sizes"), ("overlap", "overlaps"),
                                ("chunker", "chunkers"), ("embedding_dim", "dims")):
            if key in kwargs:
                assert getattr(c, field_name) in kwargs[key]


def test_config_summary_averages_recorded_values_only(ab, raw_ablation):
    for c in ab.configs:
        for s in ab.strategies:
            rows = [r for r in raw_ablation if r["experiment_id"] == c.experiment_id and r["strategy"] == s]
            for metric in rm.RETRIEVAL_METRICS:
                summ = rm.config_summary(ab, c, metric, s)
                vals = [r["metrics"][metric] for r in rows if r["relevant_ids"]]
                assert summ.n == 5 and summ.mean == pytest.approx(sum(vals) / 5)
                assert summ.comparable == c.labels_valid
            lat = rm.config_summary(ab, c, "latency_ms", s)
            assert lat.n == 6 and lat.mean == pytest.approx(sum(r["latency_ms"] for r in rows) / 6)
            assert lat.comparable
        size = rm.config_summary(ab, c, "index_size_bytes")
        assert size.n == 1 and size.strategy is None
        assert size.mean == next(r["index_size_bytes"] for r in raw_ablation
                                 if r["experiment_id"] == c.experiment_id)


def test_precision_rows_with_fewer_than_k_retrieved_are_counted(ab, raw_ablation):
    total = sum(rm.config_summary(ab, c, "precision_at_k", s).short_retrievals
                for c in ab.configs for s in ab.strategies)
    assert total == sum(1 for r in raw_ablation if r["relevant_ids"] and len(r["retrieved_ids"]) < 5) > 0


def test_valid_reference_configuration_matches_the_retrieval_eval(ab, ev):
    ref = ab.config("chunk500_overlap50_fixed_dim384")
    for s in rm.strategy_summary(ev, "mrr"):
        assert rm.config_summary(ab, ref, "mrr", s.strategy).mean == pytest.approx(s.mean)


def test_compare_configs_refuses_relevance_metrics_on_invalid_labels(ab):
    a, b = ab.config("chunk500_overlap50_fixed_dim384"), ab.config("chunk250_overlap0_fixed_dim384")
    cmp = rm.compare_configs(ab, a, b, "mrr", "dense")
    assert not cmp.comparable and "chunk250_overlap0_fixed_dim384" in cmp.reason
    assert cmp.per_query == () and cmp.summary_a is None
    assert set(cmp.differences) == {"chunk size", "overlap"}


def test_compare_configs_on_valid_pair_and_on_cost(ab, raw_ablation):
    a, b = ab.config("chunk500_overlap50_fixed_dim128"), ab.config("chunk500_overlap50_fixed_dim384")
    cmp = rm.compare_configs(ab, a, b, "mrr", "hybrid")
    assert cmp.comparable and cmp.differences == ("embedding dimension",)
    assert len(cmp.per_query) == 5 and cmp.a_higher + cmp.b_higher + cmp.tied + cmp.not_comparable == 5
    for q in cmp.per_query:
        assert q["diff"] == pytest.approx(q["a"] - q["b"])

    x, y = ab.config("chunk1000_overlap0_paragraph_dim128"), ab.config("chunk250_overlap100_sentence_dim384")
    lat = rm.compare_configs(ab, x, y, "latency_ms", "bm25")
    assert lat.comparable and len(lat.per_query) == 6
    size = rm.compare_configs(ab, x, y, "index_size_bytes", "bm25")
    assert size.comparable and size.per_query == () and size.strategy is None
    raw = {r["experiment_id"]: r["index_size_bytes"] for r in raw_ablation}
    assert (size.summary_a.mean, size.summary_b.mean) == (raw[x.experiment_id], raw[y.experiment_id])


# --- reliability cases ----------------------------------------------------------------

CITATION_CASES = {"nist-cite-dup-001", "nist-cite-invalid-001", "nist-cite-valid-001"}
REFUSED = {"nist-refusal-001", "nist-unans-001", "nist-unans-002"}


@pytest.fixture(scope="module")
def runs(pub):
    return {rid: rm.load_cases(pub.reports[rid].data) for rid in ("reliability_initial", "reliability_postfix")}


def test_every_case_is_loaded_in_both_runs(runs, pub):
    for rid, cases in runs.items():
        assert len(cases) == 15 == rm.case_count(pub.reports[rid].data)
        assert all(c.snapshot_mode for c in cases.values())
    assert set(runs["reliability_initial"]) == set(runs["reliability_postfix"])


def test_refused_cases_and_their_reasons(runs):
    for cases in runs.values():
        refused = rm.filter_cases(cases, outcomes=["refused"])
        assert {c.case_id for c in refused} == REFUSED
        assert {c.refusal_reason for c in refused} == {"no_evidence"}
        assert all(not c.excerpts and not c.final_citations for c in refused)
        assert len(rm.filter_cases(cases, outcomes=["answered"])) == 12


def test_unretrieved_fields_are_not_applicable_or_unavailable_never_zero(runs):
    excerpts = [e for c in runs["reliability_postfix"].values() for e in c.excerpts]
    assert len(excerpts) == 14
    for e in excerpts:
        assert e.rank.state == e.score.state == rm.NOT_APPLICABLE and "not retrieved" in e.rank.reason
        assert e.source_metadata.state == rm.UNAVAILABLE
    for c in runs["reliability_postfix"].values():
        assert c.retrieval_latency_ms.state == rm.NOT_APPLICABLE and "no retrieval" in c.retrieval_latency_ms.reason
        assert c.end_to_end_latency_ms.state == rm.VALUE
        assert c.excerpts_supplied.value == len(c.excerpts)


def test_non_snapshot_runs_keep_recorded_rank_and_latency():
    c = rm.load_case({"case_id": "x", "execution_mode": "live_retrieval",
                      "evidence": [{"chunk_id": "a", "text": "t", "rank": 1, "score": 0.5}],
                      "measurements": {"retrieval_latency_ms": 0.0}, "decision": {"refused": False}})
    assert (c.excerpts[0].rank.value, c.excerpts[0].rank.state) == (1, rm.VALUE)
    assert c.retrieval_latency_ms.state == rm.VALUE and c.retrieval_latency_ms.value == 0.0
    assert rm.load_case({"case_id": "y", "decision": {}}).outcome == rm.MISSING


def test_only_the_controlled_citation_cases_differ_between_runs(runs):
    ini, re_ = runs["reliability_initial"], runs["reliability_postfix"]
    changed = {cid for cid in ini if rm.case_differences(ini[cid], re_[cid])}
    assert changed == CITATION_CASES
    for cid in CITATION_CASES:
        assert ini[cid].claimed_by_generator and not ini[cid].received_by_validation
        assert ini[cid].missing_citations is True and ini[cid].final_citations == ()
        assert re_[cid].received_by_validation == re_[cid].claimed_by_generator
    assert re_["nist-cite-dup-001"].duplicate_citations == ("nist-csf-2.0-overview::chunk-2",)
    assert re_["nist-cite-invalid-001"].invalid_citations == ("nist-csf-2.0-overview::chunk-999",)
    assert "nist-csf-2.0-overview::chunk-999" not in re_["nist-cite-invalid-001"].final_citations
    fields = {k for k, _, _ in rm.case_differences(ini["nist-cite-dup-001"], re_["nist-cite-dup-001"])}
    assert "Received by citation validation" in fields and "Refused" not in fields
    assert rm.filter_cases(re_, changed=changed) and len(rm.filter_cases(re_, changed=changed)) == 3


def test_raw_claim_list_is_unrecorded_rather_than_empty_outside_controlled_cases(runs):
    for cases in runs.values():
        for c in cases.values():
            if c.case_id in CITATION_CASES:
                assert c.claimed_by_generator
            else:
                assert c.claimed_by_generator is None


def test_evidence_comparison_keeps_the_three_kinds_apart(pub, ev, ab, runs):
    rows = rm.evidence_comparison(ev, ab, runs["reliability_postfix"], pub.reports["reliability_postfix"].data)
    by = {r["Aspect"]: r for r in rows}
    assert set(by) == {"Question it answers", "Runs on", "Sample", "Measures", "Does not measure"}
    assert "nist-only-snapshot-v1" in by["Runs on"]["Retrieval evaluation"]
    assert "54 separate indexes" in by["Runs on"]["Configuration ablation"]
    assert "14 fixed excerpts" in by["Runs on"]["Reliability tests"]
    assert "= 972 rows" in by["Sample"]["Configuration ablation"]
    assert "15 cases (nist-only-reliability-v1)" in by["Sample"]["Reliability tests"]
    assert "comparable for 2" in by["Measures"]["Configuration ablation"]
    assert "Retrieval" in by["Does not measure"]["Reliability tests"]


def test_missing_case_in_one_run_is_reported():
    assert rm.case_differences(None, rm.load_case({"case_id": "z"})) == [("Case present", False, True)]


def test_missing_metric_is_reported_as_missing():
    (m,) = rm.metric_measures("M11", None)
    assert m.state == rm.MISSING
    (m,) = rm.metric_measures("M11", {"numerator": 1, "rate": 1.0})
    assert m.state == rm.MISSING
