"""Explore Reliability page: renders from published reports only, controls change the analysis."""

from __future__ import annotations

import builtins
import io
from pathlib import Path

import pytest

from measured_rag.config.settings import get_settings

testing = pytest.importorskip("streamlit.testing.v1")

SCRIPT = (
    "from app.ui.pages.explore_reliability import _published, render\n"
    "_published.clear()\n"
    "render()\n"
)


@pytest.fixture(params=["public_demo", "local"])
def mode(request, monkeypatch, tmp_path):
    if request.param == "local":
        monkeypatch.delenv("MEASURED_RAG_MODE", raising=False)
    else:
        monkeypatch.setenv("MEASURED_RAG_MODE", "public_demo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_dir"))
    get_settings.cache_clear()
    yield request.param
    get_settings.cache_clear()


@pytest.fixture
def no_eval_runs(monkeypatch):
    """Fail the test if anything opens a file under data/eval/ (originals, datasets, mixed report)."""
    real_open = io.open
    seen: list[str] = []

    def guarded(file, *args, **kwargs):
        p = Path(str(file)).as_posix() if isinstance(file, (str, Path)) else ""
        seen.append(p)
        assert "data/eval/" not in p, p
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    # The guard really intercepts pathlib reads, including of data/eval/ paths.
    with pytest.raises(AssertionError):
        (Path(__file__).resolve().parents[2] / "data" / "eval" / "runs" / ".gitkeep").read_bytes()
    yield seen


def _app():
    at = testing.AppTest.from_string(SCRIPT, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "warning", "info", "error"):
        parts += [str(getattr(e, "value", "")) for e in getattr(at, kind, [])]
    return "\n".join(parts)


def _frames(at):
    return [e.value for e in at.dataframe]


def test_overview_shows_sample_sizes_states_and_provenance(mode, no_eval_runs):
    at = _app()
    assert not at.error
    text = _text(at)
    assert "6 queries (5 with a relevant chunk)" in text
    assert "54 configurations" in text and "= 972 rows" in text
    assert "15 cases × 2 runs" in text
    assert "do not measure retrieval" in text.lower() or "not a retrieval measurement" in text.lower()
    for label in ("Zero (measured)", "Not applicable", "Unavailable", "Missing"):
        assert label in text
    rel = _frames(at)[0]
    m4 = rel[rel["Metric"] == "M4"].iloc[0]
    assert (m4["Re-run"], m4["Re-run n"], m4["Re-run state"]) == ("0.000", "0/11", "Zero (measured)")
    for mid in ("M2b", "M3"):
        row = rel[rel["Metric"] == mid].iloc[0]
        assert (row["Re-run"], row["Re-run n"], row["Re-run state"]) == ("n/a", "0/0", "Not applicable")
    prov = _frames(at)[1]
    assert len(prov) == 4 and set(prov["Hash check"]) == {"Matched pin"}
    assert any("data/published/nist-only/" in p for p in no_eval_runs), "reports were read via the loader"
    assert "non-contiguous" in text and "not verbatim source passages" in text
    assert "cisa" not in text.lower()


def test_changed_only_toggle_filters_to_m8_and_m9(mode):
    at = _app()
    full = _frames(at)[0]
    at.toggle(key="er_rel_changed").set_value(True).run()
    changed = _frames(at)[0]
    assert set(changed["Metric"]) == {"M8", "M9"}
    assert len(changed) < len(full)


def test_strategy_controls_change_the_analysis(mode, no_eval_runs):
    at = _app()
    at.radio(key="er_section").set_value("Strategy comparison").run()
    assert not at.exception and not at.error
    text = _text(at)
    assert "not statistically established" in text
    assert "Recall@5 and Hit rate@5 are identical" in text
    summary = _frames(at)[0]
    assert list(summary["n"]) == [5, 5, 5] and list(summary["Latency n"]) == [6, 6, 6]
    assert "Mean MRR" in summary.columns

    at.selectbox(key="er_metric").set_value("hit_rate_at_k").run()
    assert "Mean Hit rate@5" in _frames(at)[0].columns

    ranks = _frames(at)[1]
    noans = ranks[ranks["Query ID"] == "q-noanswer-001"].iloc[0]
    assert noans["Dense"] == noans["BM25"] == noans["Hybrid RRF"] == "no relevant chunk"

    at.selectbox(key="er_pair_a").set_value("bm25").run()
    pair = _frames(at)[2]
    assert "BM25" in pair.columns and len(pair) == 5
    assert "q-noanswer-001" not in set(pair["Query ID"])


def _configs(at):
    at.radio(key="er_section").set_value("Configurations").run()
    assert not at.exception and not at.error
    return at


def test_configuration_explorer_shows_all_configurations_and_label_validity(mode, no_eval_runs):
    at = _configs(_app())
    text = _text(at)
    assert "54 configurations × 6 queries × 3 strategies = 972 recorded rows" in text
    assert "same NIST source" in text and "nothing is interpolated" in text
    assert "comparable for only 2 of 54 configurations" in text
    table = _frames(at)[0]
    assert len(table) == 54 and list(table["n"].unique()) == [5]
    flags = dict(zip(table["Configuration"], table["Labels"], strict=True))
    assert {k for k, v in flags.items() if v == "Comparable"} == {
        "chunk500_overlap50_fixed_dim128", "chunk500_overlap50_fixed_dim384"}
    # Zeros scored against mismatched labels are never shown as a measured zero.
    invalid = table[table["Labels"] == "Not comparable"]
    assert set(invalid["State"]) == {"Not comparable"}
    assert set(table[table["Labels"] == "Comparable"]["State"]) == {"Measured"}
    assert "Showing 54 of 54 configurations (972 of 972 rows)" in text


def test_configuration_filters_and_label_toggle_change_the_table(mode):
    at = _configs(_app())
    at.multiselect(key="er_cfg_dim").set_value([384]).run()
    table = _frames(at)[0]
    assert len(table) == 27 and set(table["Dim"]) == {384}
    at.multiselect(key="er_cfg_chunker").set_value(["sentence"]).run()
    table = _frames(at)[0]
    assert len(table) == 9 and set(table["Chunker"]) == {"sentence"}
    assert "Showing 9 of 54 configurations (162 of 972 rows)" in _text(at)

    at.multiselect(key="er_cfg_dim").set_value([128, 384]).run()
    at.multiselect(key="er_cfg_chunker").set_value(["fixed", "sentence", "paragraph"]).run()
    at.toggle(key="er_cfg_valid_only").set_value(True).run()
    assert set(_frames(at)[0]["Configuration"]) == {
        "chunk500_overlap50_fixed_dim128", "chunk500_overlap50_fixed_dim384"}

    at.multiselect(key="er_cfg_size").set_value([]).run()
    assert "No configuration matches these filters." in _text(at)


def test_configuration_metric_and_strategy_controls(mode):
    at = _configs(_app())
    mrr_dense = _frames(at)[0]["MRR"].tolist()
    at.selectbox(key="er_cfg_strategy").set_value("bm25").run()
    assert _frames(at)[0]["MRR"].tolist() != mrr_dense

    at.selectbox(key="er_cfg_metric").set_value("precision_at_k").run()
    assert "Rows with < 5 retrieved" in _frames(at)[0].columns

    at.selectbox(key="er_cfg_metric").set_value("index_size_bytes").run()
    table = _frames(at)[0]
    assert "Labels" not in table.columns and len(table) == 54 and set(table["n"]) == {1}
    assert not [s for s in at.selectbox if s.key == "er_cfg_strategy"]
    assert not [t for t in at.toggle if t.key == "er_cfg_valid_only"]


def test_configuration_comparison(mode):
    at = _configs(_app())
    assert at.selectbox(key="er_cfg_a").value == "chunk500_overlap50_fixed_dim128"
    assert at.selectbox(key="er_cfg_b").value == "chunk500_overlap50_fixed_dim384"
    per_query = _frames(at)[2]
    assert len(per_query) == 5 and "Settings that differ: embedding dimension" in _text(at)

    at.selectbox(key="er_cfg_a").set_value("chunk250_overlap0_fixed_dim128").run()
    assert "cannot be compared" in _text(at)
    # Only the configuration table and the all-rows table; no comparison tables.
    assert len(_frames(at)) == 2

    at.selectbox(key="er_cfg_metric").set_value("latency_ms").run()
    frames = _frames(at)
    assert len(frames) == 4 and len(frames[2]) == 6  # the last frame is the all-rows table


def _questions(at):
    at.radio(key="er_section").set_value("Questions").run()
    assert not at.exception and not at.error
    return at


def _field_values(frame, key_col="Field"):
    return dict(zip(frame[key_col], frame.iloc[:, 1], strict=True))


def _frame_with(at, column):
    (frame,) = [f for f in [*_frames(at), *(t.value for t in at.table)] if column in f.columns]
    return frame


def test_question_investigation_lists_cases_and_explains_the_evidence(mode, no_eval_runs):
    at = _questions(_app())
    text = _text(at)
    assert "15 reliability cases" in text and "nothing is retrieved" in text and "not published" in text
    cases = _frames(at)[0]
    assert len(cases) == 15 and set(cases.loc[cases["Differs between runs"] == "Yes", "Case"]) == {
        "nist-cite-dup-001", "nist-cite-invalid-001", "nist-cite-valid-001"}
    # First case: evidence fields are explicit, never blank or zero.
    excerpt = _field_values(_frames(at)[1])
    assert excerpt["Retrieval rank"].startswith("Not applicable") and "not retrieved" in excerpt["Retrieval rank"]
    assert excerpt["Document ID, metadata, provenance"].startswith("Unavailable")
    assert excerpt["Traceability of this excerpt"].startswith("Unavailable")
    meas = _field_values(_frame_with(at, "Measurement"), "Measurement")
    assert meas["Retrieval latency"].startswith("Not applicable")
    assert "it does not mean the excerpt was retrieved" in text
    assert "not retrieved passages" in text  # the answer text's own 'retrieved evidence' wording is qualified
    assert "Not applicable — Not applicable" not in excerpt["Retrieval rank"]
    checks = _field_values(_frame_with(at, "Check"), "Check")
    assert checks["Claimed by the generator (raw output)"].startswith("Not recorded separately")
    assert checks["Received by citation validation"] != "none"


def test_question_filters_and_run_selector(mode):
    at = _questions(_app())
    at.radio(key="er_case_outcome").set_value("refused").run()
    assert set(_frames(at)[0]["Case"]) == {"nist-refusal-001", "nist-unans-001", "nist-unans-002"}
    assert "No evidence excerpt was supplied" in _text(at)
    assert "no evidence was supplied and nothing was retrieved" in _text(at)
    assert "excerpts above" not in _text(at)

    at.radio(key="er_case_outcome").set_value("all").run()
    at.toggle(key="er_case_changed").set_value(True).run()
    assert len(_frames(at)[0]) == 3

    at.selectbox(key="er_case").set_value("nist-cite-dup-001").run()
    rerun_checks = _field_values(_frame_with(at, "Check"), "Check")
    assert rerun_checks["Duplicates"] == "nist-csf-2.0-overview::chunk-2"
    diffs = _frames(at)[-1]
    row = diffs[diffs["Field"] == "Received by citation validation"].iloc[0]
    assert row["Initial run"] == "none" and "chunk-2" in row["Re-run"]

    at.radio(key="er_case_run").set_value("reliability_initial").run()
    initial_checks = _field_values(_frame_with(at, "Check"), "Check")
    assert initial_checks["Received by citation validation"] == "none"
    assert initial_checks["Claimed by the generator (raw output)"].count("chunk-2") == 2
    assert initial_checks["Citations missing"] == "Yes"


def test_methodology_and_provenance(mode, no_eval_runs):
    at = _app()
    at.radio(key="er_section").set_value("Methodology").run()
    assert not at.exception and not at.error
    text = _text(at)

    evidence = _frame_with(at, "Aspect")
    assert list(evidence.columns) == ["Aspect", "Retrieval evaluation", "Configuration ablation",
                                      "Reliability tests"]
    assert "No composite score is computed" in text

    metrics = _frame_with(at, "Definition")
    assert len(metrics) == 4
    assert dict(zip(metrics["Metric"], metrics["Query with no relevant chunk"], strict=True))["Recall@5"] == \
        "Recorded as null"
    assert "chunk500_overlap50_fixed_dim384 reproduces the published retrieval evaluation exactly" in text
    assert "rows for queries with a relevant chunk retrieved fewer than 5 chunks" in text

    classes = _frame_with(at, "Class")
    heuristic = set(classes.loc[classes["Class"] == "Heuristic diagnostic", "Metric"])
    assert heuristic == {"M2a", "M10a"}
    assert "expected outcome, is not published" in text and "no retrieval runs" in text

    trace = _frame_with(at, "Excerpts")
    counts = dict(zip(trace["Check"], trace["Excerpts"], strict=True))
    assert counts["Excerpts checked"] == 14 and counts["Combines sentences from separate source places"] == 6
    assert "It does not mean the excerpt was retrieved" in text

    prov = _frame_with(at, "Original SHA-256")
    assert len(prov) == 4 and set(prov["Hash check"]) == {"Matched pin"}
    removed = dict(zip(prov["Report"], prov["Removed in publishing"], strict=True))
    assert "platform (removed)" in removed["Reliability evaluation, re-run (2026-11-28)"]
    # The approved report disclosures are shown verbatim (HTML-escaped inside the note markup).
    from app.ui.theme import esc
    from measured_rag.published_reports import load_published_reports

    for rep in load_published_reports().reports.values():
        assert esc(rep.note) in text
    assert "cisa" not in text.lower()


def test_failed_verification_shows_nothing_but_an_error(monkeypatch):
    from measured_rag import published_reports

    def boom(*a, **k):
        raise published_reports.PublishedReportsError("published report does not match its pinned SHA-256: x")

    monkeypatch.setattr(published_reports, "load_published_reports", boom)
    import app.ui.pages.explore_reliability as page

    monkeypatch.setattr(page, "load_published_reports", boom)
    at = _app()
    assert len(at.error) == 1 and "failed verification" in at.error[0].value
    assert not at.dataframe and not at.radio
