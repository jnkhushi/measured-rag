"""All-rows ablation table, NIST source labels and workspace source labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from app.ui import reliability_model as rm  # noqa: E402
from measured_rag.published_reports import load_published_reports  # noqa: E402


@pytest.fixture(scope="module")
def ablation():
    pub = load_published_reports()
    ev = rm.load_retrieval_eval(pub.reports["retrieval_eval"].data)
    return pub.reports["ablation"].data, rm.load_ablation(pub.reports["ablation"].data, ev)


def test_every_published_row_is_a_record_with_its_recorded_values(ablation):
    raw, ab = ablation
    records = rm.ablation_records(ab)
    assert len(records) == len(raw) == 972
    for rec, row in zip(records, raw, strict=True):
        assert rec["Configuration"] == row["experiment_id"] and rec["Query"] == row["query_id"]
        assert rec["Strategy"] == rm.STRATEGY_NAMES[row["strategy"]]
        assert rec["MRR"] == row["metrics"]["mrr"] and rec["Recall@5"] == row["metrics"]["recall_at_k"]
        assert rec["Latency (ms)"] == row["latency_ms"]
    # Nulls stay nulls (Recall is undefined for the query without a relevant chunk): 54 x 3.
    assert sum(1 for r in records if r["Recall@5"] is None) == 162
    assert all(r["Has relevant chunk"] == "no" for r in records if r["Recall@5"] is None)


def test_row_filters_are_exact(ablation):
    _, ab = ablation
    records = rm.ablation_records(ab)
    assert len(rm.filter_records(records)) == 972
    assert len(rm.filter_records(records, comparable_only=True)) == 2 * 18
    assert len(rm.filter_records(records, strategies=["BM25"], queries=["q-exact-001"])) == 54
    hits = rm.filter_records(records, search="SENTENCE")
    assert len(hits) == 324 and all(r["Chunker"] == "sentence" for r in hits)
    assert rm.filter_records(records, search="no-such-value") == []


def test_all_rows_table_in_the_public_app(monkeypatch):
    from measured_rag.config.settings import get_settings

    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("MEASURED_RAG_MODE", "public_demo")
    get_settings.cache_clear()
    at = testing.AppTest.from_file(str(REPO / "app/streamlit_public.py"), default_timeout=120)
    at.run()
    at.radio(key="mr_nav").set_value("Explore Reliability").run()
    at.radio(key="er_section").set_value("Configurations").run()
    assert not at.exception
    caption = " ".join(str(c.value) for c in at.caption)
    assert "972 of 972 rows match. Showing rows 1–50" in caption
    at.text_input(key="er_rows_search").input("q-noanswer-001").run()
    caption = " ".join(str(c.value) for c in at.caption)
    assert "162 of 972 rows match" in caption
    get_settings.cache_clear()


def test_nist_answer_markers_become_numbered_readable_sources():
    from app.ui.pages.ask_documents import readable_answer, source_label

    cites = ["nist-csf-2.0-overview::chunk-0", "nist-csf-2.0-overview::chunk-4"]
    raw = ("Grounded extractive answer:\nFirst. [chunk_id=nist-csf-2.0-overview::chunk-0]\n"
           "Second. [chunk_id=nist-csf-2.0-overview::chunk-4]\nCitations: [a, b]")
    assert readable_answer(raw, cites) == "Grounded extractive answer:\nFirst. [1]\nSecond. [2]"
    assert source_label(cites[1]) == "NIST CSF 2.0 overview · passage 5"
    assert source_label("other") == "other"


def test_workspace_source_label_puts_the_page_first():
    from app.ui.pages.pdf_playground import _source_label

    assert _source_label(2, {"document_name": "a-very-long-file-name.pdf", "page": 7}).startswith("[2] p. 7 · ")
