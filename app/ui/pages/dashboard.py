"""Dashboard page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.ui.benchmark_views import (
    k_values,
    latency_chart,
    metric_tabs,
    strategy_cards,
    summary_table,
)
from app.ui.data import (
    best_strategy,
    display_strategy,
    historical_reports_note,
    index_status,
    is_read_only,
    list_benchmark_reports,
    load_app_paths,
    load_benchmark_report,
    load_csv_rows,
)
from app.ui.theme import (
    chip,
    chips,
    empty_state,
    esc,
    fmt_metric,
    html_block,
    kpi_card,
    kpi_row,
    meta_line,
    section_title,
    status_pill,
)


def _latest_report(paths):
    reports = list_benchmark_reports(paths.report_dir)
    if not reports:
        return None, None
    report = load_benchmark_report(reports[0])
    return reports[0], report


def _rows_from_report(report: dict[str, Any]) -> list[dict[str, Any]]:
    csv_path_str = (report.get("artifacts") or {}).get("csv_summary")
    csv_rows = load_csv_rows(Path(csv_path_str)) if csv_path_str else []
    if csv_rows:
        return csv_rows
    rows: list[dict[str, Any]] = []
    for strat in report.get("strategies", []):
        agg = (strat.get("aggregate") or {}).get("by_k") or {}
        lat = (strat.get("aggregate") or {}).get("latency_ms") or {}
        for k, vals in agg.items():
            rows.append(
                {
                    "strategy": strat.get("strategy"),
                    "k": k,
                    "answerable_questions": strat.get("answerable_count"),
                    "unanswerable_questions": strat.get("unanswerable_count"),
                    "recall_at_k_mean": vals.get("recall_at_k_mean"),
                    "precision_at_k_mean": vals.get("precision_at_k_mean"),
                    "mrr_mean": vals.get("mrr_mean"),
                    "ndcg_at_k_mean": vals.get("ndcg_at_k_mean"),
                    "latency_ms_mean": lat.get("mean"),
                }
            )
    return rows


def render() -> None:
    paths = load_app_paths()
    status = index_status(paths.index_path)
    loaded = bool(status.get("loadable"))

    # --- Index overview ---
    section_title("System overview", "Live index")
    dim = status.get("embedding_dimension")
    kpi_row(
        [
            kpi_card("Indexed documents", status.get("document_count") if loaded else "—"),
            kpi_card("Indexed chunks", status.get("chunk_count") if loaded else "—"),
            kpi_card("Embedding model", status.get("embedding_model_id") or "—", mono=True),
            kpi_card("Embedding dimension", dim if dim is not None else "—"),
        ]
    )
    if loaded:
        html_block(
            chips(
                [
                    status_pill("Index ready", "ok"),
                    chip(status.get("configured_path") or "—", grey=True, title="Configured index"),
                ]
            )
        )
    else:
        st.error(status.get("error") or "Index unavailable.")
    if status.get("is_temp_path"):
        st.warning(
            "Configured index is in a TEMP directory. It may be unavailable after cleanup/reboot. "
            "This UI will not create a replacement index."
        )

    # --- Latest benchmark ---
    section_title("Latest benchmark")
    if is_read_only(paths):
        empty_state(
            "No benchmark results for this corpus",
            "Benchmarks are not run in this public read-only demo, so no current benchmark "
            "results exist for its NIST-only corpus.",
        )
        if historical_reports_note(paths):
            st.caption(historical_reports_note(paths))
        return
    latest_path, report = _latest_report(paths)
    if not report:
        empty_state(
            "No benchmark reports yet",
            "No benchmark reports found in the configured output directory. Run a benchmark in "
            "Benchmark Lab to generate results.",
        )
        return

    rows = _rows_from_report(report)
    ks = k_values(rows)
    focus_k = 3 if 3 in ks else (ks[0] if ks else None)
    ds = report.get("dataset") or {}
    html_block(
        meta_line(
            [
                ("Run", report.get("run_id") or "—"),
                ("Recorded", str(report.get("timestamp_utc", "") or "—")[:19].replace("T", " ")),
                ("Experiment", report.get("experiment_id") or "—"),
                ("Dataset", ds.get("dataset_id", "—")),
            ]
        )
    )

    if focus_k is not None:
        best_name, best_val = best_strategy(rows, "ndcg_at_k_mean", k=focus_k)
        if best_name is not None and best_val is not None:
            html_block(
                '<div class="mr-chips" style="margin-top:0.15rem;">'
                + status_pill(f"Best @ K={focus_k}", "neutral")
                + f'<span style="color:var(--mr-muted);font-size:0.84rem;">{esc(display_strategy(best_name))} '
                f"leads on nDCG ({esc(fmt_metric(best_val))}) from actual report data</span></div>"
            )
        strategy_cards(rows, focus_k, best_name)

    section_title("Strategy comparison", "Answerable questions · higher is better")
    left, right = st.columns([2.1, 1], gap="large")
    with left:
        metric_tabs(rows, height=290)
    with right:
        html_block('<div class="mr-label" style="margin-top:0.55rem;">Retrieval latency (mean)</div>')
        if not latency_chart(rows, stats=False):
            st.caption("No latency data in this report.")
        st.caption("Lower is better. Mean per-question retrieval time in milliseconds.")

    section_title("Detailed summary", "All cutoffs")
    summary_table(rows, latency_stats=False)
    st.caption(
        f"Dataset: {ds.get('dataset_id', '—')} · answerable {ds.get('answerable_count', '—')} / "
        f"unanswerable {ds.get('unanswerable_count', '—')} (evaluated separately). Source: {latest_path}"
    )