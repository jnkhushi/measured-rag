"""Dashboard page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import streamlit as st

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
from app.ui.theme import STRATEGY_COLORS, configure_altair_chart, fmt_metric, section_title, status_pill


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


def _metric_chart(rows: list[dict[str, Any]], metric: str, title: str) -> alt.Chart | None:
    data = []
    for r in rows:
        try:
            val = r.get(metric)
            if val in (None, "", "None"):
                continue
            data.append(
                {
                    "strategy": display_strategy(r.get("strategy")),
                    "k": f"K={int(float(r.get('k', 0)))}",
                    "value": float(val),
                }
            )
        except Exception:
            continue
    if not data:
        return None
    chart = (
        alt.Chart(alt.Data(values=data))
        .mark_bar(size=18)
        .encode(
            x=alt.X("k:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "value:Q",
                title=title,
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".3f"),
            ),
            color=alt.Color(
                "strategy:N",
                title=None,
                scale=alt.Scale(range=STRATEGY_COLORS),
            ),
            xOffset=alt.XOffset("strategy:N"),
            tooltip=[
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("k:N", title="Cutoff"),
                alt.Tooltip("value:Q", title=title, format=".3f"),
            ],
        )
        .properties(height=220)
    )
    return configure_altair_chart(chart)


def _latency_chart(rows: list[dict[str, Any]]) -> alt.Chart | None:
    data = []
    seen = set()
    for r in rows:
        key = r.get("strategy")
        if key in seen:
            continue
        seen.add(key)
        try:
            val = r.get("latency_ms_mean")
            if val in (None, "", "None"):
                continue
            data.append({"strategy": display_strategy(key), "value": float(val)})
        except Exception:
            continue
    if not data:
        return None
    chart = (
        alt.Chart(alt.Data(values=data))
        .mark_bar(size=28)
        .encode(
            y=alt.Y("strategy:N", title=None, sort="-x"),
            x=alt.X("value:Q", title="Mean latency (ms)", axis=alt.Axis(format=".3f")),
            color=alt.Color("strategy:N", legend=None, scale=alt.Scale(range=STRATEGY_COLORS)),
            tooltip=[
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("value:Q", title="Mean latency (ms)", format=".3f"),
            ],
        )
        .properties(height=140)
    )
    return configure_altair_chart(chart)


def render() -> None:
    paths = load_app_paths()
    status = index_status(paths.index_path)

    # Summary KPIs
    section_title("System overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Indexed documents", status.get("document_count") if status.get("loadable") else "—")
    k2.metric("Indexed chunks", status.get("chunk_count") if status.get("loadable") else "—")
    k3.metric("Embedding model", status.get("embedding_model_id") or "—")
    dim = status.get("embedding_dimension")
    k4.metric("Embedding dimension", dim if dim is not None else "—")

    # Index status (compact)
    st.markdown('<div style="margin-top:0.35rem;"></div>', unsafe_allow_html=True)
    if status.get("loadable"):
        msg = f"Index loaded · <code>{status.get('configured_path')}</code>"
        st.markdown(
            f'<div class="small-note">{status_pill("Ready", "ok")} &nbsp; {msg}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error(status.get("error") or "Index unavailable.")
    if status.get("is_temp_path"):
        st.warning(
            "Configured index is in a TEMP directory. It may be unavailable after cleanup/reboot. "
            "This UI will not create a replacement index."
        )

    # Latest benchmark
    section_title("Latest benchmark")
    if is_read_only(paths):
        st.info(
            "Benchmarks are not run in this public read-only demo, so no current benchmark "
            "results exist for its NIST-only corpus."
        )
        if historical_reports_note(paths):
            st.caption(historical_reports_note(paths))
        return
    latest_path, report = _latest_report(paths)
    if not report:
        st.info("No benchmark reports found in the configured output directory. Run a benchmark in Benchmark Lab to generate results.")
        return

    rows = _rows_from_report(report)
    ks = sorted({int(float(r.get("k", 0))) for r in rows if r.get("k") is not None})
    focus_k = 3 if 3 in ks else (ks[0] if ks else None)

    run_meta = (
        f"Run <code>{report.get('run_id')}</code> · {report.get('timestamp_utc','')} · "
        f"experiment <code>{report.get('experiment_id') or '—'}</code>"
    )
    st.markdown(f'<div class="small-note">{run_meta}</div>', unsafe_allow_html=True)

    if focus_k is not None:
        best_name, best_val = best_strategy(rows, "ndcg_at_k_mean", k=focus_k)
        focus = [r for r in rows if int(float(r.get("k", 0))) == focus_k]
        if best_name is not None and best_val is not None:
            st.markdown(
                f'<div style="margin:0.55rem 0 0.35rem 0;">{status_pill("Best @ K="+str(focus_k), "neutral")} '
                f'<span class="mr-muted" style="font-size:0.84rem;">{display_strategy(best_name)} leads on nDCG '
                f"({fmt_metric(best_val)}) from actual report data</span></div>",
                unsafe_allow_html=True,
            )

        cols = st.columns(max(1, len(focus)))
        for i, r in enumerate(focus):
            sname = str(r.get("strategy"))
            is_best = sname == best_name
            label = display_strategy(sname)
            border = "border-color: rgba(53,201,138,0.45);" if is_best else ""
            with cols[i]:
                st.markdown(
                    f"""
<div class="mr-surface" style="{border}">
  <div class="mr-kpi-label">{label} {"· leading" if is_best else ""}</div>
  <div class="mr-kpi-value" style="font-size:1.15rem;">nDCG {fmt_metric(r.get('ndcg_at_k_mean'))}</div>
  <div class="mr-kpi-note">Recall {fmt_metric(r.get('recall_at_k_mean'))} · MRR {fmt_metric(r.get('mrr_mean'))} · P@K {fmt_metric(r.get('precision_at_k_mean'))}</div>
  <div class="mr-kpi-note">Latency {fmt_metric(r.get('latency_ms_mean'))} ms (mean)</div>
</div>
""",
                    unsafe_allow_html=True,
                )

    section_title("Strategy comparison")
    c1, c2 = st.columns(2)
    with c1:
        ch = _metric_chart(rows, "ndcg_at_k_mean", "nDCG@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
        ch = _metric_chart(rows, "recall_at_k_mean", "Recall@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
    with c2:
        ch = _metric_chart(rows, "mrr_mean", "MRR")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
        ch = _metric_chart(rows, "precision_at_k_mean", "Precision@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
        lch = _latency_chart(rows)
        if lch is not None:
            st.markdown('<div class="mr-kpi-label" style="margin:0.2rem 0 0.2rem 0;">Retrieval latency (mean)</div>', unsafe_allow_html=True)
            st.altair_chart(lch, use_container_width=True)

    section_title("Detailed summary")
    if rows:
        display_rows = []
        for r in rows:
            display_rows.append(
                {
                    "strategy": display_strategy(r.get("strategy")),
                    "k": int(float(r.get("k", 0))),
                    "answerable": r.get("answerable_questions"),
                    "unanswerable": r.get("unanswerable_questions"),
                    "recall@k": fmt_metric(r.get("recall_at_k_mean")),
                    "precision@k": fmt_metric(r.get("precision_at_k_mean")),
                    "mrr": fmt_metric(r.get("mrr_mean")),
                    "ndcg@k": fmt_metric(r.get("ndcg_at_k_mean")),
                    "latency_mean_ms": fmt_metric(r.get("latency_ms_mean")),
                }
            )
        st.dataframe(display_rows, use_container_width=True, hide_index=True)

    ds = report.get("dataset") or {}
    st.caption(
        f"Dataset: {ds.get('dataset_id', '—')} · answerable {ds.get('answerable_count', '—')} / "
        f"unanswerable {ds.get('unanswerable_count', '—')} (evaluated separately). Source: {latest_path}"
    )

