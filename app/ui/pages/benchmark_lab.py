"""Benchmark Lab page."""

from __future__ import annotations

import io
import json
import csv
from pathlib import Path
from typing import Any

import altair as alt
import streamlit as st

from app.ui.data import (
    corpus_label,
    display_strategy,
    historical_reports_note,
    index_status,
    is_read_only,
    list_benchmark_reports,
    load_app_paths,
    load_benchmark_report,
    load_csv_rows,
    load_eval_config,
    load_store,
)
from app.ui.theme import (
    LATENCY_COLORS,
    STRATEGY_COLORS,
    configure_altair_chart,
    fmt_metric,
    section_title,
    status_pill,
)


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
            y=alt.Y("value:Q", title=title, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".3f")),
            color=alt.Color("strategy:N", title=None, scale=alt.Scale(range=STRATEGY_COLORS)),
            xOffset=alt.XOffset("strategy:N"),
            tooltip=[
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("k:N", title="Cutoff"),
                alt.Tooltip("value:Q", title=title, format=".3f"),
            ],
        )
        .properties(height=240)
    )
    return configure_altair_chart(chart)


def _latency_chart(rows: list[dict[str, Any]]) -> alt.Chart | None:
    data = []
    seen = set()
    for r in rows:
        sname = r.get("strategy")
        if sname in seen:
            continue
        seen.add(sname)
        for metric, label in [
            ("latency_ms_mean", "Mean"),
            ("latency_ms_median", "Median"),
            ("latency_ms_p95", "P95"),
        ]:
            try:
                val = r.get(metric)
                if val in (None, "", "None"):
                    continue
                data.append({"strategy": display_strategy(sname), "stat": label, "ms": float(val)})
            except Exception:
                continue
    if not data:
        return None
    chart = (
        alt.Chart(alt.Data(values=data))
        .mark_bar(size=16)
        .encode(
            x=alt.X("strategy:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("ms:Q", title="Latency (ms)", axis=alt.Axis(format=".3f")),
            color=alt.Color("stat:N", title=None, scale=alt.Scale(range=LATENCY_COLORS)),
            xOffset=alt.XOffset("stat:N"),
            tooltip=[
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("stat:N", title="Statistic"),
                alt.Tooltip("ms:Q", title="Latency (ms)", format=".3f"),
            ],
        )
        .properties(height=260)
    )
    return configure_altair_chart(chart)


def _load_rows_for_report(report: dict[str, Any]) -> list[dict[str, Any]]:
    csv_path_str = (report.get("artifacts") or {}).get("csv_summary")
    if csv_path_str:
        rows = load_csv_rows(Path(csv_path_str))
        if rows:
            return rows
    rows = []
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
                    "latency_ms_median": lat.get("median"),
                    "latency_ms_p95": lat.get("p95"),
                }
            )
    return rows


def _run_benchmark(paths) -> tuple[dict[str, Any] | None, str | None]:
    # Explicit user action only. Uses existing evaluation APIs/config and real index; never creates a substitute index.
    from measured_rag.deployment import ReadOnlyModeError, ensure_writable

    try:
        ensure_writable("running benchmarks and generating reports")
    except ReadOnlyModeError as exc:
        return None, str(exc)
    if paths.index_path is None or not paths.index_path.exists():
        return None, f"Configured index is missing or unavailable: {paths.index_path}. Cannot run benchmark."
    try:
        from measured_rag.embeddings.hashing import HashingEmbedder
        from measured_rag.evaluation.benchmark import StrategySpec, run_benchmark
        from measured_rag.evaluation.dataset import DatasetValidationError, load_evaluation_dataset
    except Exception as exc:
        return None, f"Failed to import evaluation APIs: {exc}"

    # Configured evaluation index only, as a detached read-only copy (never the
    # application-managed upload index; never writable from the UI).
    store, store_err = load_store(paths.index_path)
    if store is None:
        return None, store_err or "Failed to load index."

    if not paths.dataset_path or not paths.dataset_path.exists():
        return None, f"Dataset not found: {paths.dataset_path}"
    try:
        dataset = load_evaluation_dataset(paths.dataset_path)
    except (DatasetValidationError, Exception) as exc:
        return None, f"Failed to load/validate dataset: {exc}"

    cfg = load_eval_config(paths.eval_config_path)
    strat_cfgs = cfg.get("strategies") or paths.strategies
    strategies = [StrategySpec(name=s.get("name"), params=s.get("params") or {}) for s in strat_cfgs]
    k_values = [int(k) for k in (cfg.get("retrieval") or {}).get("k_values") or paths.k_values]

    embedder = None
    names = {s.name for s in strategies}
    if names & {"dense_vector", "dense", "hybrid_rrf", "hybrid"}:
        dim = store.embedding_dimension or 384
        embedder = HashingEmbedder(dimension=dim)

    config_snapshot = {
        "config_path": str(paths.eval_config_path),
        "dataset_path": str(paths.dataset_path),
        "index_path": str(paths.index_path),
        "strategies": strat_cfgs,
        "k_values": k_values,
    }
    try:
        report = run_benchmark(
            dataset=dataset,
            store=store,
            strategies=strategies,
            k_values=k_values,
            output_dir=paths.report_dir,
            embedder=embedder,
            experiment_id=paths.experiment_id,
            config_snapshot=config_snapshot,
        )
        return report, None
    except Exception as exc:
        return None, f"Benchmark failed: {exc}"


def _fmt_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        out.append(
            {
                "Strategy": display_strategy(r.get("strategy")),
                "K": int(float(r.get("k", 0))) if r.get("k") not in (None, "") else "—",
                "Answerable": r.get("answerable_questions"),
                "Unanswerable": r.get("unanswerable_questions"),
                "Recall@K": fmt_metric(r.get("recall_at_k_mean")),
                "Precision@K": fmt_metric(r.get("precision_at_k_mean")),
                "MRR": fmt_metric(r.get("mrr_mean")),
                "nDCG@K": fmt_metric(r.get("ndcg_at_k_mean")),
                "Latency mean (ms)": fmt_metric(r.get("latency_ms_mean")),
                "Latency median (ms)": fmt_metric(r.get("latency_ms_median")),
                "Latency p95 (ms)": fmt_metric(r.get("latency_ms_p95")),
            }
        )
    return out


def render() -> None:
    paths = load_app_paths()
    status = index_status(paths.index_path)

    # --- Configuration ---
    section_title("Configuration")
    if is_read_only(paths):
        st.markdown(
            '<div class="mr-kv">'
            f'<div class="k">Mode</div><div class="v">Public read-only demo</div>'
            f'<div class="k">Corpus</div><div class="v">{corpus_label(paths)}</div>'
            f'<div class="k">Strategies</div><div class="v">{", ".join(display_strategy((s or {}).get("name")) for s in (paths.strategies or [])) or "—"}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.info(
            "Running benchmarks and generating reports are disabled in this public demo "
            "(both write files on the server). Run Measured RAG locally to benchmark."
        )
        if historical_reports_note(paths):
            st.caption(historical_reports_note(paths))
        return
    st.markdown(
        '<div class="mr-kv">'
        f'<div class="k">Eval config</div><div class="v"><code>{paths.eval_config_path}</code></div>'
        f'<div class="k">Dataset</div><div class="v"><code>{paths.dataset_path or "—"}</code></div>'
        f'<div class="k">Output directory</div><div class="v"><code>{paths.report_dir}</code></div>'
        f'<div class="k">K values</div><div class="v">{", ".join(str(k) for k in (paths.k_values or [])) or "—"}</div>'
        f'<div class="k">Strategies</div><div class="v">{", ".join(display_strategy((s or {}).get("name")) for s in (paths.strategies or [])) or "—"}</div>'
        f'<div class="k">Experiment ID</div><div class="v">{paths.experiment_id or "—"}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if status.get("is_temp_path"):
        st.warning(
            "Configured index path is in a TEMP directory. Benchmarks use the configured index as-is and will fail clearly if unavailable; "
            "no replacement index is created."
        )
    st.markdown('<div style="margin-top:0.4rem;"></div>', unsafe_allow_html=True)
    if not status.get("loadable"):
        st.markdown(status_pill("Index unavailable", "bad"), unsafe_allow_html=True)
        st.error(status.get("error") or "Index unavailable.")
    else:
        st.markdown(
            f'{status_pill("Index ready", "ok")} '
            f'<span class="small-note" style="margin-left:0.4rem;"><code>{status.get("configured_path")}</code> · '
            f'{status.get("embedding_model_id")} ({status.get("embedding_dimension")}d) · {status.get("chunk_count")} chunks</span>',
            unsafe_allow_html=True,
        )

    # --- Execution ---
    section_title("Execution")
    c_run, c_note = st.columns([1, 3])
    with c_run:
        if st.button("Run Benchmark", type="primary", disabled=not status.get("loadable"), use_container_width=True):
            with st.spinner("Running benchmark on the actual local index…"):
                report, err = _run_benchmark(paths)
            if err:
                st.error(err)
            else:
                st.success(f"Benchmark complete: {report.get('run_id')}")
                st.session_state["bench_last_run_id"] = report.get("run_id")
                st.rerun()
    with c_note:
        st.markdown(
            '<div class="small-note" style="padding-top:0.35rem;">Executes Dense, BM25 and Hybrid RRF via existing evaluation APIs. '
            "Writes JSON and CSV reports to the configured output directory. Runs only on explicit action.</div>",
            unsafe_allow_html=True,
        )

    # --- History ---
    section_title("Experiment history")
    report_paths = list_benchmark_reports(paths.report_dir)
    if not report_paths:
        st.info("No benchmark reports found yet.")
        return

    options = {p.name: p for p in report_paths}
    default_name = report_paths[0].name
    last_id = st.session_state.get("bench_last_run_id")
    if last_id:
        for name in options:
            if str(last_id) in name:
                default_name = name
                break

    h1, h2 = st.columns([2, 1])
    with h1:
        sel_name = st.selectbox(
            "Select report",
            list(options.keys()),
            index=list(options.keys()).index(default_name),
        )
    with h2:
        st.markdown(
            f'<div class="small-note" style="padding-top:2.1rem;">{len(report_paths)} report(s) available</div>',
            unsafe_allow_html=True,
        )

    sel_path = options[sel_name]
    report = load_benchmark_report(sel_path)
    if not report:
        st.error(f"Failed to load report: {sel_path}")
        return

    rows = _load_rows_for_report(report)
    ds = report.get("dataset") or {}
    st.markdown(
        f'<div class="small-note">Run <code>{report.get("run_id")}</code> · {report.get("timestamp_utc","")} · '
        f'strategies: {", ".join(display_strategy(s.get("strategy","")) for s in report.get("strategies",[]))}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div style="margin:0.35rem 0 0.1rem 0;">{status_pill("Dataset: " + str(ds.get("dataset_id","—")), "neutral")} '
        f'<span class="small-note">answerable <b>{ds.get("answerable_count","—")}</b> · unanswerable <b>{ds.get("unanswerable_count","—")}</b> '
        f"(retrieval metrics scored on answerable questions only; unanswerable tracked separately)</span></div>",
        unsafe_allow_html=True,
    )

    # Comparisons
    section_title("Strategy comparison")
    st.markdown('<div class="small-note" style="margin-bottom:0.35rem;">Recall@K, Precision@K, MRR, nDCG@K (answerable questions)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        ch = _metric_chart(rows, "recall_at_k_mean", "Recall@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
        ch = _metric_chart(rows, "mrr_mean", "MRR")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
    with c2:
        ch = _metric_chart(rows, "precision_at_k_mean", "Precision@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)
        ch = _metric_chart(rows, "ndcg_at_k_mean", "nDCG@K")
        if ch is not None:
            st.altair_chart(ch, use_container_width=True)

    section_title("Retrieval latency")
    lch = _latency_chart(rows)
    if lch is not None:
        st.altair_chart(lch, use_container_width=True)
    else:
        st.info("No latency data available in this report.")

    section_title("Aggregate summary")
    if rows:
        st.dataframe(_fmt_rows(rows), use_container_width=True, hide_index=True)

    # Per-question
    section_title("Per-question results")
    for strat in report.get("strategies", []):
        sname = display_strategy(strat.get("strategy"))
        with st.expander(f"{sname} — per-question breakdown", expanded=False):
            ans = [q for q in strat.get("per_question", []) if q.get("answerable")]
            unans = [q for q in strat.get("per_question", []) if not q.get("answerable")]

            st.markdown(
                f'{status_pill("Answerable · metrics scored", "ok")} '
                f'<span class="small-note" style="margin-left:0.35rem;">{len(ans)} question(s)</span>',
                unsafe_allow_html=True,
            )
            if ans:
                table = []
                for q in ans:
                    m1 = (q.get("retrieval_metrics") or {}).get("1") or {}
                    m3 = (q.get("retrieval_metrics") or {}).get("3") or {}
                    m5 = (q.get("retrieval_metrics") or {}).get("5") or {}
                    table.append(
                        {
                            "Question ID": q.get("question_id"),
                            "Retrieved": q.get("retrieved_count"),
                            "Latency (ms)": fmt_metric(q.get("latency_ms")),
                            "Recall@1": fmt_metric(m1.get("recall_at_k")),
                            "P@1": fmt_metric(m1.get("precision_at_k")),
                            "MRR@1": fmt_metric(m1.get("mrr")),
                            "nDCG@1": fmt_metric(m1.get("ndcg_at_k")),
                            "Recall@3": fmt_metric(m3.get("recall_at_k")),
                            "nDCG@3": fmt_metric(m3.get("ndcg_at_k")),
                            "Recall@5": fmt_metric(m5.get("recall_at_k")),
                            "nDCG@5": fmt_metric(m5.get("ndcg_at_k")),
                        }
                    )
                st.dataframe(table, use_container_width=True, hide_index=True)

            st.markdown('<div style="margin-top:0.6rem;"></div>', unsafe_allow_html=True)
            st.markdown(
                f'{status_pill("Unanswerable · separate evaluation", "warn")} '
                f'<span class="small-note" style="margin-left:0.35rem;">{len(unans)} question(s) — not scored as retrieval metrics</span>',
                unsafe_allow_html=True,
            )
            if unans:
                utable = []
                for q in unans:
                    ue = q.get("unanswerable_evaluation") or {}
                    utable.append(
                        {
                            "Question ID": q.get("question_id"),
                            "Question": q.get("question"),
                            "Expected refusal": ue.get("expected_refusal"),
                            "Retrieval scored": ue.get("retrieval_scored"),
                            "Retrieved": q.get("retrieved_count"),
                            "Latency (ms)": fmt_metric(q.get("latency_ms")),
                            "Note": ue.get("note"),
                        }
                    )
                st.dataframe(utable, use_container_width=True, hide_index=True)
            st.caption("Unanswerable questions are evaluated separately from retrieval metrics (no Recall/Precision/MRR/nDCG scored).")

    # Downloads
    section_title("Downloads")
    json_text = json.dumps(report, indent=2, ensure_ascii=False)
    csv_path_str = (report.get("artifacts") or {}).get("csv_summary")
    csv_text = None
    if csv_path_str and Path(csv_path_str).exists():
        try:
            csv_text = Path(csv_path_str).read_text(encoding="utf-8")
        except Exception:
            csv_text = None
    if csv_text is None and rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        csv_text = buf.getvalue()

    d1, d2, d3 = st.columns([1, 1, 2])
    with d1:
        st.download_button(
            "Download JSON report",
            data=json_text,
            file_name=f"{report.get('run_id','benchmark')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download CSV summary",
            data=csv_text or "",
            file_name=f"{report.get('run_id','benchmark')}_summary.csv",
            mime="text/csv",
            disabled=not bool(csv_text),
            use_container_width=True,
        )
    with d3:
        st.markdown(
            f'<div class="small-note" style="padding-top:0.5rem;">Report: <code>{sel_path.name}</code><br/>'
            f'CSV: <code>{Path(csv_path_str).name if csv_path_str else "n/a"}</code></div>',
            unsafe_allow_html=True,
        )

