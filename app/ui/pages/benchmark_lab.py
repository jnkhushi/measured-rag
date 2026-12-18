"""Benchmark Lab page."""

from __future__ import annotations

import csv
import io
import json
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
    chip,
    chips,
    esc,
    fmt_metric,
    html_block,
    kv_grid,
    meta_line,
    section_title,
    status_pill,
    to_float,
)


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


def _strategy_names(paths) -> str:
    return ", ".join(display_strategy((s or {}).get("name")) for s in (paths.strategies or [])) or "—"


def _per_question_tables(strat: dict[str, Any]) -> None:
    ans = [q for q in strat.get("per_question", []) if q.get("answerable")]
    unans = [q for q in strat.get("per_question", []) if not q.get("answerable")]

    html_block(
        '<div class="mr-chips">'
        + status_pill("Answerable · metrics scored", "ok")
        + f'<span class="mr-section-hint">{len(ans)} question(s)</span></div>'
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
                    "Latency (ms)": to_float(q.get("latency_ms")),
                    "Recall@1": to_float(m1.get("recall_at_k")),
                    "P@1": to_float(m1.get("precision_at_k")),
                    "MRR@1": to_float(m1.get("mrr")),
                    "nDCG@1": to_float(m1.get("ndcg_at_k")),
                    "Recall@3": to_float(m3.get("recall_at_k")),
                    "nDCG@3": to_float(m3.get("ndcg_at_k")),
                    "Recall@5": to_float(m5.get("recall_at_k")),
                    "nDCG@5": to_float(m5.get("ndcg_at_k")),
                }
            )
        score_cols = ("Recall@1", "P@1", "MRR@1", "nDCG@1", "Recall@3", "nDCG@3", "Recall@5", "nDCG@5")
        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Question ID": st.column_config.TextColumn("Question ID", width="medium"),
                "Retrieved": st.column_config.NumberColumn("Retrieved", format="%d", width="small"),
                "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.3f", width="small"),
                **{c: st.column_config.NumberColumn(c, format="%.3f", width="small") for c in score_cols},
            },
        )

    html_block(
        '<div class="mr-chips" style="margin-top:0.4rem;">'
        + status_pill("Unanswerable · separate evaluation", "warn")
        + f'<span class="mr-section-hint">{len(unans)} question(s) — not scored as retrieval metrics</span></div>'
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
                    "Latency (ms)": to_float(q.get("latency_ms")),
                    "Note": ue.get("note"),
                }
            )
        st.dataframe(
            utable,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Question ID": st.column_config.TextColumn("Question ID", width="medium"),
                "Question": st.column_config.TextColumn("Question", width="large"),
                "Retrieved": st.column_config.NumberColumn("Retrieved", format="%d", width="small"),
                "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.3f", width="small"),
                "Note": st.column_config.TextColumn("Note", width="medium"),
            },
        )
    st.caption("Unanswerable questions are evaluated separately from retrieval metrics (no Recall/Precision/MRR/nDCG scored).")


def _downloads(report: dict[str, Any], rows: list[dict[str, Any]], sel_path: Path) -> None:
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

    d1, d2, d3 = st.columns([1, 1, 2], vertical_alignment="center")
    with d1:
        st.download_button(
            "Download JSON report",
            data=json_text,
            file_name=f"{report.get('run_id', 'benchmark')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download CSV summary",
            data=csv_text or "",
            file_name=f"{report.get('run_id', 'benchmark')}_summary.csv",
            mime="text/csv",
            disabled=not bool(csv_text),
            use_container_width=True,
        )
    with d3:
        html_block(
            meta_line(
                [
                    ("Report", sel_path.name),
                    ("CSV", Path(csv_path_str).name if csv_path_str else "n/a"),
                ]
            )
        )


def render() -> None:
    paths = load_app_paths()
    status = index_status(paths.index_path)

    # --- Configuration ---
    if is_read_only(paths):
        section_title("Configuration")
        html_block(
            '<div class="mr-card">'
            + kv_grid(
                [
                    ("Mode", "Public read-only demo"),
                    ("Corpus", corpus_label(paths)),
                    ("Strategies", _strategy_names(paths)),
                ]
            )
            + "</div>"
        )
        st.info(
            "Running benchmarks and generating reports are disabled in this public demo "
            "(both write files on the server). Run Measured RAG locally to benchmark."
        )
        if historical_reports_note(paths):
            st.caption(historical_reports_note(paths))
        return

    cfg_col, run_col = st.columns([1.5, 1], gap="medium")
    with cfg_col:
        with st.container(key="mr-card-config"):
            section_title("Configuration")
            html_block(
                kv_grid(
                    [
                        ("Eval config", paths.eval_config_path),
                        ("Dataset", paths.dataset_path or "—"),
                        ("Output directory", paths.report_dir),
                        ("K values", ", ".join(str(k) for k in (paths.k_values or [])) or "—"),
                        ("Strategies", _strategy_names(paths)),
                        ("Experiment ID", paths.experiment_id or "—"),
                    ],
                    code_keys=("Eval config", "Dataset", "Output directory"),
                )
            )
    with run_col:
        with st.container(key="mr-card-execution"):
            section_title("Execution")
            if not status.get("loadable"):
                html_block(status_pill("Index unavailable", "bad"))
                st.error(status.get("error") or "Index unavailable.")
            else:
                html_block(
                    chips(
                        [
                            status_pill("Index ready", "ok"),
                            chip(f"{status.get('chunk_count')} chunks", grey=True),
                            chip(f"{status.get('embedding_model_id')} · {status.get('embedding_dimension')}d", grey=True),
                        ]
                    )
                    + f'<div class="mr-chips" style="margin-top:0.4rem;">'
                    f'{chip(status.get("configured_path"), grey=True, title="Configured index")}</div>'
                )
            if status.get("is_temp_path"):
                st.warning(
                    "Configured index path is in a TEMP directory. Benchmarks use the configured index as-is and will fail clearly if unavailable; "
                    "no replacement index is created."
                )
            if st.button("Run Benchmark", type="primary", disabled=not status.get("loadable"), use_container_width=True):
                with st.spinner("Running benchmark on the actual local index…"):
                    report, err = _run_benchmark(paths)
                if err:
                    st.error(err)
                else:
                    st.success(f"Benchmark complete: {report.get('run_id')}")
                    st.session_state["bench_last_run_id"] = report.get("run_id")
                    st.rerun()
            st.caption(
                "Executes Dense, BM25 and Hybrid RRF via existing evaluation APIs. "
                "Writes JSON and CSV reports to the configured output directory. Runs only on explicit action."
            )

    # --- History ---
    report_paths = list_benchmark_reports(paths.report_dir)
    section_title("Experiment history", f"{len(report_paths)} report(s) available" if report_paths else "")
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

    sel_name = st.selectbox(
        "Select report",
        list(options.keys()),
        index=list(options.keys()).index(default_name),
    )

    sel_path = options[sel_name]
    report = load_benchmark_report(sel_path)
    if not report:
        st.error(f"Failed to load report: {sel_path}")
        return

    rows = _load_rows_for_report(report)
    ds = report.get("dataset") or {}
    html_block(
        meta_line(
            [
                ("Run", report.get("run_id")),
                ("Recorded", str(report.get("timestamp_utc", "") or "—")[:19].replace("T", " ")),
                ("Strategies", ", ".join(display_strategy(s.get("strategy", "")) for s in report.get("strategies", []))),
            ]
        )
        + '<div class="mr-chips" style="margin-top:0.45rem;">'
        + status_pill("Dataset: " + str(ds.get("dataset_id", "—")), "neutral")
        + f'<span class="mr-meta"><span>answerable <b>{esc(ds.get("answerable_count", "—"))}</b></span>'
        f'<span>unanswerable <b>{esc(ds.get("unanswerable_count", "—"))}</b></span>'
        "<span>retrieval metrics scored on answerable questions only; unanswerable tracked separately</span></span>"
        "</div>"
    )

    # --- Leaderboard at a chosen cutoff ---
    ks = k_values(rows)
    if ks:
        section_title("Leaderboard", "Per-strategy means at the selected cutoff")
        focus_k = st.radio(
            "Cutoff K",
            ks,
            index=ks.index(3) if 3 in ks else len(ks) - 1,
            horizontal=True,
            format_func=lambda k: f"K = {k}",
            key="bench_focus_k",
            label_visibility="collapsed",
        )
        best_name, best_val = best_strategy(rows, "ndcg_at_k_mean", k=focus_k)
        if best_name is not None and best_val is not None:
            html_block(
                '<div class="mr-chips">'
                + status_pill(f"Best @ K={focus_k}", "neutral")
                + f'<span class="mr-section-hint" style="color:var(--mr-muted);">{esc(display_strategy(best_name))} '
                f"leads on nDCG ({esc(fmt_metric(best_val))}) from actual report data</span></div>"
            )
        strategy_cards(rows, focus_k, best_name)

    # --- Comparisons ---
    section_title("Strategy comparison", "Recall@K, Precision@K, MRR, nDCG@K · answerable questions")
    metric_tabs(rows, height=300)

    section_title("Retrieval latency", "Mean, median and P95 per strategy · lower is better")
    if not latency_chart(rows, stats=True):
        st.info("No latency data available in this report.")

    section_title("Aggregate summary", "All cutoffs")
    if rows:
        summary_table(rows, latency_stats=True)

    # --- Per-question ---
    strategies = report.get("strategies", [])
    section_title("Per-question results")
    if strategies:
        tabs = st.tabs([f"{display_strategy(s.get('strategy'))} — per-question breakdown" for s in strategies])
        for tab, strat in zip(tabs, strategies, strict=True):
            with tab:
                _per_question_tables(strat)

    # --- Downloads ---
    section_title("Downloads")
    _downloads(report, rows, sel_path)
