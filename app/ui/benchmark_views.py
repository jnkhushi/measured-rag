"""Benchmark result views shared by the Dashboard and Benchmark Lab.

Presentation only: values come straight from benchmark report rows (CSV summary
or the report's aggregates). Nothing here computes or changes a metric.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import streamlit as st

from app.ui.data import display_strategy
from app.ui.theme import (
    LATENCY_COLORS,
    STRATEGY_COLORS,
    esc,
    fmt_metric,
    fmt_ms,
    grouped_metric_chart,
    horizontal_bar_chart,
    html_block,
    metric_bars,
    status_pill,
    to_float,
)

METRICS: tuple[tuple[str, str], ...] = (
    ("ndcg_at_k_mean", "nDCG@K"),
    ("recall_at_k_mean", "Recall@K"),
    ("mrr_mean", "MRR"),
    ("precision_at_k_mean", "Precision@K"),
)


def row_k(row: dict[str, Any]) -> int | None:
    try:
        return int(float(row.get("k")))
    except (TypeError, ValueError):
        return None


def k_values(rows: Sequence[dict[str, Any]]) -> list[int]:
    return sorted({k for k in (row_k(r) for r in rows) if k is not None})


def strategy_order(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Display names in report order (stable colours across every view)."""
    seen: list[str] = []
    for r in rows:
        name = display_strategy(r.get("strategy"))
        if name not in seen:
            seen.append(name)
    return seen


def strategy_color(name: str, order: Sequence[str]) -> str:
    idx = list(order).index(name) if name in order else 0
    return STRATEGY_COLORS[idx % len(STRATEGY_COLORS)]


def strategy_cards(rows: Sequence[dict[str, Any]], k: int, best_name: str | None) -> None:
    """One card per strategy at cutoff K: nDCG headline plus all four metrics as bars."""
    order = strategy_order(rows)
    focus = [r for r in rows if row_k(r) == k]
    cards = []
    for r in focus:
        name = display_strategy(r.get("strategy"))
        color = strategy_color(name, order)
        is_best = str(r.get("strategy")) == str(best_name)
        lead = status_pill("Leading", "neutral") if is_best else ""
        bars = metric_bars(
            [
                ("nDCG@K", to_float(r.get("ndcg_at_k_mean"))),
                ("Recall@K", to_float(r.get("recall_at_k_mean"))),
                ("MRR", to_float(r.get("mrr_mean"))),
                ("Precision@K", to_float(r.get("precision_at_k_mean"))),
            ],
            color,
        )
        lat = r.get("latency_ms_mean")
        cards.append(
            f'<div class="mr-card{" accent" if is_best else ""}">'
            f'<div class="mr-strat-head"><div class="mr-strat-name">'
            f'<span class="mr-dot" style="background:{esc(color)}"></span>{esc(name)}</div>{lead}</div>'
            f'<div class="mr-strat-big">{esc(fmt_metric(r.get("ndcg_at_k_mean")))}<small>nDCG@{k}</small></div>'
            f"{bars}"
            f'<div class="mr-kpi-note" style="margin-top:0.8rem;">Mean retrieval latency '
            f'<b style="color:var(--mr-text);font-weight:550;">{esc(fmt_ms(lat))}</b></div>'
            "</div>"
        )
    if cards:
        html_block(f'<div class="mr-grid c{min(3, len(cards))}">' + "".join(cards) + "</div>")


def metric_series(rows: Sequence[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    data = []
    for r in rows:
        val, k = to_float(r.get(metric)), row_k(r)
        if val is None or k is None:
            continue
        data.append({"strategy": display_strategy(r.get("strategy")), "k": f"K = {k}", "value": val})
    return data


def metric_tabs(rows: Sequence[dict[str, Any]], *, height: int = 300) -> None:
    """All four retrieval metrics, one full-width grouped chart per tab."""
    order = strategy_order(rows)
    colors = [strategy_color(n, order) for n in order]
    available = [(m, t) for m, t in METRICS if metric_series(rows, m)]
    if not available:
        st.info("No retrieval metrics available in this report.")
        return
    tabs = st.tabs([t for _, t in available])
    for tab, (metric, title) in zip(tabs, available, strict=True):
        with tab:
            st.altair_chart(
                grouped_metric_chart(
                    metric_series(rows, metric), value_title=title, colors=colors, height=height, series_order=order
                ),
                use_container_width=True,
            )


def latency_series(rows: Sequence[dict[str, Any]], *, stats: bool) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    seen: set[str] = set()
    fields = (
        [("latency_ms_mean", "Mean"), ("latency_ms_median", "Median"), ("latency_ms_p95", "P95")]
        if stats
        else [("latency_ms_mean", "Mean")]
    )
    for r in rows:
        name = display_strategy(r.get("strategy"))
        if name in seen:
            continue
        seen.add(name)
        for field, label in fields:
            val = to_float(r.get(field))
            if val is not None:
                data.append({"strategy": name, "stat": label, "value": val})
    return data


def latency_chart(rows: Sequence[dict[str, Any]], *, stats: bool) -> bool:
    data = latency_series(rows, stats=stats)
    if not data:
        return False
    grouped = stats and len({d["stat"] for d in data}) > 1
    order = strategy_order(rows)
    chart = horizontal_bar_chart(
        data,
        value_title="Latency (ms)",
        color_field="stat" if grouped else "strategy",
        colors=LATENCY_COLORS if grouped else [strategy_color(n, order) for n in order],
        value_format=".3f",
        series_order=[s for s in ("Mean", "Median", "P95") if any(d["stat"] == s for d in data)] if grouped else order,
        category_order=order,
    )
    st.altair_chart(chart, use_container_width=True)
    return True


def summary_table(rows: Sequence[dict[str, Any]], *, latency_stats: bool, k: int | None = None) -> None:
    """Numeric summary with fixed formatting; sortable, compact columns."""
    table = []
    for r in rows:
        if k is not None and row_k(r) != k:
            continue
        row: dict[str, Any] = {
            "Strategy": display_strategy(r.get("strategy")),
            "K": row_k(r),
            "nDCG@K": to_float(r.get("ndcg_at_k_mean")),
            "Recall@K": to_float(r.get("recall_at_k_mean")),
            "MRR": to_float(r.get("mrr_mean")),
            "Precision@K": to_float(r.get("precision_at_k_mean")),
            "Latency mean": to_float(r.get("latency_ms_mean")),
        }
        if latency_stats:
            row["Latency median"] = to_float(r.get("latency_ms_median"))
            row["Latency p95"] = to_float(r.get("latency_ms_p95"))
        row["Answerable"] = r.get("answerable_questions")
        row["Unanswerable"] = r.get("unanswerable_questions")
        table.append(row)
    if not table:
        return
    score = {
        name: st.column_config.ProgressColumn(name, format="%.3f", min_value=0.0, max_value=1.0, width="small")
        for name in ("nDCG@K", "Recall@K", "MRR", "Precision@K")
    }
    ms = {
        name: st.column_config.NumberColumn(short, format="%.3f", width="small", help=f"{name} (ms)")
        for name, short in (("Latency mean", "Mean ms"), ("Latency median", "Median ms"), ("Latency p95", "P95 ms"))
    }
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Strategy": st.column_config.TextColumn("Strategy", width="small"),
            "K": st.column_config.NumberColumn("K", format="%d", width=60),
            "Answerable": st.column_config.NumberColumn("Answerable", format="%d", width="small"),
            "Unanswerable": st.column_config.NumberColumn("Unanswerable", format="%d", width="small"),
            **score,
            **ms,
        },
    )
