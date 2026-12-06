"""Explore Reliability: the published NIST-only evaluation reports, explained and comparable.

Reports are loaded only through measured_rag.published_reports (hash-verified,
fail closed). This page never reads data/eval/runs/ and never recomputes a
metric: it shows recorded values, their sample sizes and their state
(measured, zero, not applicable, unavailable, missing).
"""

from __future__ import annotations

import csv
import io
from typing import Any

import streamlit as st

from app.ui import reliability_model as rm
from app.ui.theme import (
    STRATEGY_COLORS,
    esc,
    fmt_ms,
    grouped_metric_chart,
    html_block,
    section_title,
    status_pill,
)
from measured_rag.published_reports import (
    PublishedReports,
    PublishedReportsError,
    load_published_reports,
)

SECTIONS = ("Overview", "Strategy comparison", "Configurations", "Questions", "Methodology")
STATE_TONES = {rm.VALUE: "ok", rm.ZERO: "neutral", rm.NOT_APPLICABLE: "warn", rm.UNAVAILABLE: "warn",
               rm.MISSING: "bad"}


@st.cache_resource(show_spinner=False)
def _published() -> PublishedReports:
    # Shared, public, read-only data (no visitor state). Verified once per process.
    return load_published_reports()


def _table_height(n_rows: int) -> int:
    """Show every row without an inner scrollbar (Streamlit rows are 35 px plus the header)."""
    return 38 + 35 * max(1, n_rows)


def _note(title: str, body: str) -> None:
    html_block(f'<div class="mr-kpi-note" style="margin:0.35rem 0 0.55rem;">'
               f'<b style="color:var(--mr-text);font-weight:600;">{esc(title)}.</b> {esc(body)}</div>')


def _state_pill(state: str) -> str:
    return status_pill(rm.STATE_LABELS[state], STATE_TONES[state])


def _strategy_colors(strategies: tuple[str, ...]) -> list[str]:
    return [STRATEGY_COLORS[i % len(STRATEGY_COLORS)] for i, _ in enumerate(strategies)]


# --------------------------------------------------------------------------- overview


def _evidence_types(pub: PublishedReports, ev: rm.RetrievalEval) -> None:
    ablation = pub.reports["ablation"].data
    ab = rm.load_ablation(ablation, ev)
    n_cfg = len(ab.configs)
    rel = pub.reports["reliability_postfix"].data
    cards = [
        ("Retrieval evaluation", "Retrieval quality",
         f"Does each strategy rank the labelled relevant chunk in the top {ev.top_k}?",
         f"{len(ev.queries)} queries ({len(ev.answerable_queries)} with a relevant chunk) × "
         f"{len(ev.strategies)} strategies",
         f"The deployed NIST-only index (snapshot {ev.snapshot_id})."),
        ("Configuration ablation", "Sensitivity to configuration",
         "The same retrieval metrics for each chunking and embedding configuration.",
         f"{n_cfg} configurations × {len({r.get('query_id') for r in ablation})} queries × "
         f"{len({r.get('strategy') for r in ablation})} strategies = {len(ablation)} rows",
         "Separate indexes built from the same NIST source, not the deployed index. Relevance labels "
         "reuse the deployed index's chunk IDs, which name the same text only under the deployed "
         f"chunking ({_chunking_text(ab.deployed_chunking)}): relevance metrics are comparable for "
         f"{len(ab.valid_configs)} configurations, cost metrics for all."),
        ("Reliability tests", "Answer, citation and refusal behaviour",
         "Does the answer policy refuse, cite and preserve answers correctly?",
         f"{rm.case_count(rel)} cases × 2 runs",
         "Fixed excerpts stored in the evaluation dataset. These runs do not measure retrieval."),
    ]
    html_block(
        '<div class="mr-grid c3">'
        + "".join(
            '<div class="mr-card">'
            f'<div class="mr-label">{esc(kind)}</div>'
            f'<div class="mr-strat-name" style="margin:0.2rem 0 0.45rem;">{esc(title)}</div>'
            f'<div class="mr-kpi-note" style="margin-bottom:0.75rem;">{esc(question)}</div>'
            f'<div class="mr-label">Sample</div>'
            f'<div style="font-size:0.86rem;margin:0.15rem 0 0.6rem;">{esc(sample)}</div>'
            f'<div class="mr-label">Runs on</div>'
            f'<div style="font-size:0.86rem;margin-top:0.15rem;">{esc(index)}</div>'
            "</div>"
            for kind, title, question, sample, index in cards
        )
        + "</div>"
    )


def _state_legend() -> None:
    html_block(
        '<div class="mr-chips" style="margin:0.2rem 0 0.6rem;">'
        + "".join(f'<span title="{esc(rm.STATE_HELP[s])}">{_state_pill(s)}</span>' for s in rm.STATE_LABELS)
        + "</div>"
    )
    st.caption(" · ".join(f"**{rm.STATE_LABELS[s]}**: {rm.STATE_HELP[s]}" for s in rm.STATE_LABELS))


def _reliability_table(pub: PublishedReports) -> None:
    initial = pub.reports["reliability_initial"].data
    rerun = pub.reports["reliability_postfix"].data
    comparisons = rm.compare_reliability_runs(initial, rerun)
    only_changed = st.toggle("Show only metrics that changed between the two runs", key="er_rel_changed")
    rows: list[dict[str, Any]] = []
    for cmp in comparisons:
        if only_changed and not cmp.changed:
            continue
        for mi, mr in zip(cmp.initial, cmp.rerun, strict=True):
            rows.append({
                "Metric": cmp.spec.metric_id,
                "Measure": mr.label,
                "Initial": rm.fmt_value(mi.value, mi.state),
                "Initial n": rm.fmt_fraction(mi.numerator, mi.denominator),
                "Re-run": rm.fmt_value(mr.value, mr.state),
                "Re-run n": rm.fmt_fraction(mr.numerator, mr.denominator),
                "Re-run state": rm.STATE_LABELS[mr.state],
                "Better when": {"higher": "Higher", "lower": "Lower", "descriptive": "Descriptive"}[mr.direction],
                "Changed": "Yes" if cmp.changed else "",
            })
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=_table_height(len(rows)),
        column_config={
            "Metric": st.column_config.TextColumn(width=64),
            "Measure": st.column_config.TextColumn(width=300),
            "Initial": st.column_config.TextColumn(width=64),
            "Initial n": st.column_config.TextColumn(width=72, help="Numerator / applicable cases"),
            "Re-run": st.column_config.TextColumn(width=64),
            "Re-run n": st.column_config.TextColumn(width=72, help="Numerator / applicable cases"),
            "Re-run state": st.column_config.TextColumn(width=120),
            "Better when": st.column_config.TextColumn(width=96),
            "Changed": st.column_config.TextColumn(width=72),
        },
    )
    changed = [c for c in comparisons if c.changed]
    if changed:
        st.caption(
            "Changed between runs: " + ", ".join(c.spec.metric_id for c in changed) + ". In the initial run, "
            "the controlled citation cases recorded no claimed citations, so one case each was excluded from "
            "M8 and M9 and the sub-measures 8b and 9c had no applicable cases. All other metrics are identical."
        )
    st.caption(
        "Where a value is below 1.0 (for example M12 3/4), the published report does not identify which case "
        "missed: the per-case expected labels are in the evaluation dataset, which is not published. "
        + str((rerun.get("limitations") or {}).get("no_composite_score") or "")
    )
    with st.expander("What each metric checks"):
        for spec in rm.RELIABILITY_METRICS:
            klass = (rerun.get("metrics") or {}).get(spec.metric_id, {}).get("metric_class", "")
            tag = " · heuristic diagnostic" if klass == "heuristic_diagnostic" else ""
            st.markdown(f"**{spec.metric_id} · {spec.title}**{tag}  \n{spec.checks}")


def _provenance(pub: PublishedReports) -> None:
    rows = []
    sample = {
        "retrieval_eval": lambda d: f"{len(d.get('results') or [])} rows",
        "ablation": lambda d: f"{len(d)} rows",
        "reliability": lambda d: f"{rm.case_count(d)} cases",
    }
    for rep in pub.reports.values():
        rows.append({
            "Report": rep.label,
            "Kind": rep.kind.replace("_", " "),
            "Sample": sample[rep.kind](rep.data),
            "File": rep.path.rsplit("/", 1)[-1],
            "SHA-256": rep.sha256[:12] + "…",
            "Hash check": "Matched pin",
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Every file was checked against its pinned SHA-256 when loaded; the page shows nothing if any "
        "check fails. Values are copied from the original reports; only filesystem locations and machine "
        "details were removed."
    )
    trace = _traceability(pub)
    if trace:
        _note("Reliability excerpts (both runs)", trace.get("statement", ""))
    st.caption("Each report's disclosures, the metric definitions, the ablation label check and the fields "
               "removed from each report are in the Methodology section.")


def _traceability(pub: PublishedReports) -> dict[str, Any]:
    for name, entry in (pub.provenance.get("reports") or {}).items():
        if name.endswith("postfix.json") and entry.get("excerpt_traceability"):
            return entry["excerpt_traceability"]
    return {}


def _render_overview(pub: PublishedReports, ev: rm.RetrievalEval) -> None:
    section_title("What is measured", "Three kinds of evidence, never mixed")
    _evidence_types(pub, ev)
    section_title("Reliability test results", "Initial run (2026-11-27) and re-run (2026-11-28)")
    st.caption("Fixed dataset excerpts; answer, citation and refusal behaviour only. Not a retrieval measurement.")
    _state_legend()
    _reliability_table(pub)
    section_title("Provenance and limitations", "Report identity, sample size and index relationship")
    _provenance(pub)


# --------------------------------------------------------------------------- strategy comparison


def _render_strategies(ev: rm.RetrievalEval) -> None:
    n_ans = len(ev.answerable_queries)
    st.warning(
        f"{len(ev.queries)} labelled queries ({n_ans} with a relevant chunk), one run, top {ev.top_k}. "
        "Differences between strategies on a sample this small are not statistically established and are "
        "not a general performance guarantee."
    )
    names = {s: rm.strategy_label(s) for s in ev.strategies}
    c1, c2, c3 = st.columns([1.4, 1, 1])
    metric = c1.selectbox(
        "Metric", list(rm.RETRIEVAL_METRICS), format_func=lambda m: rm.RETRIEVAL_METRICS[m]["label"],
        key="er_metric",
    )
    a = c2.selectbox("Compare", list(ev.strategies), format_func=names.get, index=0, key="er_pair_a")
    b_options = [s for s in ev.strategies if s != a]
    b = c3.selectbox("with", b_options, format_func=names.get, index=len(b_options) - 1, key="er_pair_b")
    mlabel = rm.RETRIEVAL_METRICS[metric]["label"]
    st.caption(f"**{mlabel}**: {rm.RETRIEVAL_METRICS[metric]['meaning']}")
    for note in rm.metric_equivalences(ev):
        st.caption(note)

    section_title(f"{mlabel} by strategy", f"Mean over the {n_ans} queries with a relevant chunk")
    summary = rm.strategy_summary(ev, metric)
    st.dataframe(
        [{
            "Strategy": names[s.strategy],
            f"Mean {mlabel}": s.mean,
            "n": s.n,
            f"Relevant chunk in top {ev.top_k}": f"{s.found_in_top_k} of {s.answerable}",
            "Mean latency": fmt_ms(s.mean_latency_ms),
            "Latency n": s.latency_n,
        } for s in summary],
        hide_index=True,
        width="stretch",
        column_config={f"Mean {mlabel}": st.column_config.NumberColumn(format="%.3f")},
    )
    st.caption(
        "Latency is one measurement per query on one machine (all 6 queries), shown for context only."
    )

    section_title(f"{mlabel} per query", "Recorded values; each bar is one query and strategy")
    data = []
    for q in ev.answerable_queries:
        for s in ev.strategies:
            row = ev.row(q.query_id, s)
            v = row.metrics.get(metric) if row else None
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                data.append({"k": q.query_id, "strategy": names[s], "value": float(v)})
    order = [names[s] for s in ev.strategies]
    st.altair_chart(
        grouped_metric_chart(data, value_title=mlabel, colors=_strategy_colors(ev.strategies),
                             series_order=order, height=280).configure_legend(orient="bottom"),
        width="stretch",
    )

    section_title("Where the relevant chunk was ranked", f"Rank in the top {ev.top_k}, per query and strategy")
    table = []
    for r in rm.rank_matrix(ev):
        row = {"Query ID": r["query_id"], "Query": r["query"]}
        for s in ev.strategies:
            if not r["answerable"]:
                row[names[s]] = "no relevant chunk"
            else:
                row[names[s]] = f"#{r[s]}" if r[s] else f"not in top {ev.top_k}"
        table.append(row)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Query": st.column_config.TextColumn(width="large"),
                                **{names[s]: st.column_config.TextColumn(width=130) for s in ev.strategies}})
    noans = [q for q in ev.queries if not q.answerable]
    if noans:
        st.caption(
            f"{', '.join(q.query_id for q in noans)} has no relevant chunk in the corpus. The evaluation "
            "records Recall as null and the other metrics as 0.0 for it; those zeros do not measure "
            "retrieval quality, so this page leaves the query out of every mean and comparison. Retrieval "
            f"itself still returned {ev.top_k} chunks for it: the retriever has no notion of 'no answer'."
        )

    section_title(f"{names[a]} vs {names[b]}", f"{mlabel}, query by query")
    cmp = rm.compare_pair(ev, a, b, metric)
    parts = [f"{names[a]} higher on {cmp.a_better}", f"{names[b]} higher on {cmp.b_better}", f"tied on {cmp.tied}"]
    if cmp.not_comparable:
        parts.append(f"not comparable on {cmp.not_comparable}")
    st.markdown(f"Of {n_ans} queries with a relevant chunk: " + ", ".join(parts) + ".")
    outcome = {"a": names[a], "b": names[b], "tie": "Tie", "not comparable": "Not comparable"}
    st.dataframe(
        [{"Query ID": q["query_id"], "Query": q["query"], names[a]: q["a"], names[b]: q["b"],
          "Difference": q["diff"], "Higher": outcome[q["outcome"]]} for q in cmp.per_query],
        hide_index=True,
        width="stretch",
        column_config={
            "Query": st.column_config.TextColumn(width="large"),
            names[a]: st.column_config.NumberColumn(format="%.3f"),
            names[b]: st.column_config.NumberColumn(format="%.3f"),
            "Difference": st.column_config.NumberColumn(format="%+.3f"),
        },
    )


# --------------------------------------------------------------------------- configuration explorer


def _fmt_metric(value: float | None, metric: str) -> str:
    if value is None:
        return "—"
    unit = rm.ABLATION_METRICS[metric]["unit"]
    if unit == "ms":
        return fmt_ms(value)
    if unit == "bytes":
        return f"{value:,.0f} B"
    return f"{value:.3f}"


def _chunking_text(chunking: tuple[int, int, str] | None) -> str:
    if chunking is None:
        return "unknown"
    size, overlap, chunker = chunking
    return f"{chunker}, {size} characters, {overlap} overlap"


def _validity_notice(ab: rm.Ablation) -> None:
    valid = ab.valid_configs
    if ab.deployed_chunking is None:
        st.error(
            "No ablation configuration reproduces the published retrieval evaluation, so the deployed "
            "chunking cannot be identified from the published data. Relevance metrics are shown for no "
            "configuration; cost metrics remain available."
        )
        return
    st.warning(
        f"Relevance metrics (MRR, Hit rate, Recall, Precision) are comparable for only {len(valid)} of "
        f"{len(ab.configs)} configurations: {', '.join(c.experiment_id for c in valid)}. Every configuration "
        "was scored against the deployed index's chunk IDs, and those IDs name the same text only under the "
        f"deployed chunking ({_chunking_text(ab.deployed_chunking)}). In the other "
        f"{len(ab.configs) - len(valid)} configurations a labelled ID names different text or does not "
        "exist, so their relevance values are shown but flagged and are not compared. Cost metrics "
        "(latency, indexing time, index size) do not use labels and are valid for all configurations."
    )
    st.caption(
        f"How the deployed chunking was identified: {ab.reference_config} reproduces the published retrieval "
        "evaluation exactly (same retrieved chunks, labels and metric values for every query and strategy), "
        "so it uses the deployed chunking. Configurations with that chunking and a different embedding "
        "dimension chunk the source identically, so their labels name the same text."
    )


def _multiselect(container, label: str, options: list[Any], key: str, fmt=str) -> list[Any]:
    return container.multiselect(label, options, default=options, key=key, format_func=fmt)


def _render_configurations(ab: rm.Ablation) -> None:
    n_rows = len(ab.rows)
    st.info(
        f"{len(ab.configs)} configurations × {len(ab.query_ids)} queries × {len(ab.strategies)} strategies = "
        f"{n_rows} recorded rows, one run. Each configuration ran on its own index built from the same NIST "
        "source (each index records the same source content hash as the deployed index), not on the deployed "
        "index. Embeddings are hashing vectors of the stated dimension. Only measured configurations are "
        "shown; nothing is interpolated between them."
    )
    _validity_notice(ab)

    metrics = list(rm.ABLATION_METRICS)
    c1, c2, c3 = st.columns([1.3, 1, 1.2])
    metric = c1.selectbox("Metric", metrics, format_func=lambda m: rm.ABLATION_METRICS[m]["label"],
                          key="er_cfg_metric")
    spec = rm.ABLATION_METRICS[metric]
    names = {s: rm.strategy_label(s) for s in ab.strategies}
    strategy: str | None = None
    if spec["scope"] == rm.ROW_SCOPE:
        strategy = c2.selectbox("Strategy", list(ab.strategies), format_func=names.get, key="er_cfg_strategy")
    else:
        c2.caption("One value per configuration: the strategy does not apply.")
    valid_only = False
    if spec["kind"] == rm.QUALITY:
        valid_only = c3.toggle("Only configurations with comparable labels", key="er_cfg_valid_only")
    else:
        c3.caption("Cost metrics do not use relevance labels: every configuration is comparable.")
    st.caption(f"**{spec['label']}**: {spec['meaning']}")

    f1, f2, f3, f4 = st.columns(4)
    sizes = _multiselect(f1, "Chunk size", ab.values("chunk_size"), "er_cfg_size")
    overlaps = _multiselect(f2, "Overlap", ab.values("overlap"), "er_cfg_overlap")
    chunkers = _multiselect(f3, "Chunker", ab.values("chunker"), "er_cfg_chunker")
    dims = _multiselect(f4, "Embedding dimension", ab.values("embedding_dim"), "er_cfg_dim")
    configs = rm.filter_configs(ab, chunk_sizes=sizes, overlaps=overlaps, chunkers=chunkers, dims=dims,
                                labels_valid_only=valid_only and spec["kind"] == rm.QUALITY)

    scope = (f"{names[strategy]}, mean over the {len(ab.answerable_query_ids)} queries with a relevant chunk"
             if spec["kind"] == rm.QUALITY else
             f"{names[strategy]}, mean over all {len(ab.query_ids)} queries" if strategy else
             "one measurement per configuration")
    section_title(f"{spec['label']} by configuration", scope)
    rows_used = sum(len(ab.rows_for(c.experiment_id)) for c in configs)
    st.caption(f"Showing {len(configs)} of {len(ab.configs)} configurations ({rows_used} of {n_rows} rows), "
               "ordered by settings, not by value.")
    if not configs:
        st.info("No configuration matches these filters.")
    else:
        table = []
        for c in configs:
            s = rm.config_summary(ab, c, metric, strategy)
            row: dict[str, Any] = {
                "Configuration": c.experiment_id, "Chunk size": c.chunk_size, "Overlap": c.overlap,
                "Chunker": c.chunker, "Dim": c.embedding_dim,
            }
            if spec["kind"] == rm.QUALITY:
                row["Labels"] = "Comparable" if c.labels_valid else "Not comparable"
            row[spec["label"]] = _fmt_metric(s.mean, metric)
            row["n"] = s.n
            # A zero scored against labels that name other text is not a measured retrieval failure.
            row["State"] = rm.STATE_LABELS[s.state] if s.comparable else "Not comparable"
            if metric == "precision_at_k":
                row[f"Rows with < {ab.top_k} retrieved"] = s.short_retrievals
            table.append(row)
        st.dataframe(table, hide_index=True, width="stretch", height=min(_table_height(len(table)), 720),
                     column_config={"Configuration": st.column_config.TextColumn(width=270)})
        if spec["kind"] == rm.QUALITY:
            st.caption("Values flagged “Not comparable” are recorded values, shown unchanged; they score "
                       "retrieval against labels that name other text, so they do not measure retrieval "
                       "quality.")
        elif spec["unit"] == "ms":
            st.caption("Timings were measured once, on one machine, during one run; small differences are "
                       "within ordinary run-to-run variation and are not significant.")

    _render_config_comparison(ab, metric, strategy)
    _render_all_rows(ab)


ROWS_PAGE_SIZE = 50


@st.cache_data(show_spinner=False)
def _records_csv(records: tuple[tuple[tuple[str, Any], ...], ...]) -> bytes:
    buf = io.StringIO()
    if records:
        writer = csv.DictWriter(buf, fieldnames=[k for k, _ in records[0]])
        writer.writeheader()
        writer.writerows(dict(r) for r in records)
    return buf.getvalue().encode("utf-8")


def _render_all_rows(ab: rm.Ablation) -> None:
    """Every published ablation row: searchable, filterable, paginated, downloadable."""
    records = rm.ablation_records(ab)
    section_title(f"All {len(records)} ablation rows",
                  "One row per configuration × strategy × query, values exactly as published")
    c1, c2, c3 = st.columns([1.4, 1, 1])
    search = c1.text_input("Search", key="er_rows_search", placeholder="e.g. sentence, q-exact-001, dim128")
    strategies = c2.multiselect("Strategy", [rm.STRATEGY_NAMES.get(s, s) for s in ab.strategies],
                                key="er_rows_strategy")
    queries = c3.multiselect("Query", list(ab.query_ids), key="er_rows_query")
    comparable = st.toggle("Only rows whose relevance labels are comparable", key="er_rows_comparable")
    rows = rm.filter_records(records, search=search, strategies=strategies, queries=queries,
                             comparable_only=comparable)
    pages = max(1, -(-len(rows) // ROWS_PAGE_SIZE))
    page = int(st.number_input(f"Page (of {pages})", min_value=1, max_value=pages, value=1, step=1,
                               key=f"er_rows_page_{pages}")) if pages > 1 else 1
    start = (page - 1) * ROWS_PAGE_SIZE
    shown = rows[start:start + ROWS_PAGE_SIZE]
    if not rows:
        st.info(f"No rows match these filters (0 of {len(records)}).")
        return
    st.caption(f"{len(rows)} of {len(records)} rows match. Showing rows {start + 1}–{start + len(shown)}. "
               "Empty metric cells are values the report records as null (Recall@5 has no defined value "
               "for the query without a relevant chunk); they are not zeros. Rows whose labels are not "
               "comparable are shown unchanged but do not measure retrieval quality.")
    st.dataframe(shown, hide_index=True, use_container_width=True, height=_table_height(len(shown)))
    st.download_button(f"Download the {len(rows)} matching rows (CSV)",
                       _records_csv(tuple(tuple(r.items()) for r in rows)),
                       file_name="ablation_rows.csv", mime="text/csv", key="er_rows_csv")


def _render_config_comparison(ab: rm.Ablation, metric: str, strategy: str | None) -> None:
    spec = rm.ABLATION_METRICS[metric]
    names = {s: rm.strategy_label(s) for s in ab.strategies}
    section_title("Compare two configurations",
                  spec["label"] + (f", {names[strategy]}" if strategy else ""))
    ids = [c.experiment_id for c in ab.configs]
    valid = [c.experiment_id for c in ab.valid_configs]
    default_a = ids.index(valid[0]) if valid else 0
    default_b = ids.index(valid[1]) if len(valid) > 1 else min(1, len(ids) - 1)
    c1, c2 = st.columns(2)
    a_id = c1.selectbox("Configuration A", ids, index=default_a, key="er_cfg_a")
    b_id = c2.selectbox("Configuration B", ids, index=default_b, key="er_cfg_b")
    a, b = ab.config(a_id), ab.config(b_id)
    if a is None or b is None:
        return
    if a_id == b_id:
        st.info("Choose two different configurations.")
        return
    cmp = rm.compare_configs(ab, a, b, metric, strategy)
    st.caption("Settings that differ: " + (", ".join(cmp.differences) or "none"))
    if not cmp.comparable:
        st.info(cmp.reason + " Choose a cost metric, or two configurations whose labels are comparable.")
        return
    sa, sb = cmp.summary_a, cmp.summary_b
    assert sa is not None and sb is not None
    diff = sa.mean - sb.mean if sa.mean is not None and sb.mean is not None else None
    st.dataframe(
        [{"Configuration": c.experiment_id, "Settings": c.describe(), spec["label"]: _fmt_metric(s.mean, metric),
          "n": s.n} for c, s in ((a, sa), (b, sb))],
        hide_index=True, width="stretch",
    )
    if diff is not None:
        unit = spec["unit"]
        shown = (f"{diff:+,.0f} B" if unit == "bytes" else f"{diff:+.3f} ms" if unit == "ms" else f"{diff:+.3f}")
        st.markdown(f"Difference (A − B): **{shown}**.")
    if cmp.per_query:
        parts = [f"A higher on {cmp.a_higher}", f"B higher on {cmp.b_higher}", f"tied on {cmp.tied}"]
        if cmp.not_comparable:
            parts.append(f"not comparable on {cmp.not_comparable}")
        st.markdown(f"Of {len(cmp.per_query)} queries: " + ", ".join(parts) + ".")
        outcome = {"a": "A", "b": "B", "tie": "Tie", "not comparable": "Not comparable"}
        st.dataframe(
            [{"Query ID": q["query_id"], "A": _fmt_metric(q["a"], metric), "B": _fmt_metric(q["b"], metric),
              "Higher": outcome[q["outcome"]]} for q in cmp.per_query],
            hide_index=True, width="stretch",
        )
    st.caption("One run per configuration; no statistical significance is implied.")


# --------------------------------------------------------------------------- question investigation

RUNS = {"reliability_postfix": "Re-run (2026-11-28)", "reliability_initial": "Initial run (2026-11-27)"}


def _ids_text(ids: tuple[str, ...]) -> str:
    return ", ".join(ids) if ids else "none"


def _yes_no(v: bool | None) -> str:
    return "—" if v is None else ("Yes" if v else "No")


def _field_text(f: rm.Field, fmt=str) -> str:
    if f.state in (rm.VALUE, rm.ZERO):
        return fmt(f.value)
    return f"{rm.STATE_LABELS[f.state]} — {f.reason}" if f.reason else rm.STATE_LABELS[f.state]


def _text_block(text: str) -> None:
    html_block('<div class="mr-card" style="white-space:pre-wrap;font-size:0.86rem;line-height:1.55;'
               f'margin:0.2rem 0 0.6rem;">{esc(text)}</div>')


def _outcome_text(c: rm.CaseRun) -> str:
    if c.outcome == "refused":
        return f"Refused ({c.refusal_reason or 'reason not recorded'})"
    if c.outcome == "answered":
        return "Answered"
    return "Missing"


def _validation_text(c: rm.CaseRun) -> str:
    if c.invalid_citations:
        return f"{len(c.invalid_citations)} invalid"
    if c.missing_citations:
        return "No citations received"
    if c.duplicate_citations:
        return f"{len(c.duplicate_citations)} duplicate"
    return "All valid" if c.all_valid else "—"


def _render_questions(pub: PublishedReports) -> None:
    runs = {rid: rm.load_cases(pub.reports[rid].data) for rid in RUNS}
    initial, rerun = runs["reliability_initial"], runs["reliability_postfix"]
    ids = list(dict.fromkeys([*rerun, *initial]))
    changed = {cid for cid in ids if rm.case_differences(initial.get(cid), rerun.get(cid))}
    st.info(
        f"{len(ids)} reliability cases, each run twice with the same settings. Every case is answered from "
        "fixed evidence excerpts stored in the evaluation dataset (retrieved_snapshot mode): nothing is "
        "retrieved, so these cases test answer, citation and refusal behaviour, not retrieval. Each case's "
        "expected outcome is in the evaluation dataset, which is not published, so this page shows what "
        "happened, not whether it was the intended result."
    )

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    run_id = c1.radio("Run", list(RUNS), format_func=RUNS.get, key="er_case_run", horizontal=True)
    outcome = c2.radio("Outcome", ["all", "answered", "refused"], key="er_case_outcome", horizontal=True,
                       format_func={"all": "All", "answered": "Answered", "refused": "Refused"}.get)
    only_changed = c3.toggle(f"Only cases that differ between runs ({len(changed)})", key="er_case_changed")
    cases = runs[run_id]
    shown = rm.filter_cases(cases, outcomes=None if outcome == "all" else [outcome],
                            changed=changed if only_changed else None)

    section_title("Cases", f"{RUNS[run_id]} · {len(shown)} of {len(cases)} shown")
    if not shown:
        st.info("No case matches these filters.")
        return
    st.dataframe(
        [{"Case": c.case_id, "Question": c.question or "—", "Excerpts": len(c.excerpts),
          "Outcome": _outcome_text(c), "Final citations": len(c.final_citations),
          "Citation check": _validation_text(c), "Grounded (heuristic)": _yes_no(c.grounded),
          "Differs between runs": "Yes" if c.case_id in changed else ""} for c in shown],
        hide_index=True, width="stretch", height=_table_height(len(shown)),
        column_config={"Case": st.column_config.TextColumn(width=170),
                       "Question": st.column_config.TextColumn(width="large")},
    )

    case_id = st.selectbox("Investigate a case", [c.case_id for c in shown], key="er_case",
                           format_func=lambda cid: f"{cid} · {cases[cid].question or ''}")
    _render_case(cases[case_id], initial.get(case_id), rerun.get(case_id))


def _render_case(c: rm.CaseRun, initial: rm.CaseRun | None, rerun: rm.CaseRun | None) -> None:
    section_title(c.case_id, f"Execution mode: {c.execution_mode or 'not recorded'}")
    _text_block(f"Question: {c.question or '(not recorded)'}")

    section_title("Evidence supplied", f"{len(c.excerpts)} fixed dataset excerpt(s)")
    if not c.excerpts:
        st.info("No evidence excerpt was supplied for this case: the answer policy received no evidence.")
    for e in c.excerpts:
        st.markdown(f"**Excerpt {e.position}** · cites `{e.chunk_id or 'no chunk ID'}`")
        _text_block(e.text if e.text is not None else "(excerpt text not recorded)")
        st.dataframe(
            [{"Field": "Retrieval rank", "Value": _field_text(e.rank)},
             {"Field": "Retrieval score", "Value": _field_text(e.score)},
             {"Field": "Document ID, metadata, provenance", "Value": _field_text(e.source_metadata)},
             {"Field": "Traceability of this excerpt",
              "Value": "Unavailable — only aggregate traceability counts are published (see Overview)."}],
            hide_index=True, width="stretch",
            column_config={"Field": st.column_config.TextColumn(width=260)},
        )
    if c.excerpts:
        st.caption("The cited chunk ID names a chunk of the deployed index. Sentence-level traceability "
                   "means every sentence of the excerpt occurs in the NIST source text; it does not mean "
                   "the excerpt was retrieved, or that it is a verbatim passage of that chunk.")

    section_title("Answer", f"Policy mode: {c.answer_mode or 'not recorded'}")
    st.markdown(f"Outcome: **{_outcome_text(c)}**"
                + (f" · enforced: {', '.join(c.enforcement)}" if c.enforcement else ""))
    _text_block(c.answer_text if c.answer_text is not None else "(answer text not recorded)")
    if c.snapshot_mode and c.answer_text and "retrieved evidence" in c.answer_text:
        st.caption("The answer text's fixed wording says “retrieved evidence”; in this run "
                   + ("the evidence was the fixed dataset excerpts above, not retrieved passages."
                      if c.excerpts else "no evidence was supplied and nothing was retrieved."))

    section_title("Citations and validation", "Recorded by the citation validator and heuristics")
    st.dataframe(
        [{"Check": k, "Recorded": v} for k, v in (
            ("Claimed by the generator (raw output)",
             _ids_text(c.claimed_by_generator) if c.claimed_by_generator is not None else
             "Not recorded separately — only the controlled citation cases record a raw claim list"),
            ("Received by citation validation", _ids_text(c.received_by_validation)),
            ("Valid", _ids_text(c.valid_citations)),
            ("Invalid (not in the evidence)", _ids_text(c.invalid_citations)),
            ("Duplicates", _ids_text(c.duplicate_citations)),
            ("Citations missing", _yes_no(c.missing_citations)),
            ("All citations valid", _yes_no(c.all_valid)),
            ("Final citations", _ids_text(c.final_citations)),
            ("Grounded (lexical heuristic)", f"{_yes_no(c.grounded)} · {c.grounding_reason or '—'}"),
            ("Relevant (lexical heuristic)", f"{_yes_no(c.relevant)} · {c.relevance_reason or '—'}"),
            ("Question terms / matched", f"{_ids_text(c.question_terms)} / {_ids_text(c.matched_terms)}"),
        )],
        hide_index=True, width="stretch", height=_table_height(11),
        column_config={"Check": st.column_config.TextColumn(width=280)},
    )
    for lim in dict.fromkeys(x for x in (c.grounding_limitations, c.relevance_limitations) if x):
        st.caption(lim)

    section_title("Measurements", "Recorded per case")
    st.dataframe(
        [{"Measurement": "Evidence excerpts supplied", "Value": _field_text(c.excerpts_supplied)},
         {"Measurement": "End-to-end latency", "Value": _field_text(c.end_to_end_latency_ms, fmt_ms)},
         {"Measurement": "Retrieval latency", "Value": _field_text(c.retrieval_latency_ms, fmt_ms)},
         {"Measurement": "Configured top-k", "Value": _field_text(c.top_k)
          + (" (configured; no retrieval ran)" if c.snapshot_mode else "")}],
        hide_index=True, width="stretch",
        column_config={"Measurement": st.column_config.TextColumn(width=260)},
    )

    diffs = rm.case_differences(initial, rerun)
    section_title("Initial run vs re-run", "Recorded decision fields; timings excluded")
    if not diffs:
        st.caption("Identical in both runs apart from timings.")
        return
    def fmt(v: Any) -> str:
        if isinstance(v, tuple):
            return _ids_text(v)
        return _yes_no(v) if isinstance(v, bool) or v is None else str(v)

    st.dataframe([{"Field": k, "Initial run": fmt(a), "Re-run": fmt(b)} for k, a, b in diffs],
                 hide_index=True, width="stretch", height=_table_height(len(diffs)))


# --------------------------------------------------------------------------- methodology and provenance

TRACE_LABELS = {
    "excerpts": "Excerpts checked",
    "every_sentence_found_in_pinned_source": "Every sentence found in the NIST source text",
    "verbatim_substring_of_cited_chunk": "Verbatim part of the cited chunk",
    "substring_of_cited_chunk_after_markup_normalization": "Part of the cited chunk once markup is ignored",
    "contiguous_in_pinned_source_but_not_within_cited_chunk": "Contiguous in the source, outside the cited chunk",
    "combines_sentences_from_non_contiguous_source_locations": "Combines sentences from separate source places",
    "not_traceable_to_pinned_source": "Not traceable to the source",
    "cited_chunk_id_not_in_pinned_index": "Cited chunk ID not in the deployed index",
}


def _wrapped_table(rows: list[dict[str, Any]]) -> None:
    """A static table whose cells wrap, for long explanatory text."""
    st.table(rows, hide_index=True)


def _render_methodology(pub: PublishedReports, ev: rm.RetrievalEval) -> None:
    ab = rm.load_ablation(pub.reports["ablation"].data, ev)
    rerun = pub.reports["reliability_postfix"].data
    cases = rm.load_cases(rerun)

    section_title("Three kinds of evidence", "Reported separately; no number combines them")
    rows = rm.evidence_comparison(ev, ab, cases, rerun)
    _wrapped_table(rows)
    st.caption("No composite score is computed, and no metric from one kind of evidence is used to adjust "
               "another.")

    section_title("Retrieval metrics", f"As recorded by the evaluation scripts, top {ev.top_k}")
    _wrapped_table(
        [{"Metric": spec["label"], "Definition": rm.ABLATION_METRICS[mid]["meaning"],
          "Query with no relevant chunk": "Recorded as null" if mid == "recall_at_k" else "Recorded as 0.0"}
         for mid, spec in rm.RETRIEVAL_METRICS.items()],
    )
    st.caption("This page leaves the query with no relevant chunk out of every relevance mean and comparison, "
               "because its recorded values do not measure retrieval quality. Means are of recorded per-query "
               "values; no metric is recomputed.")

    section_title("Configuration ablation", "How the 972 rows can and cannot be compared")
    short = sum(1 for r in ab.rows if r.answerable and len(r.retrieved_ids) < ab.top_k)
    st.markdown(
        f"- **Grid:** chunk size {', '.join(map(str, ab.values('chunk_size')))} × overlap "
        f"{', '.join(map(str, ab.values('overlap')))} × chunker {', '.join(ab.values('chunker'))} × hashing-"
        f"embedding dimension {', '.join(map(str, ab.values('embedding_dim')))} = {len(ab.configs)} "
        "configurations, each with its own index built from the same NIST source.\n"
        "- **Relevance labels:** every configuration reuses the deployed index's chunk IDs as labels. "
        f"{ab.reference_config or 'No configuration'} reproduces the published retrieval evaluation exactly, "
        f"which identifies the deployed chunking ({_chunking_text(ab.deployed_chunking)}). Relevance metrics "
        f"are compared only for the {len(ab.valid_configs)} configurations with that chunking.\n"
        "- **Cost metrics:** latency, indexing time and index size do not use labels and are compared "
        "for every configuration. Each was measured once, on one machine.\n"
        f"- **Precision:** {short} rows for queries with a relevant chunk retrieved fewer than "
        f"{ab.top_k} chunks, so Precision there is divided by the number retrieved, not by {ab.top_k}.\n"
        "- **No interpolation:** only measured configurations are shown."
    )

    section_title("Reliability tests", "Answer, citation and refusal behaviour")
    ds = rerun.get("dataset") or {}
    cfg = rerun.get("config") or {}
    fsha = (ds.get("file_sha256") or {})
    st.markdown(
        f"- **Dataset:** {ds.get('dataset_id', '—')} version {ds.get('version', '—')}, "
        f"{ds.get('case_count', '—')} cases. Content fingerprint `{str(ds.get('content_fingerprint', '—'))[:16]}…`; "
        f"the dataset file's hash check was recorded as “{fsha.get('status', 'not recorded')}”. "
        "The dataset itself, including each case's expected outcome, is not published.\n"
        f"- **Execution mode:** {cfg.get('execution_mode', '—')}. Each case's evidence is a fixed set of "
        "excerpts stored in the dataset; the configured strategy "
        f"({cfg.get('strategy', '—')}, top {cfg.get('top_k', '—')}) is recorded but no retrieval runs.\n"
        "- **Answers:** extractive, selected from the supplied excerpts by the answer policy; no LLM "
        f"generator was configured (generator provider: {cfg.get('generator_provider') or 'none'}).\n"
        "- **Two runs:** the initial run and a re-run with the same cases, settings and excerpts. Only M8 "
        "and M9 differ (see Overview); timings differ."
    )
    classes = {mid: (m or {}).get("metric_class", "—") for mid, m in (rerun.get("metrics") or {}).items()}
    st.dataframe(
        [{"Metric": s.metric_id, "Name": s.title,
          "Class": {"deterministic_policy": "Deterministic policy check",
                    "heuristic_diagnostic": "Heuristic diagnostic"}.get(classes.get(s.metric_id), "—")}
         for s in rm.RELIABILITY_METRICS],
        hide_index=True, width="stretch", height=_table_height(len(rm.RELIABILITY_METRICS)),
    )
    for text in (rerun.get("limitations") or {}).values():
        st.caption(str(text))

    trace = _traceability(pub)
    section_title("Excerpt traceability", "Checked against the NIST source text in the deployed index")
    counts = trace.get("counts") or {}
    if counts:
        st.dataframe([{"Check": TRACE_LABELS.get(k, k), "Excerpts": v} for k, v in counts.items()],
                     hide_index=True, width="stretch", height=_table_height(len(counts)),
                     column_config={"Check": st.column_config.TextColumn(width="large")})
        st.caption(trace.get("statement", ""))
    else:
        st.info("Excerpt traceability is not recorded in the published provenance.")
    st.warning("Sentence-level traceability means each sentence of an excerpt occurs in the NIST source text. "
               "It does not mean the excerpt was retrieved, that it is a verbatim passage, or that the cited "
               "chunk contains it: in these runs no excerpt was retrieved. The classification of individual "
               "excerpts is not published.")

    section_title("Provenance", "Published copies, their originals and what was removed")
    pin = pub.provenance.get("pinned_index") or {}
    _wrapped_table(
        [{"Report": rep.label, "Published SHA-256": rep.sha256[:16] + "…", "Hash check": "Matched pin",
          "Original SHA-256": str((rep.source or {}).get("original_sha256", "—"))[:16] + "…",
          "Removed in publishing": "; ".join(rep.sanitization) if rep.sanitization else "Nothing"}
         for rep in pub.reports.values()],
    )
    st.caption(
        f"Approved source: {pub.provenance.get('approved_source_id', '—')}. Deployed index SHA-256 "
        f"{str(pin.get('sha256', '—'))[:16]}…. Measured values were copied unchanged; the original reports "
        "stay local and are not served by this page."
    )
    with st.expander("Report disclosures (as approved)", expanded=True):
        for rep in pub.reports.values():
            _note(rep.label, rep.note)

    section_title("Not published", "So not shown anywhere on this page")
    st.markdown(
        "- The evaluation datasets, including each reliability case's expected outcome.\n"
        "- The ablation indexes and their chunk text.\n"
        "- Per-excerpt traceability classifications (only the counts above).\n"
        "- Document ID, metadata and provenance for reliability excerpts (not recorded).\n"
        "- Any report that includes non-NIST sources."
    )


# --------------------------------------------------------------------------- page


def render() -> None:
    try:
        pub = _published()
    except PublishedReportsError as exc:
        st.error(f"The published evaluation reports failed verification, so nothing is shown: {exc}")
        return
    ev = rm.load_retrieval_eval(pub.reports["retrieval_eval"].data)
    section = st.radio("Section", SECTIONS, horizontal=True, key="er_section", label_visibility="collapsed")
    if section == "Overview":
        _render_overview(pub, ev)
    elif section == "Strategy comparison":
        _render_strategies(ev)
    elif section == "Configurations":
        _render_configurations(rm.load_ablation(pub.reports["ablation"].data, ev))
    elif section == "Questions":
        _render_questions(pub)
    else:
        _render_methodology(pub, ev)
