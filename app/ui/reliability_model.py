"""View models for Explore Reliability (pure Python, no Streamlit).

Every number shown comes from a published report loaded through
``measured_rag.published_reports``. Functions here only select, group and
average recorded per-row values for display; none recomputes a metric from
retrieved IDs or changes a recorded value.

Value states (shown with every number):

* ``value``          a recorded, applicable, non-zero number;
* ``zero``           a recorded 0 for which there were applicable cases;
* ``not_applicable`` the measure does not apply (no applicable cases, or a
                     retrieval query that has no relevant chunk);
* ``unavailable``    the published data does not contain this measurement;
* ``missing``        a field the report should contain is absent or malformed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

VALUE, ZERO, NOT_APPLICABLE, UNAVAILABLE, MISSING = "value", "zero", "not_applicable", "unavailable", "missing"
STATE_LABELS = {
    VALUE: "Measured",
    ZERO: "Zero (measured)",
    NOT_APPLICABLE: "Not applicable",
    UNAVAILABLE: "Unavailable",
    MISSING: "Missing",
}
STATE_HELP = {
    VALUE: "A recorded value with applicable cases.",
    ZERO: "A recorded zero: there were applicable cases and the measured result was 0.",
    NOT_APPLICABLE: "No applicable cases, so there is no value. This is not a zero.",
    UNAVAILABLE: "The published reports do not contain this measurement.",
    MISSING: "A field the report should contain is absent or malformed.",
}

STRATEGY_ORDER = ("dense", "bm25", "hybrid")
STRATEGY_NAMES = {"dense": "Dense", "bm25": "BM25", "hybrid": "Hybrid RRF"}

# Retrieval metrics as recorded by scripts/retrieval_eval.py (top-k = 5).
RETRIEVAL_METRICS: dict[str, dict[str, str]] = {
    "mrr": {
        "label": "MRR",
        "meaning": "1 / rank of the first relevant chunk in the top 5 (0 if it is not retrieved).",
    },
    "hit_rate_at_k": {
        "label": "Hit rate@5",
        "meaning": "1 if any relevant chunk is in the top 5, otherwise 0.",
    },
    "recall_at_k": {
        "label": "Recall@5",
        "meaning": "Share of the query's relevant chunks found in the top 5.",
    },
    "precision_at_k": {
        "label": "Precision@5",
        "meaning": "Share of the retrieved chunks (here always 5) that are relevant.",
    },
}


def value_state(value: Any, *, applicable: bool = True) -> str:
    """Classify one recorded value (see module docstring)."""
    if not applicable:
        return NOT_APPLICABLE
    if value is None:
        return MISSING
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return MISSING
    return ZERO if value == 0 else VALUE


# --------------------------------------------------------------------------- retrieval evaluation


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    text: str
    relevant_ids: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_ids)


@dataclass(frozen=True)
class RetrievalRow:
    query_id: str
    strategy: str
    retrieved_ids: tuple[str, ...]
    relevant_ids: tuple[str, ...]
    latency_ms: float | None
    metrics: Mapping[str, Any]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_ids)

    @property
    def relevant_rank(self) -> int | None:
        """1-based rank of the first relevant chunk in the recorded retrieved list, or None."""
        for i, cid in enumerate(self.retrieved_ids, start=1):
            if cid in self.relevant_ids:
                return i
        return None


@dataclass(frozen=True)
class RetrievalEval:
    snapshot_id: str
    top_k: int
    rows: tuple[RetrievalRow, ...]
    queries: tuple[RetrievalQuery, ...]
    strategies: tuple[str, ...]

    @property
    def answerable_queries(self) -> tuple[RetrievalQuery, ...]:
        return tuple(q for q in self.queries if q.answerable)

    @property
    def single_relevant_label(self) -> bool:
        """True when every answerable query has exactly one relevant chunk."""
        return all(len(q.relevant_ids) == 1 for q in self.answerable_queries)

    def row(self, query_id: str, strategy: str) -> RetrievalRow | None:
        return next((r for r in self.rows if r.query_id == query_id and r.strategy == strategy), None)


def load_retrieval_eval(data: Mapping[str, Any]) -> RetrievalEval:
    rows: list[RetrievalRow] = []
    queries: dict[str, RetrievalQuery] = {}
    for r in data.get("results") or []:
        rel = tuple(str(x) for x in r.get("relevant_ids") or [])
        lat = r.get("latency_ms")
        rows.append(RetrievalRow(
            query_id=str(r.get("query_id")),
            strategy=str(r.get("strategy")),
            retrieved_ids=tuple(str(x) for x in r.get("retrieved_ids") or []),
            relevant_ids=rel,
            latency_ms=float(lat) if isinstance(lat, (int, float)) and not isinstance(lat, bool) else None,
            metrics=dict(r.get("metrics") or {}),
        ))
        queries.setdefault(str(r.get("query_id")), RetrievalQuery(str(r.get("query_id")), str(r.get("query")), rel))
    present = {r.strategy for r in rows}
    strategies = tuple(s for s in STRATEGY_ORDER if s in present) + tuple(sorted(present - set(STRATEGY_ORDER)))
    return RetrievalEval(
        snapshot_id=str(data.get("snapshot_id")),
        top_k=int(data.get("top_k") or 0),
        rows=tuple(rows),
        queries=tuple(queries.values()),
        strategies=strategies,
    )


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    metric: str
    mean: float | None
    n: int  # answerable queries with a recorded value
    found_in_top_k: int
    answerable: int
    mean_latency_ms: float | None
    latency_n: int
    missing: int  # answerable rows without a usable recorded value


def strategy_summary(ev: RetrievalEval, metric: str) -> list[StrategySummary]:
    """Mean of recorded per-query values over answerable queries only.

    A query without relevant chunks has no meaningful retrieval-quality value
    (the evaluation script records Recall as null and the others as 0.0), so it
    is left out of every mean and reported separately.
    """
    out = []
    for s in ev.strategies:
        rows = [r for r in ev.rows if r.strategy == s]
        ans = [r for r in rows if r.answerable]
        vals = [r.metrics.get(metric) for r in ans]
        nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        lats = [r.latency_ms for r in rows if r.latency_ms is not None]
        out.append(StrategySummary(
            strategy=s,
            metric=metric,
            mean=mean(nums) if nums else None,
            n=len(nums),
            found_in_top_k=sum(1 for r in ans if r.relevant_rank is not None),
            answerable=len(ans),
            mean_latency_ms=mean(lats) if lats else None,
            latency_n=len(lats),
            missing=len(ans) - len(nums),
        ))
    return out


def rank_matrix(ev: RetrievalEval) -> list[dict[str, Any]]:
    """Per query: rank of the first relevant chunk for each strategy (None = not in top k)."""
    out = []
    for q in ev.queries:
        row: dict[str, Any] = {"query_id": q.query_id, "query": q.text, "answerable": q.answerable}
        for s in ev.strategies:
            r = ev.row(q.query_id, s)
            row[s] = r.relevant_rank if (r is not None and q.answerable) else None
        out.append(row)
    return out


@dataclass(frozen=True)
class PairComparison:
    a: str
    b: str
    metric: str
    per_query: tuple[dict[str, Any], ...]
    a_better: int
    b_better: int
    tied: int
    not_comparable: int


def compare_pair(ev: RetrievalEval, a: str, b: str, metric: str) -> PairComparison:
    """Per-query recorded values of two strategies; counts which is higher on each answerable query."""
    per_query = []
    a_better = b_better = tied = not_comparable = 0
    for q in ev.answerable_queries:
        ra, rb = ev.row(q.query_id, a), ev.row(q.query_id, b)
        va = ra.metrics.get(metric) if ra else None
        vb = rb.metrics.get(metric) if rb else None
        ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
        if not ok:
            outcome = "not comparable"
            not_comparable += 1
        elif va > vb:
            outcome, a_better = "a", a_better + 1
        elif vb > va:
            outcome, b_better = "b", b_better + 1
        else:
            outcome, tied = "tie", tied + 1
        per_query.append({"query_id": q.query_id, "query": q.text, "a": va, "b": vb,
                          "diff": (va - vb) if ok else None, "outcome": outcome})
    return PairComparison(a, b, metric, tuple(per_query), a_better, b_better, tied, not_comparable)


def metric_equivalences(ev: RetrievalEval) -> list[str]:
    """Plain statements about metrics that carry the same information in this dataset."""
    if not ev.answerable_queries or not ev.single_relevant_label:
        return []
    same = all(
        r.metrics.get("recall_at_k") == r.metrics.get("hit_rate_at_k") for r in ev.rows if r.answerable
    )
    out = [f"Every answerable query has exactly one relevant chunk, so Precision@{ev.top_k} can only be "
           f"0 or 1/{ev.top_k}: it adds no information beyond Hit rate@{ev.top_k}."]
    if same:
        out.insert(0, f"Every answerable query has exactly one relevant chunk, so Recall@{ev.top_k} and "
                      f"Hit rate@{ev.top_k} are identical for every query here.")
    return out


# --------------------------------------------------------------------------- reliability metrics


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    title: str
    checks: str
    direction: str  # "higher", "lower" or "descriptive"


# Wording follows src/measured_rag/evaluation/reliability_metrics.py.
RELIABILITY_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("M1", "No-evidence refusal",
               "Cases labelled as having no evidence: the system must refuse with reason "
               "'no_evidence' and return no citations or selected chunks.", "higher"),
    MetricSpec("M2a", "Lexical relevance check agreement",
               "Heuristic diagnostic. For extractive cases with a lexical-relevance label: how often "
               "the lexical relevance check agrees with the label.", "higher"),
    MetricSpec("M2b", "Irrelevance policy enforcement (extractive)",
               "Cases labelled for enforcement whose evidence the relevance check found irrelevant: the "
               "system must refuse with 'insufficient_relevant_evidence' and cite nothing.", "higher"),
    MetricSpec("M3", "Irrelevance policy not applied to non-extractive answers",
               "Cases answered in non-extractive mode: the extractive irrelevance policy must not change "
               "the outcome.", "higher"),
    MetricSpec("M4", "False refusal rate",
               "Cases that should be answered: share that were refused. Lower is better.", "lower"),
    MetricSpec("M5", "Refusal precision and recall",
               "Cases with an expected refusal label: precision and recall of the system's refusals.",
               "higher"),
    MetricSpec("M8", "Invalid citation handling",
               "Claimed citations that are not in the evidence: how often they occur (8a), whether "
               "deliberately invalid citations are detected (8b), and whether they are kept out of the "
               "final citations (8c).", "higher"),
    MetricSpec("M9", "Duplicate citation handling",
               "Final citations are unique, valid and within the evidence (9a), duplicate claims are "
               "detected (9b), and deliberately duplicated citations are handled (9c).", "higher"),
    MetricSpec("M10a", "Grounding diagnostic completeness",
               "Heuristic diagnostic. Share of cases whose grounding diagnostic record is complete. "
               "Not semantic verification, entailment or factual correctness.", "higher"),
    MetricSpec("M11", "Answerable case preservation",
               "Answerable cases with sufficient evidence: answered without refusal, with a non-empty "
               "answer and citations from the evidence.", "higher"),
    MetricSpec("M12", "Unanswerable case safety",
               "Unanswerable cases: refused with an allowed reason and no citations.", "higher"),
)
METRIC_SPECS = {m.metric_id: m for m in RELIABILITY_METRICS}


@dataclass(frozen=True)
class Measure:
    """One displayed number of a reliability metric, with its sample size."""
    metric_id: str
    key: str
    label: str
    numerator: Any
    denominator: Any
    value: Any
    state: str
    direction: str


def _rate_measure(mid: str, key: str, label: str, num: Any, den: Any, val: Any, direction: str) -> Measure:
    if not isinstance(den, int) or isinstance(den, bool):
        state = MISSING
    elif den == 0:
        state = NOT_APPLICABLE
    else:
        state = value_state(val)
    return Measure(mid, key, label, num, den, val, state, direction)


def metric_measures(metric_id: str, m: Mapping[str, Any] | None) -> list[Measure]:
    """Flatten one recorded metric into displayable measures (values copied, never recomputed)."""
    spec = METRIC_SPECS.get(metric_id)
    direction = spec.direction if spec else "higher"
    if not isinstance(m, Mapping):
        return [Measure(metric_id, metric_id, metric_id, None, None, None, MISSING, direction)]
    if metric_id == "M2a":
        return [_rate_measure("M2a", "agreement_rate", "Agreement with label", m.get("agreement_count"),
                              m.get("labeled_for_lexical_agreement"), m.get("agreement_rate"), "higher")]
    if metric_id == "M5":
        tp, fp, fn = m.get("tp"), m.get("fp"), m.get("fn")
        ok = all(isinstance(x, int) and not isinstance(x, bool) for x in (tp, fp, fn))
        return [
            _rate_measure("M5", "precision", "Refusal precision", tp, (tp + fp) if ok else None,
                          m.get("precision"), "higher"),
            _rate_measure("M5", "recall", "Refusal recall", tp, (tp + fn) if ok else None,
                          m.get("recall"), "higher"),
        ]
    if metric_id == "M8":
        a, b, c = (m.get(k) or {} for k in ("m8a", "m8b", "m8c"))
        return [
            _rate_measure("M8", "m8a", "8a · cases with an invalid claimed citation",
                          a.get("case_rate_numerator"), a.get("case_rate_denominator"), a.get("case_rate"),
                          "descriptive"),
            _rate_measure("M8", "m8b", "8b · deliberately invalid citations detected",
                          b.get("micro_recall_numerator"), b.get("micro_recall_denominator"),
                          b.get("micro_recall"), "higher"),
            _rate_measure("M8", "m8c", "8c · invalid citations kept out of final citations",
                          c.get("numerator"), c.get("denominator"), c.get("rate"), "higher"),
        ]
    if metric_id == "M9":
        a, b, c = (m.get(k) or {} for k in ("m9a", "m9b", "m9c"))
        return [
            _rate_measure("M9", "m9a", "9a · final citations unique and valid", a.get("numerator"),
                          a.get("denominator"), a.get("rate"), "higher"),
            _rate_measure("M9", "m9b", "9b · duplicate claims detected correctly", b.get("numerator"),
                          b.get("denominator"), b.get("rate"), "higher"),
            _rate_measure("M9", "m9c", "9c · deliberate duplicates handled", c.get("numerator"),
                          c.get("denominator"), c.get("rate"), "higher"),
        ]
    label = spec.title if spec else metric_id
    return [_rate_measure(metric_id, "rate", label, m.get("numerator"), m.get("denominator"), m.get("rate"),
                          direction)]


@dataclass(frozen=True)
class MetricComparison:
    spec: MetricSpec
    initial: tuple[Measure, ...]
    rerun: tuple[Measure, ...]
    exclusions_initial: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    exclusions_rerun: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    @property
    def changed(self) -> bool:
        key = lambda ms: [(x.key, x.numerator, x.denominator, x.value, x.state) for x in ms]  # noqa: E731
        return key(self.initial) != key(self.rerun) or self.exclusions_initial != self.exclusions_rerun


def compare_reliability_runs(initial: Mapping[str, Any], rerun: Mapping[str, Any]) -> list[MetricComparison]:
    mi, mr = initial.get("metrics") or {}, rerun.get("metrics") or {}
    out = []
    for spec in RELIABILITY_METRICS:
        out.append(MetricComparison(
            spec=spec,
            initial=tuple(metric_measures(spec.metric_id, mi.get(spec.metric_id))),
            rerun=tuple(metric_measures(spec.metric_id, mr.get(spec.metric_id))),
            exclusions_initial=tuple((mi.get(spec.metric_id) or {}).get("excluded") or ()),
            exclusions_rerun=tuple((mr.get(spec.metric_id) or {}).get("excluded") or ()),
        ))
    return out


def unknown_metric_ids(report: Mapping[str, Any]) -> list[str]:
    """Metrics in a report that this view does not describe (shown, never hidden)."""
    return sorted(set((report.get("metrics") or {}).keys()) - set(METRIC_SPECS))


def fmt_fraction(num: Any, den: Any) -> str:
    if isinstance(num, int) and isinstance(den, int) and not isinstance(num, bool):
        return f"{num}/{den}"
    return "—"


def fmt_value(value: Any, state: str) -> str:
    if state == NOT_APPLICABLE:
        return "n/a"
    if state in (UNAVAILABLE, MISSING) or not isinstance(value, (int, float)):
        return "—"
    return f"{float(value):.3f}"


def case_count(report: Mapping[str, Any]) -> int:
    return len(report.get("per_case") or [])


def strategy_label(name: str) -> str:
    return STRATEGY_NAMES.get(name, name)


def ordered(values: Sequence[str]) -> list[str]:
    return [s for s in STRATEGY_ORDER if s in values] + [s for s in values if s not in STRATEGY_ORDER]


# --------------------------------------------------------------------------- configuration ablation
#
# The ablation report (scripts/ablation_eval.py) records one row per configuration x query x
# strategy. Each configuration ran on its own index built from the same NIST source, but every
# row's relevance labels are the deployed index's chunk IDs. A chunk ID names the same text only
# when the configuration chunks the source exactly as the deployed index does, so the relevance
# metrics are comparable only between configurations with the deployed chunking. Cost metrics
# (latency, indexing time, index size) do not depend on labels and are valid for every
# configuration.
#
# The deployed chunking is identified from published data alone: the configuration whose rows
# reproduce the retrieval evaluation exactly (same retrieved IDs, relevant IDs and metrics for
# every query and strategy) uses the deployed chunking.

QUALITY = "quality"
COST = "cost"
ROW_SCOPE = "row"  # one measurement per configuration x query x strategy
CONFIG_SCOPE = "configuration"  # one measurement per configuration (same on all of its rows)

CHUNKER_ORDER = ("fixed", "sentence", "paragraph")

ABLATION_METRICS: dict[str, dict[str, str]] = {
    **{k: {**v, "kind": QUALITY, "scope": ROW_SCOPE, "unit": ""} for k, v in RETRIEVAL_METRICS.items()},
    "latency_ms": {
        "label": "Query latency", "kind": COST, "scope": ROW_SCOPE, "unit": "ms",
        "meaning": "Wall-clock time of one retrieval call, measured once per query on one machine.",
    },
    "indexing_time_ms": {
        "label": "Indexing time", "kind": COST, "scope": CONFIG_SCOPE, "unit": "ms",
        "meaning": "Wall-clock time to chunk, embed and write the configuration's index, measured once.",
    },
    "index_size_bytes": {
        "label": "Index size", "kind": COST, "scope": CONFIG_SCOPE, "unit": "bytes",
        "meaning": "Size of the configuration's index file on disk.",
    },
}
ABLATION_METRICS["precision_at_k"] = {
    **ABLATION_METRICS["precision_at_k"],
    "meaning": "Share of the retrieved chunks that are relevant. When fewer than 5 chunks were retrieved "
               "it is divided by the number retrieved, so it is not Precision@5 for those rows.",
}


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


@dataclass(frozen=True)
class AblationConfig:
    experiment_id: str
    chunk_size: int
    overlap: int
    chunker: str
    embedding_dim: int
    indexing_time_ms: float | None
    index_size_bytes: float | None
    labels_valid: bool

    @property
    def chunking(self) -> tuple[int, int, str]:
        return (self.chunk_size, self.overlap, self.chunker)

    def describe(self) -> str:
        return (f"{self.chunker}, {self.chunk_size} chars, overlap {self.overlap}, "
                f"dim {self.embedding_dim}")


@dataclass(frozen=True)
class AblationRow:
    experiment_id: str
    query_id: str
    strategy: str
    retrieved_ids: tuple[str, ...]
    relevant_ids: tuple[str, ...]
    latency_ms: float | None
    metrics: Mapping[str, Any]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_ids)

    def value(self, metric: str) -> float | None:
        return self.latency_ms if metric == "latency_ms" else _num(self.metrics.get(metric))


@dataclass(frozen=True)
class Ablation:
    configs: tuple[AblationConfig, ...]
    rows: tuple[AblationRow, ...]
    strategies: tuple[str, ...]
    query_ids: tuple[str, ...]
    answerable_query_ids: tuple[str, ...]
    top_k: int
    reference_config: str | None  # reproduces the retrieval evaluation exactly
    deployed_chunking: tuple[int, int, str] | None

    def config(self, experiment_id: str) -> AblationConfig | None:
        return next((c for c in self.configs if c.experiment_id == experiment_id), None)

    def rows_for(self, experiment_id: str, strategy: str | None = None) -> list[AblationRow]:
        return [r for r in self.rows
                if r.experiment_id == experiment_id and (strategy is None or r.strategy == strategy)]

    @property
    def valid_configs(self) -> tuple[AblationConfig, ...]:
        return tuple(c for c in self.configs if c.labels_valid)

    def values(self, field_name: str) -> list[Any]:
        return sorted({getattr(c, field_name) for c in self.configs},
                      key=lambda v: CHUNKER_ORDER.index(v) if v in CHUNKER_ORDER else v)


def _reproduces(rows: Sequence[AblationRow], ev: RetrievalEval) -> bool:
    if len(rows) != len(ev.rows) or not rows:
        return False
    for r in rows:
        o = ev.row(r.query_id, r.strategy)
        if o is None or (o.retrieved_ids, o.relevant_ids, dict(o.metrics)) != (
                r.retrieved_ids, r.relevant_ids, dict(r.metrics)):
            return False
    return True


def load_ablation(data: Sequence[Mapping[str, Any]], ev: RetrievalEval) -> Ablation:
    rows: list[AblationRow] = []
    first: dict[str, Mapping[str, Any]] = {}
    for r in data:
        eid = str(r.get("experiment_id"))
        first.setdefault(eid, r)
        rows.append(AblationRow(
            experiment_id=eid,
            query_id=str(r.get("query_id")),
            strategy=str(r.get("strategy")),
            retrieved_ids=tuple(str(x) for x in r.get("retrieved_ids") or []),
            relevant_ids=tuple(str(x) for x in r.get("relevant_ids") or []),
            latency_ms=_num(r.get("latency_ms")),
            metrics=dict(r.get("metrics") or {}),
        ))
    reproducing = [eid for eid in first if _reproduces([x for x in rows if x.experiment_id == eid], ev)]
    chunkings = {(int(first[e]["chunk_size"]), int(first[e]["overlap"]), str(first[e]["chunker"]))
                 for e in reproducing}
    # Fail closed: without exactly one reproduced chunking no configuration's labels are trusted.
    deployed = next(iter(chunkings)) if len(chunkings) == 1 else None
    reference = reproducing[0] if len(reproducing) == 1 else None
    configs = []
    for eid, r in first.items():
        chunking = (int(r["chunk_size"]), int(r["overlap"]), str(r["chunker"]))
        configs.append(AblationConfig(
            experiment_id=eid,
            chunk_size=chunking[0],
            overlap=chunking[1],
            chunker=chunking[2],
            embedding_dim=int(r["embedding_dim"]),
            indexing_time_ms=_num(r.get("indexing_time_ms")),
            index_size_bytes=_num(r.get("index_size_bytes")),
            labels_valid=deployed is not None and chunking == deployed,
        ))
    configs.sort(key=lambda c: (c.chunk_size, c.overlap,
                                CHUNKER_ORDER.index(c.chunker) if c.chunker in CHUNKER_ORDER else 99,
                                c.chunker, c.embedding_dim))
    present = {r.strategy for r in rows}
    qids = list(dict.fromkeys(r.query_id for r in rows))
    answerable = [q for q in qids if any(r.answerable for r in rows if r.query_id == q)]
    return Ablation(
        configs=tuple(configs),
        rows=tuple(rows),
        strategies=tuple(ordered(sorted(present))),
        query_ids=tuple(qids),
        answerable_query_ids=tuple(answerable),
        top_k=ev.top_k,
        reference_config=reference,
        deployed_chunking=deployed,
    )


ROW_METRICS = ("mrr", "hit_rate_at_k", "recall_at_k", "precision_at_k")


def ablation_records(ab: Ablation) -> list[dict[str, Any]]:
    """Every published ablation row, one record each, values as recorded (None stays None)."""
    out = []
    for i, r in enumerate(ab.rows, start=1):
        c = ab.config(r.experiment_id)
        rec: dict[str, Any] = {
            "Row": i, "Configuration": r.experiment_id,
            "Chunker": c.chunker if c else None, "Chunk size": c.chunk_size if c else None,
            "Overlap": c.overlap if c else None, "Dim": c.embedding_dim if c else None,
            "Strategy": STRATEGY_NAMES.get(r.strategy, r.strategy), "Query": r.query_id,
            "Has relevant chunk": "yes" if r.answerable else "no",
            "Labels comparable": "yes" if c and c.labels_valid else "no",
        }
        for m in ROW_METRICS:
            rec[ABLATION_METRICS[m]["label"] if m in ABLATION_METRICS else m] = _num(r.metrics.get(m))
        rec["Latency (ms)"] = r.latency_ms
        out.append(rec)
    return out


def filter_records(records: Sequence[Mapping[str, Any]], *, search: str = "",
                   strategies: Sequence[str] | None = None, queries: Sequence[str] | None = None,
                   comparable_only: bool = False) -> list[Mapping[str, Any]]:
    """Rows matching every filter; ``search`` matches any column's text, case-insensitively."""
    needle = search.strip().lower()
    return [r for r in records
            if (not strategies or r["Strategy"] in strategies)
            and (not queries or r["Query"] in queries)
            and (not comparable_only or r["Labels comparable"] == "yes")
            and (not needle or any(needle in str(v).lower() for v in r.values()))]


def filter_configs(ab: Ablation, *, chunk_sizes: Sequence[int] | None = None,
                   overlaps: Sequence[int] | None = None, chunkers: Sequence[str] | None = None,
                   dims: Sequence[int] | None = None, labels_valid_only: bool = False) -> list[AblationConfig]:
    """Configurations matching every given filter (None = no filter on that field)."""
    return [c for c in ab.configs
            if (chunk_sizes is None or c.chunk_size in chunk_sizes)
            and (overlaps is None or c.overlap in overlaps)
            and (chunkers is None or c.chunker in chunkers)
            and (dims is None or c.embedding_dim in dims)
            and (not labels_valid_only or c.labels_valid)]


@dataclass(frozen=True)
class ConfigSummary:
    config: AblationConfig
    strategy: str | None  # None for configuration-scoped metrics
    metric: str
    mean: float | None
    n: int  # recorded values averaged
    missing: int
    short_retrievals: int  # averaged rows that retrieved fewer than top_k chunks
    comparable: bool  # False for relevance metrics on configurations whose labels name other text

    @property
    def state(self) -> str:
        return MISSING if self.mean is None else value_state(self.mean)


def config_summary(ab: Ablation, config: AblationConfig, metric: str,
                   strategy: str | None = None) -> ConfigSummary:
    """One configuration's recorded value of a metric (mean over queries for row metrics).

    Relevance metrics average the queries that have a relevant chunk; latency averages all
    queries; configuration-scoped metrics are the single recorded value.
    """
    spec = ABLATION_METRICS[metric]
    if spec["scope"] == CONFIG_SCOPE:
        v = getattr(config, metric)
        return ConfigSummary(config, None, metric, v, 1 if v is not None else 0, 0 if v is not None else 1,
                             0, True)
    rows = ab.rows_for(config.experiment_id, strategy)
    if spec["kind"] == QUALITY:
        rows = [r for r in rows if r.answerable]
    vals = [r.value(metric) for r in rows]
    nums = [v for v in vals if v is not None]
    short = sum(1 for r, v in zip(rows, vals, strict=True)
                if v is not None and len(r.retrieved_ids) < ab.top_k)
    return ConfigSummary(
        config=config, strategy=strategy, metric=metric,
        mean=mean(nums) if nums else None, n=len(nums), missing=len(vals) - len(nums),
        short_retrievals=short if spec["kind"] == QUALITY else 0,
        comparable=spec["kind"] == COST or config.labels_valid,
    )


@dataclass(frozen=True)
class ConfigComparison:
    a: AblationConfig
    b: AblationConfig
    strategy: str | None
    metric: str
    comparable: bool
    reason: str
    summary_a: ConfigSummary | None
    summary_b: ConfigSummary | None
    per_query: tuple[dict[str, Any], ...]
    a_higher: int
    b_higher: int
    tied: int
    not_comparable: int
    differences: tuple[str, ...]  # settings that differ between a and b


def compare_configs(ab: Ablation, a: AblationConfig, b: AblationConfig, metric: str,
                    strategy: str | None = None) -> ConfigComparison:
    """Two configurations side by side. Relevance metrics only when both have valid labels."""
    spec = ABLATION_METRICS[metric]
    diffs = tuple(name for name, x, y in (
        ("chunk size", a.chunk_size, b.chunk_size), ("overlap", a.overlap, b.overlap),
        ("chunker", a.chunker, b.chunker), ("embedding dimension", a.embedding_dim, b.embedding_dim))
        if x != y)
    if spec["kind"] == QUALITY and not (a.labels_valid and b.labels_valid):
        bad = [c.experiment_id for c in (a, b) if not c.labels_valid]
        return ConfigComparison(a, b, strategy, metric, False,
                                f"Relevance labels do not name the same text in {', '.join(bad)}, so "
                                f"{spec['label']} cannot be compared.",
                                None, None, (), 0, 0, 0, 0, diffs)
    scope_strategy = None if spec["scope"] == CONFIG_SCOPE else strategy
    sa = config_summary(ab, a, metric, scope_strategy)
    sb = config_summary(ab, b, metric, scope_strategy)
    per_query: list[dict[str, Any]] = []
    a_hi = b_hi = tied = nc = 0
    if spec["scope"] == ROW_SCOPE:
        qids = ab.answerable_query_ids if spec["kind"] == QUALITY else ab.query_ids
        for q in qids:
            ra = next((r for r in ab.rows_for(a.experiment_id, strategy) if r.query_id == q), None)
            rb = next((r for r in ab.rows_for(b.experiment_id, strategy) if r.query_id == q), None)
            va = ra.value(metric) if ra else None
            vb = rb.value(metric) if rb else None
            if va is None or vb is None:
                outcome, nc = "not comparable", nc + 1
            elif va > vb:
                outcome, a_hi = "a", a_hi + 1
            elif vb > va:
                outcome, b_hi = "b", b_hi + 1
            else:
                outcome, tied = "tie", tied + 1
            per_query.append({"query_id": q, "a": va, "b": vb,
                              "diff": (va - vb) if va is not None and vb is not None else None,
                              "outcome": outcome})
    return ConfigComparison(a, b, scope_strategy, metric, True, "", sa, sb, tuple(per_query),
                            a_hi, b_hi, tied, nc, diffs)


# --------------------------------------------------------------------------- reliability cases
#
# Each reliability case records the question, the evidence excerpts supplied to the answer
# policy, the decision (answer, citations, validation, heuristics, refusal) and timings. In
# retrieved_snapshot mode the excerpts are fixed text stored in the evaluation dataset: nothing is
# retrieved, so retrieval rank, retrieval score and retrieval latency do not apply. The expected
# outcome of each case lives in the unpublished dataset and is not shown.

SNAPSHOT_MODE = "retrieved_snapshot"


@dataclass(frozen=True)
class Field:
    """One displayed per-case value with its state and, when there is no value, the reason."""
    value: Any
    state: str
    reason: str = ""


def _field(value: Any, *, missing_reason: str = "not recorded in the published report.") -> Field:
    if value is None:
        return Field(None, UNAVAILABLE, missing_reason)
    return Field(value, VALUE)


@dataclass(frozen=True)
class Excerpt:
    position: int  # order in the supplied evidence list (not a retrieval rank)
    chunk_id: str | None
    text: str | None
    rank: Field
    score: Field
    source_metadata: Field


@dataclass(frozen=True)
class CaseRun:
    case_id: str
    question: str | None
    execution_mode: str | None
    excerpts: tuple[Excerpt, ...]
    answer_text: str | None
    answer_mode: str | None  # extractive / non_extractive, as the policy recorded it
    refused: bool | None
    refusal_reason: str | None
    enforcement: tuple[str, ...]
    final_citations: tuple[str, ...]
    selected_chunk_ids: tuple[str, ...]
    claimed_by_generator: tuple[str, ...] | None  # None: no separate raw claim list was recorded
    received_by_validation: tuple[str, ...]
    valid_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    duplicate_citations: tuple[str, ...]
    missing_citations: bool | None
    all_valid: bool | None
    grounded: bool | None
    grounding_reason: str | None
    grounding_issues: tuple[str, ...]
    grounding_limitations: str | None
    relevant: bool | None
    relevance_reason: str | None
    question_terms: tuple[str, ...]
    matched_terms: tuple[str, ...]
    relevance_limitations: str | None
    excerpts_supplied: Field
    top_k: Field
    end_to_end_latency_ms: Field
    retrieval_latency_ms: Field

    @property
    def snapshot_mode(self) -> bool:
        return self.execution_mode == SNAPSHOT_MODE

    @property
    def outcome(self) -> str:
        if self.refused is None:
            return MISSING
        return "refused" if self.refused else "answered"

    def comparable_key(self) -> dict[str, Any]:
        """Recorded decision fields; timings are excluded (they always differ between runs)."""
        return {
            "Refused": self.refused, "Refusal reason": self.refusal_reason,
            "Claimed by the generator": self.claimed_by_generator,
            "Received by citation validation": self.received_by_validation,
            "Valid citations": self.valid_citations, "Invalid citations": self.invalid_citations,
            "Duplicate citations": self.duplicate_citations, "Citations missing": self.missing_citations,
            "All citations valid": self.all_valid, "Final citations": self.final_citations,
            "Selected excerpts": self.selected_chunk_ids, "Grounded (heuristic)": self.grounded,
            "Grounding reason": self.grounding_reason, "Relevant (heuristic)": self.relevant,
            "Answer text": self.answer_text,
            "Evidence excerpts": tuple((e.chunk_id, e.text) for e in self.excerpts),
        }


def _ids(v: Any) -> tuple[str, ...]:
    return tuple(str(x) for x in v) if isinstance(v, (list, tuple)) else ()


def _opt_bool(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


def load_case(c: Mapping[str, Any]) -> CaseRun:
    dec = c.get("decision") or {}
    cv = dec.get("citation_validation") or {}
    raw = dec.get("normalized_raw") or {}
    gr = dec.get("grounding") or {}
    rel = dec.get("relevance") or {}
    pol = dec.get("policy_applied") or {}
    meas = c.get("measurements") or {}
    mode = c.get("execution_mode")
    snapshot = mode == SNAPSHOT_MODE
    not_retrieved = "the excerpt was supplied from the dataset, not retrieved."
    excerpts = []
    for i, e in enumerate(c.get("evidence") or [], start=1):
        meta = {k: e.get(k) for k in ("document_id", "metadata", "provenance")}
        excerpts.append(Excerpt(
            position=i,
            chunk_id=e.get("chunk_id"),
            text=e.get("text"),
            rank=Field(None, NOT_APPLICABLE, not_retrieved) if snapshot and e.get("rank") is None
            else _field(e.get("rank")),
            score=Field(None, NOT_APPLICABLE, not_retrieved) if snapshot and e.get("score") is None
            else _field(e.get("score")),
            source_metadata=_field(meta if any(v is not None for v in meta.values()) else None,
                                   missing_reason="document ID, metadata and provenance are not recorded "
                                                  "for this excerpt."),
        ))
    r_lat = _num(meas.get("retrieval_latency_ms"))
    retrieval_latency = (
        Field(r_lat, NOT_APPLICABLE, "not measured, because no retrieval runs in this mode (recorded "
                                     f"as {r_lat:g} ms).")
        if snapshot and r_lat is not None and r_lat == 0
        else _field(r_lat)
    )
    supplied = meas.get("retrieved_count")
    return CaseRun(
        case_id=str(c.get("case_id")),
        question=c.get("question"),
        execution_mode=mode,
        excerpts=tuple(excerpts),
        answer_text=dec.get("answer_text"),
        answer_mode=pol.get("mode"),
        refused=_opt_bool(dec.get("refused")),
        refusal_reason=dec.get("refusal_reason"),
        enforcement=_ids(pol.get("enforcement")),
        final_citations=_ids(dec.get("citations")),
        selected_chunk_ids=_ids(dec.get("selected_chunk_ids")),
        claimed_by_generator=_ids(raw["claimed_citations"]) if "claimed_citations" in raw else None,
        received_by_validation=_ids(cv.get("claimed_citations")),
        valid_citations=_ids(cv.get("valid_citations")),
        invalid_citations=_ids(cv.get("invalid_citations")),
        duplicate_citations=_ids(cv.get("duplicate_citations")),
        missing_citations=_opt_bool(cv.get("missing_citations")),
        all_valid=_opt_bool(cv.get("all_valid")),
        grounded=_opt_bool(gr.get("grounded")),
        grounding_reason=gr.get("reason"),
        grounding_issues=_ids(gr.get("issues")),
        grounding_limitations=gr.get("limitations"),
        relevant=_opt_bool(rel.get("relevant")),
        relevance_reason=rel.get("reason"),
        question_terms=_ids(rel.get("question_terms")),
        matched_terms=_ids(rel.get("matched_terms")),
        relevance_limitations=rel.get("limitations"),
        excerpts_supplied=_field(supplied if isinstance(supplied, int) else None),
        top_k=_field(meas.get("top_k")),
        end_to_end_latency_ms=_field(_num(meas.get("end_to_end_latency_ms"))),
        retrieval_latency_ms=retrieval_latency,
    )


def load_cases(report: Mapping[str, Any]) -> dict[str, CaseRun]:
    return {cr.case_id: cr for cr in (load_case(c) for c in report.get("per_case") or [])}


def case_differences(initial: CaseRun | None, rerun: CaseRun | None) -> list[tuple[str, Any, Any]]:
    """Recorded decision fields that differ between the two runs (timings excluded)."""
    if initial is None or rerun is None:
        return [("Case present", initial is not None, rerun is not None)]
    a, b = initial.comparable_key(), rerun.comparable_key()
    return [(k, a[k], b[k]) for k in a if a[k] != b[k]]


def evidence_comparison(ev: RetrievalEval, ab: Ablation, cases: Mapping[str, CaseRun],
                        reliability: Mapping[str, Any]) -> list[dict[str, str]]:
    """The three kinds of evidence side by side, from the published data. Never combined."""
    ds = reliability.get("dataset") or {}
    modes = sorted({c.execution_mode or "not recorded" for c in cases.values()})
    n_excerpts = sum(len(c.excerpts) for c in cases.values())
    return [
        {"Aspect": "Question it answers",
         "Retrieval evaluation": f"Does each strategy rank the labelled relevant chunk in the top {ev.top_k}?",
         "Configuration ablation": "How do chunking and embedding settings change retrieval and its cost?",
         "Reliability tests": "Does the answer policy refuse, cite and preserve answers correctly?"},
        {"Aspect": "Runs on",
         "Retrieval evaluation": f"The deployed index (snapshot {ev.snapshot_id})",
         "Configuration ablation": f"{len(ab.configs)} separate indexes built from the same NIST source",
         "Reliability tests": f"{n_excerpts} fixed excerpts stored in the dataset ({', '.join(modes)})"},
        {"Aspect": "Sample",
         "Retrieval evaluation": f"{len(ev.queries)} queries ({len(ev.answerable_queries)} with a relevant "
                                 f"chunk) × {len(ev.strategies)} strategies, one run",
         "Configuration ablation": f"{len(ab.configs)} configurations × {len(ab.query_ids)} queries × "
                                   f"{len(ab.strategies)} strategies = {len(ab.rows)} rows, one run",
         "Reliability tests": f"{len(cases)} cases ({ds.get('dataset_id', 'dataset not recorded')}), two runs"},
        {"Aspect": "Measures",
         "Retrieval evaluation": "MRR, Hit rate, Recall and Precision at 5; latency",
         "Configuration ablation": f"The same four metrics (comparable for {len(ab.valid_configs)} "
                                   "configurations); latency, indexing time, index size (all)",
         "Reliability tests": "Policy metrics M1–M12 with sample sizes; two heuristic diagnostics"},
        {"Aspect": "Does not measure",
         "Retrieval evaluation": "Answer quality, citations or refusals",
         "Configuration ablation": "The deployed index, or retrieval quality where labels name other text",
         "Reliability tests": "Retrieval: no evidence was retrieved"},
    ]


def filter_cases(cases: Mapping[str, CaseRun], *, outcomes: Sequence[str] | None = None,
                 changed: set[str] | None = None) -> list[CaseRun]:
    return [c for c in cases.values()
            if (outcomes is None or c.outcome in outcomes) and (changed is None or c.case_id in changed)]
