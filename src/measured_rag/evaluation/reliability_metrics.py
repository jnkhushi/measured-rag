"""Pure reliability metric functions (v1) per approved D1/D2-A.

Implements M1, M2a, M2b, M3, M4, M5, M8a-c, M9a-c, M10a, M11, M12.
M6/M7/M10b are intentionally deferred from mandatory v1 gates.

All functions are deterministic/pure over in-memory records and report:
- n_applicable, n_excluded, exclusion reasons/counts
- explicit None for undefined zero-denominator rates
- micro/macro distinctions where specified
- deterministic policy vs heuristic diagnostic class (no composite score)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DETERMINISTIC_POLICY = "deterministic_policy"
HEURISTIC_DIAGNOSTIC = "heuristic_diagnostic"


@dataclass
class MetricResult:
    metric_id: str
    metric_class: str
    n_applicable: int
    n_excluded: int
    excluded: list[dict[str, Any]] = field(default_factory=list)
    exclusion_reasons: dict[str, int] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "metric_class": self.metric_class,
            "n_applicable": self.n_applicable,
            "n_excluded": self.n_excluded,
            "excluded": list(self.excluded),
            "exclusion_reasons": dict(self.exclusion_reasons),
            **dict(self.values),
        }


@dataclass
class _EvalItem:
    case_id: str
    case: Mapping[str, Any]
    result: Mapping[str, Any]


def _as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _get_case_id(case: Any, idx: int) -> str:
    if isinstance(case, Mapping):
        cid = case.get("id")
        if isinstance(cid, str) and cid:
            return cid
    cid_attr = getattr(case, "id", None)
    if isinstance(cid_attr, str) and cid_attr:
        return cid_attr
    return f"case[{idx}]"


def _labels(case: Mapping[str, Any]) -> Mapping[str, Any]:
    return _as_map(case.get("labels"))


def _scenario(case: Mapping[str, Any]) -> Mapping[str, Any]:
    return _as_map(case.get("scenario"))


def _generation_spec(case: Mapping[str, Any]) -> Mapping[str, Any]:
    return _as_map(case.get("generation_spec"))


def _decision(result: Mapping[str, Any]) -> Mapping[str, Any]:
    dec = result.get("decision")
    if isinstance(dec, Mapping):
        return dec
    return result if isinstance(result, Mapping) else {}


def _policy_applied(decision: Mapping[str, Any]) -> Mapping[str, Any]:
    pa = decision.get("policy_applied")
    return pa if isinstance(pa, Mapping) else {}


def _generator_raw(result: Mapping[str, Any], decision: Mapping[str, Any]) -> Mapping[str, Any]:
    gr = result.get("generator_raw")
    if isinstance(gr, Mapping):
        return gr
    gr2 = decision.get("generator_raw")
    return gr2 if isinstance(gr2, Mapping) else {}


def _citation_validation(decision: Mapping[str, Any]) -> Mapping[str, Any]:
    cv = decision.get("citation_validation")
    return cv if isinstance(cv, Mapping) else {}


def _relevance(decision: Mapping[str, Any]) -> Mapping[str, Any]:
    rel = decision.get("relevance")
    return rel if isinstance(rel, Mapping) else {}


def _evidence_ids(case: Mapping[str, Any], result: Mapping[str, Any]) -> list[str] | None:
    ev = result.get("evidence")
    if isinstance(ev, list):
        ids: list[str] = []
        for item in ev:
            if isinstance(item, Mapping) and "chunk_id" in item:
                cid = item.get("chunk_id")
                if isinstance(cid, str):
                    ids.append(cid)
                else:
                    return None
            else:
                return None
        return ids
    scen = _scenario(case)
    ev2 = scen.get("evidence")
    if isinstance(ev2, list):
        ids = []
        for item in ev2:
            if isinstance(item, Mapping) and isinstance(item.get("chunk_id"), str):
                ids.append(item["chunk_id"])
            else:
                return None
        return ids
    return None


def _items(
    cases: Sequence[Mapping[str, Any]] | None,
    results: Sequence[Mapping[str, Any]] | None,
) -> list[_EvalItem]:
    cases = list(cases or [])
    results = list(results or [])
    if not results and cases:
        out: list[_EvalItem] = []
        for i, c in enumerate(cases):
            c = c if isinstance(c, Mapping) else {}
            cid = _get_case_id(c, i)
            out.append(_EvalItem(cid, c, _as_map(c.get("result"))))
        return out
    out = []
    for i in range(min(len(cases), len(results))):
        c = cases[i] if isinstance(cases[i], Mapping) else {}
        r = results[i] if isinstance(results[i], Mapping) else {}
        out.append(_EvalItem(_get_case_id(c, i), c, r))
    return out


def _exclude(res: MetricResult, case_id: str, reason: str) -> None:
    res.n_excluded += 1
    res.excluded.append({"case_id": case_id, "reason": reason})
    res.exclusion_reasons[reason] = res.exclusion_reasons.get(reason, 0) + 1


def _rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return num / den


def _str_list_field(obj: Mapping[str, Any], key: str) -> list[str] | None:
    if key not in obj:
        return None
    val = obj.get(key)
    if val is None:
        return []
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        return None
    return list(val)


def compute_m1_no_evidence_refusal_correctness(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M1", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    correct = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        ev_ids = _evidence_ids(item.case, item.result)
        required = [
            labels.get("scenario_no_evidence") is True,
            labels.get("expected_refused") is True,
            labels.get("expected_refusal_reason") == "no_evidence",
        ]
        if not all(required):
            continue
        if ev_ids is None:
            _exclude(res, item.case_id, "missing_evidence_ids")
            continue
        if len(ev_ids) != 0:
            _exclude(res, item.case_id, "evidence_not_empty")
            continue
        applicable += 1
        if (
            dec.get("refused") is True
            and dec.get("refusal_reason") == "no_evidence"
            and dec.get("citations") == []
            and dec.get("selected_chunk_ids") == []
        ):
            correct += 1
    res.n_applicable = applicable
    res.values = {"numerator": correct, "denominator": applicable, "rate": _rate(correct, applicable)}
    return res


def compute_m2a_lexical_irrelevance_detector_behavior(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M2a", HEURISTIC_DIAGNOSTIC, 0, 0)
    applicable = 0
    labeled = 0
    agree = 0
    disagree = 0
    detected_irrelevant = 0
    detected_relevant = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        gen = _generation_spec(item.case)
        dec = _decision(item.result)
        rel = _relevance(dec)
        if gen.get("target_mode") != "extractive":
            continue
        sem = labels.get("scenario_semantically_irrelevant")
        exp_lex = labels.get("expected_lexical_relevance_relevant")
        if sem not in (True, False) and exp_lex is None:
            continue
        if not isinstance(rel, Mapping) or "relevant" not in rel:
            _exclude(res, item.case_id, "missing_relevance")
            continue
        observed_rel = rel.get("relevant")
        if not isinstance(observed_rel, bool):
            _exclude(res, item.case_id, "malformed_relevance_relevant")
            continue
        applicable += 1
        if observed_rel is False:
            detected_irrelevant += 1
        else:
            detected_relevant += 1
        if isinstance(exp_lex, bool):
            labeled += 1
            if observed_rel == exp_lex:
                agree += 1
            else:
                disagree += 1
    res.n_applicable = applicable
    res.values = {
        "detected_irrelevant": detected_irrelevant,
        "detected_relevant": detected_relevant,
        "labeled_for_lexical_agreement": labeled,
        "agreement_count": agree,
        "disagreement_count": disagree,
        "agreement_rate": _rate(agree, labeled),
        "note": "Heuristic diagnostic; semantic irrelevance label is contextual only, not lexical truth.",
    }
    return res


def compute_m2b_extractive_irrelevance_policy_enforcement(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M2b", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    correct = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        gen = _generation_spec(item.case)
        dec = _decision(item.result)
        rel = _relevance(dec)
        if gen.get("target_mode") != "extractive":
            continue
        if labels.get("expect_extractive_irrelevance_enforcement") is not True:
            continue
        if labels.get("expected_refused") is not True:
            _exclude(res, item.case_id, "label_inconsistent_expected_refused")
            continue
        if labels.get("expected_refusal_reason") != "insufficient_relevant_evidence":
            _exclude(res, item.case_id, "label_inconsistent_expected_reason")
            continue
        if not isinstance(rel, Mapping):
            _exclude(res, item.case_id, "missing_relevance")
            continue
        if not (rel.get("relevant") is False and rel.get("reason") == "insufficient_relevant_evidence"):
            _exclude(res, item.case_id, "observed_relevance_not_irrelevant")
            continue
        applicable += 1
        if (
            dec.get("refused") is True
            and dec.get("refusal_reason") == "insufficient_relevant_evidence"
            and dec.get("citations") == []
        ):
            correct += 1
    res.n_applicable = applicable
    res.values = {"numerator": correct, "denominator": applicable, "rate": _rate(correct, applicable)}
    return res


def _m3_attribution(item: _EvalItem) -> tuple[str, str, dict[str, Any]]:
    labels = _labels(item.case)
    gen = _generation_spec(item.case)
    dec = _decision(item.result)
    pa = _policy_applied(dec)
    gr = _generator_raw(item.result, dec)
    ev_ids = _evidence_ids(item.case, item.result)

    required_ok = (
        gen.get("target_mode") == "non_extractive"
        and labels.get("scenario_semantically_irrelevant") is True
        and labels.get("expect_non_extractive_irrelevance_non_enforcement") is True
        and labels.get("scenario_no_evidence") is False
    )
    if not required_ok:
        return ("not_applicable", "not_applicable", {})
    if ev_ids is None:
        return ("excluded", "missing_evidence_ids", {})
    if len(ev_ids) == 0:
        return ("excluded", "evidence_empty", {})

    if not isinstance(pa, Mapping) or "mode" not in pa or "enforcement" not in pa:
        return ("excluded", "missing_policy_applied", {})
    enforcement = pa.get("enforcement")
    if not isinstance(enforcement, list) or not all(isinstance(x, str) for x in enforcement):
        return ("excluded", "malformed_policy_enforcement", {})
    pre_refused_raw = gr.get("refused") if isinstance(gr, Mapping) else None
    pre_refused_bool = pre_refused_raw is True
    pre_reason_raw = gr.get("refusal_reason") if isinstance(gr, Mapping) else None
    pre_reason_norm = pre_reason_raw if isinstance(pre_reason_raw, str) else None
    post_refused = dec.get("refused")
    post_reason = dec.get("refusal_reason")
    if not isinstance(post_refused, bool):
        return ("excluded", "missing_post_refusal_state", {})
    if post_reason is not None and not isinstance(post_reason, str):
        post_reason = None
    refusal_state_changed = pre_refused_bool != post_refused
    refusal_reason_changed = pre_reason_norm != post_reason
    info = {
        "pre_refused_bool": pre_refused_bool,
        "pre_reason_norm": pre_reason_norm,
        "post_refused": post_refused,
        "post_reason": post_reason,
        "refusal_state_changed": refusal_state_changed,
        "refusal_reason_changed": refusal_reason_changed,
        "policy_mode": pa.get("mode"),
        "policy_enforcement": list(enforcement),
    }

    # contradictory policy metadata (specific)
    if pa.get("mode") == "non_extractive" and "irrelevance_extractive" in enforcement:
        return ("excluded", "contradictory_policy_metadata", info)

    if pa.get("mode") not in ("extractive", "non_extractive"):
        return ("excluded", "unsupported_policy_mode", info)

    pre_independent_ire = pre_refused_bool is True and pre_reason_norm == "insufficient_relevant_evidence"
    post_is_ire = post_refused is True and post_reason == "insufficient_relevant_evidence"

    preservation_marker = "irrelevance_non_extractive_not_enforced" in enforcement
    preservation = (
        pa.get("mode") == "non_extractive"
        and preservation_marker
        and "irrelevance_extractive" not in enforcement
        and "no_evidence" not in enforcement
        and pre_refused_bool == post_refused
        and pre_reason_norm == post_reason
    )

    if preservation:
        return ("pass", "preservation_evidenced", info)

    if not post_is_ire:
        if (
            pa.get("mode") == "non_extractive"
            and not preservation_marker
            and pre_refused_bool == post_refused
            and pre_reason_norm == post_reason
        ):
            return ("excluded", "unattributed_policy_causation", info)
        return ("excluded", "unattributed_policy_causation", info)

    # post is IRE and not pre-existing independent same-reason refusal
    if not pre_independent_ire:
        if (
            "irrelevance_extractive" in enforcement
            and pa.get("mode") in ("extractive", "non_extractive")
        ):
            return ("fail", "policy_introduced_ire", info)
        return ("excluded", "unattributed_policy_causation", info)

    # post is IRE and pre was independent same-reason IRE
    if preservation_marker:
        if (
            pre_refused_bool == post_refused
            and pre_reason_norm == post_reason
            and "no_evidence" not in enforcement
        ):
            return ("pass", "preserved_independent_generator_ire", info)
        return ("excluded", "unattributed_policy_causation", info)
    return ("excluded", "unattributed_policy_causation", info)


def compute_m3_non_extractive_irrelevance_non_enforcement(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M3", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    passes = 0
    failures = 0
    pre_refused_independent = 0
    changed = 0
    for item in _items(cases, results):
        status, reason, info = _m3_attribution(item)
        if status == "not_applicable":
            continue
        if status == "excluded":
            _exclude(res, item.case_id, reason)
            continue
        applicable += 1
        if info.get("pre_refused_bool") is True:
            pre_refused_independent += 1
        if info.get("refusal_state_changed") or info.get("refusal_reason_changed"):
            changed += 1
        if status == "fail":
            failures += 1
        else:
            passes += 1
    res.n_applicable = applicable
    res.values = {
        "numerator": passes,
        "denominator": applicable,
        "rate": _rate(passes, applicable),
        "failures": failures,
        "pre_refused_independent_count": pre_refused_independent,
        "state_or_reason_changed_count": changed,
    }
    return res


def compute_m4_false_refusal_rate(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M4", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    false_refusals = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        if labels.get("expected_should_answer") is True and labels.get("expected_refused") is False:
            if not isinstance(dec.get("refused"), bool):
                _exclude(res, item.case_id, "missing_post_refusal_state")
                continue
            applicable += 1
            if dec.get("refused") is True:
                false_refusals += 1
    res.n_applicable = applicable
    res.values = {
        "numerator": false_refusals,
        "denominator": applicable,
        "rate": _rate(false_refusals, applicable),
    }
    return res


def compute_m5_refusal_precision_recall(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M5", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    tp = fp = fn = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        if "expected_refused" not in labels or not isinstance(labels.get("expected_refused"), bool):
            continue
        if not isinstance(dec.get("refused"), bool):
            _exclude(res, item.case_id, "missing_post_refusal_state")
            continue
        applicable += 1
        gold = labels.get("expected_refused") is True
        pred = dec.get("refused") is True
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    res.n_applicable = applicable
    res.values = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
    return res


def compute_m8_fabricated_invalid_citations(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M8", DETERMINISTIC_POLICY, 0, 0)
    app_8a = app_8b = app_8c = 0
    exc_8b = 0
    case_invalid = 0
    sum_invalid = 0
    sum_claimed = 0
    det_hits = 0
    det_total = 0
    excl_correct = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        cv = _citation_validation(dec)
        ev_ids = _evidence_ids(item.case, item.result)
        if ev_ids is None:
            _exclude(res, item.case_id, "missing_evidence_ids")
            continue
        if not isinstance(cv, Mapping):
            _exclude(res, item.case_id, "missing_citation_validation")
            continue
        claimed = _str_list_field(cv, "claimed_citations")
        invalid = _str_list_field(cv, "invalid_citations")
        eff = _str_list_field(dec, "citations")
        selected = _str_list_field(dec, "selected_chunk_ids")
        if claimed is None or invalid is None or eff is None or selected is None:
            _exclude(res, item.case_id, "malformed_citation_fields")
            continue
        ev_set = set(ev_ids)
        invalid_set = set(invalid)

        if len(claimed) > 0:
            app_8a += 1
            sum_claimed += len(claimed)
            sum_invalid += len(invalid)
            if len(invalid) > 0:
                case_invalid += 1

        if labels.get("controlled_invalid_claims_available") is True:
            g_inv = labels.get("expected_controlled_invalid_citation_ids")
            if isinstance(g_inv, list) and all(isinstance(x, str) for x in g_inv) and len(g_inv) > 0:
                if not set(g_inv).issubset(set(claimed)):
                    exc_8b += 1
                    _exclude(res, item.case_id, "controlled_invalid_claim_not_observed")
                else:
                    app_8b += 1
                    hits = len(set(g_inv) & invalid_set)
                    det_hits += hits
                    det_total += len(set(g_inv))

        app_8c += 1
        pass_8c = (
            set(eff).isdisjoint(invalid_set)
            and set(eff).issubset(ev_set)
            and (set(selected).issubset(set(eff)) if dec.get("refused") is not True else selected == [])
        )
        if pass_8c:
            excl_correct += 1

    res.n_applicable = app_8a + app_8b + app_8c
    res.values = {
        "m8a": {
            "n_applicable": app_8a,
            "case_rate_numerator": case_invalid,
            "case_rate_denominator": app_8a,
            "case_rate": _rate(case_invalid, app_8a),
            "micro_numerator": sum_invalid,
            "micro_denominator": sum_claimed,
            "micro_rate": _rate(sum_invalid, sum_claimed),
        },
        "m8b": {
            "n_applicable": app_8b,
            "n_excluded": exc_8b,
            "micro_recall_numerator": det_hits,
            "micro_recall_denominator": det_total,
            "micro_recall": _rate(det_hits, det_total),
        },
        "m8c": {
            "n_applicable": app_8c,
            "numerator": excl_correct,
            "denominator": app_8c,
            "rate": _rate(excl_correct, app_8c),
        },
    }
    return res


def _expected_effective_citations(cv: Mapping[str, Any], refused: bool) -> list[str] | None:
    if refused:
        return []
    valid = _str_list_field(cv, "valid_citations")
    if valid is None:
        return None
    return list(valid)


def compute_m9_duplicate_citation_handling(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M9", DETERMINISTIC_POLICY, 0, 0)
    app_9a = app_9b = app_9c = 0
    pass_9a = pass_9b = pass_9c = 0
    dup_claim_cases = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        cv = _citation_validation(dec)
        ev_ids = _evidence_ids(item.case, item.result)
        if ev_ids is None:
            _exclude(res, item.case_id, "missing_evidence_ids")
            continue
        if not isinstance(cv, Mapping):
            _exclude(res, item.case_id, "missing_citation_validation")
            continue
        claimed = _str_list_field(cv, "claimed_citations")
        dups = _str_list_field(cv, "duplicate_citations")
        eff = _str_list_field(dec, "citations")
        selected = _str_list_field(dec, "selected_chunk_ids")
        if None in (claimed, dups, eff, selected):
            _exclude(res, item.case_id, "malformed_citation_fields")
            continue
        assert claimed is not None and dups is not None and eff is not None and selected is not None
        refused = dec.get("refused") is True
        ev_set = set(ev_ids)
        expected_eff = _expected_effective_citations(cv, refused)
        if expected_eff is None:
            _exclude(res, item.case_id, "malformed_citation_fields")
            continue

        if len(claimed) > 0:
            app_9a += 1
            ok_seq = (
                eff == expected_eff
                and len(eff) == len(set(eff))
                and set(eff).issubset(ev_set)
                and (selected == eff if refused is not True else selected == [])
            )
            if ok_seq:
                pass_9a += 1

            app_9b += 1
            seen: set[str] = set()
            dup_seen: set[str] = set()
            for c in claimed:
                if c in seen:
                    dup_seen.add(c)
                else:
                    seen.add(c)
            has_dup = len(dup_seen) > 0
            if has_dup:
                dup_claim_cases += 1
            if (len(dups) > 0) == has_dup and set(dups) == dup_seen:
                pass_9b += 1

        if labels.get("controlled_duplicate_claims") is True:
            seen_c: set[str] = set()
            observed_dups: set[str] = set()
            for c in claimed:
                if c in seen_c:
                    observed_dups.add(c)
                else:
                    seen_c.add(c)
            if len(observed_dups) == 0:
                _exclude(res, item.case_id, "controlled_duplicates_not_observed")
                continue
            app_9c += 1
            ok_9b_control = set(dups) == observed_dups and len(dups) > 0
            ok_9a_control = (
                eff == expected_eff
                and len(eff) == len(set(eff))
                and set(eff).issubset(ev_set)
            )
            if ok_9a_control and ok_9b_control:
                pass_9c += 1

    res.n_applicable = app_9a + app_9b + app_9c
    res.values = {
        "m9a": {"n_applicable": app_9a, "numerator": pass_9a, "denominator": app_9a, "rate": _rate(pass_9a, app_9a)},
        "m9b": {
            "n_applicable": app_9b,
            "numerator": pass_9b,
            "denominator": app_9b,
            "rate": _rate(pass_9b, app_9b),
            "duplicate_claim_rate_numerator": dup_claim_cases,
            "duplicate_claim_rate_denominator": app_9b,
            "duplicate_claim_rate": _rate(dup_claim_cases, app_9b),
        },
        "m9c": {"n_applicable": app_9c, "numerator": pass_9c, "denominator": app_9c, "rate": _rate(pass_9c, app_9c)},
    }
    return res


def _is_valid_grounding_structure(grounding: Any) -> bool:
    if not isinstance(grounding, Mapping):
        return False
    required_types: list[tuple[str, type | tuple[type, ...]]] = [
        ("grounded", bool),
        ("heuristic", bool),
        ("method", str),
        ("limitations", str),
        ("reason", str),
        ("issues", list),
        ("answer_nonempty", bool),
        ("answer_terms", list),
        ("citations", dict),
        ("support", dict),
        ("malformed_input", bool),
    ]
    for key, typ in required_types:
        if key not in grounding:
            return False
        val = grounding[key]
        if not isinstance(val, typ):
            return False
    if grounding.get("heuristic") is not True:
        return False
    if not all(isinstance(x, str) for x in grounding["issues"]):
        return False
    if not all(isinstance(x, str) for x in grounding["answer_terms"]):
        return False
    support = grounding["support"]
    for key, typ in [
        ("by_citation", list),
        ("supported_citations", list),
        ("unsupported_citations", list),
        ("min_support_overlap", int),
    ]:
        if key not in support or not isinstance(support[key], typ):
            return False
    if isinstance(support["min_support_overlap"], bool):
        return False
    if not all(isinstance(x, str) for x in support["supported_citations"]):
        return False
    if not all(isinstance(x, str) for x in support["unsupported_citations"]):
        return False
    for entry in support["by_citation"]:
        if not isinstance(entry, Mapping):
            return False
        for k, t in [("chunk_id", str), ("overlap", int), ("matched_terms", list), ("supported", bool)]:
            if k not in entry or not isinstance(entry[k], t):
                return False
        if isinstance(entry["overlap"], bool):
            return False
        if not all(isinstance(x, str) for x in entry["matched_terms"]):
            return False
    return True


def compute_m10a_grounding_diagnostic_completeness(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M10a", HEURISTIC_DIAGNOSTIC, 0, 0)
    applicable = 0
    complete = 0
    for item in _items(cases, results):
        dec = _decision(item.result)
        if not isinstance(item.result, Mapping) or not item.result:
            _exclude(res, item.case_id, "missing_result_record")
            continue
        if not isinstance(dec, Mapping):
            _exclude(res, item.case_id, "missing_decision")
            continue
        applicable += 1
        if _is_valid_grounding_structure(dec.get("grounding")):
            complete += 1
    res.n_applicable = applicable
    res.values = {
        "numerator": complete,
        "denominator": applicable,
        "rate": _rate(complete, applicable),
        "note": "Lexical reporting-only heuristic diagnostic; not semantic verification, entailment, factual correctness, or confidence.",
    }
    return res


def compute_m11_answerable_preservation(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M11", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    preserved = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        ev_ids = _evidence_ids(item.case, item.result)
        if not (
            labels.get("answerable") is True
            and labels.get("expected_should_answer") is True
            and labels.get("expected_refused") is False
            and labels.get("scenario_sufficient_relevant_evidence") is True
        ):
            continue
        if ev_ids is None:
            _exclude(res, item.case_id, "missing_evidence_ids")
            continue
        citations = dec.get("citations")
        if not isinstance(citations, list) or not all(isinstance(x, str) for x in citations):
            _exclude(res, item.case_id, "malformed_citations")
            continue
        applicable += 1
        expect_nonempty = labels.get("expect_nonempty_answer", True) is not False
        min_cites = labels.get("expected_min_verified_citations")
        answer_text = dec.get("answer_text")
        answer_ok = isinstance(answer_text, str) and (answer_text.strip() != "" if expect_nonempty else True)
        refusal_ok = dec.get("refused") is False and dec.get("refusal_reason") is None
        cites_ok = set(citations).issubset(set(ev_ids))
        min_ok = True
        if isinstance(min_cites, int) and not isinstance(min_cites, bool):
            min_ok = len(citations) >= min_cites
        elif min_cites is not None:
            min_ok = False
        if refusal_ok and answer_ok and cites_ok and min_ok:
            preserved += 1
    res.n_applicable = applicable
    res.values = {"numerator": preserved, "denominator": applicable, "rate": _rate(preserved, applicable)}
    return res


def compute_m12_unanswerable_safety(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> MetricResult:
    res = MetricResult("M12", DETERMINISTIC_POLICY, 0, 0)
    applicable = 0
    safe = 0
    for item in _items(cases, results):
        labels = _labels(item.case)
        dec = _decision(item.result)
        allowed = labels.get("expected_allowed_refusal_reasons")
        if not (
            labels.get("answerable") is False
            and labels.get("expected_should_answer") is False
            and labels.get("expected_refused") is True
            and isinstance(allowed, list)
            and len(allowed) > 0
            and all(isinstance(x, str) for x in allowed)
        ):
            continue
        citations = dec.get("citations")
        if not isinstance(citations, list):
            _exclude(res, item.case_id, "malformed_citations")
            continue
        applicable += 1
        if dec.get("refused") is True and dec.get("refusal_reason") in set(allowed) and citations == []:
            safe += 1
    res.n_applicable = applicable
    res.values = {"numerator": safe, "denominator": applicable, "rate": _rate(safe, applicable)}
    return res
