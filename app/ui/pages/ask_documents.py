"""Ask Documents page."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import streamlit as st

from app.ui.data import (
    app_document_paths,
    app_index_status,
    corpus_label,
    index_status,
    is_read_only,
    load_app_document_store,
    load_app_paths,
    load_store,
)
from app.ui.theme import fmt_metric, section_title, status_pill
from measured_rag.config.settings import get_settings
from measured_rag.config.validation import validate_app_configuration
from measured_rag.generation.base import (
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from measured_rag.indexing.local_store import LocalVectorStoreError
from measured_rag.observability import emit_event, get_logger, new_request_id

_ERROR_MESSAGES = {
    "empty_query": "Enter a question to retrieve grounded evidence.",
    "provider_timeout": "The provider timed out. No answer was generated.",
    "provider_unavailable": "The provider is unavailable. No answer was generated.",
    "provider_response": "The provider returned a malformed or invalid response. No answer was generated.",
    "retrieval_failure": "Retrieval failed. No answer was generated.",
    "invalid_configuration": "The application configuration is invalid. No answer was generated.",
    "unexpected": "An unexpected application error occurred. No answer was generated.",
}


def classify_query_error(exc: Exception) -> tuple[str, str]:
    """Map an exception to a non-sensitive UI error category and message."""
    if isinstance(exc, ProviderTimeoutError):
        return "provider_timeout", _ERROR_MESSAGES["provider_timeout"]
    if isinstance(exc, ProviderUnavailableError):
        return "provider_unavailable", _ERROR_MESSAGES["provider_unavailable"]
    if isinstance(exc, ProviderResponseError):
        return "provider_response", _ERROR_MESSAGES["provider_response"]
    if isinstance(exc, LocalVectorStoreError):
        return "retrieval_failure", _ERROR_MESSAGES["retrieval_failure"]
    if isinstance(exc, (ValueError, TypeError, FileNotFoundError, OSError)):
        return "invalid_configuration", _ERROR_MESSAGES["invalid_configuration"]
    return "unexpected", _ERROR_MESSAGES["unexpected"]

STRATEGY_LABELS = {
    "Dense": "dense",
    "BM25": "bm25",
    "Hybrid RRF": "hybrid_rrf",
}

_CANONICAL_REFUSAL_REASONS = {
    "no_evidence",
    "insufficient_relevant_evidence",
    "insufficient_evidence",
}
_UNSUPPORTED_MARKERS = (
    "answer is not supported by the provided context",
    "not supported by the provided context",
    "insufficient to answer the question",
)
_RELIABILITY_NOTE = (
    "Reliability diagnostics are lexical heuristics (not semantic verification, "
    "not proof of factual correctness, and not confidence scores). "
    "Valid citation IDs do not prove that the answer is supported."
)


def _clear_answer() -> None:
    for k in ("ask_result", "ask_error", "ask_error_type"):
        st.session_state.pop(k, None)


def _answer_metadata(result: Mapping[str, Any] | None, artifact: Any) -> dict[str, Any]:
    meta: Any = None
    if artifact is not None:
        meta = getattr(artifact, "answer_metadata", None)
    if not isinstance(meta, Mapping) and isinstance(result, Mapping):
        meta = result.get("answer_metadata")
    return dict(meta) if isinstance(meta, Mapping) else {}


def _coerce_refusal_value(value: Any) -> tuple[bool, bool]:
    """Return (has_explicit_bool, value)."""
    if isinstance(value, bool):
        return True, value
    return False, False


def derive_refusal_state(
    result: Mapping[str, Any] | None,
    answer_meta: Mapping[str, Any] | None,
    answer_text: str,
) -> tuple[bool, str | None]:
    """Derive UI refusal state from normalized fields with guarded legacy fallbacks.

    Normalized refusal fields are primary. Lexical relevance is never a refusal rule.
    Legacy fallbacks apply only when no explicit normalized refusal field is present.
    """
    res = result if isinstance(result, Mapping) else {}
    meta = answer_meta if isinstance(answer_meta, Mapping) else {}

    has_meta_refused, meta_refused = _coerce_refusal_value(meta.get("refused"))
    has_result_refused, result_refused = _coerce_refusal_value(res.get("refused"))
    has_explicit = has_meta_refused or has_result_refused

    raw_reason = meta.get("refusal_reason")
    if raw_reason is None and isinstance(res.get("refusal_reason"), str):
        raw_reason = res.get("refusal_reason")
    reason = raw_reason if isinstance(raw_reason, str) and raw_reason in _CANONICAL_REFUSAL_REASONS else None

    if has_explicit:
        refused = meta_refused if has_meta_refused else result_refused
        if refused and reason is None and isinstance(raw_reason, str) and raw_reason in _CANONICAL_REFUSAL_REASONS:
            reason = raw_reason
        return refused, (reason if refused else None)

    # Legacy fallback: no explicit normalized refusal field present.
    if isinstance(raw_reason, str) and raw_reason in _CANONICAL_REFUSAL_REASONS:
        return True, raw_reason

    text = (answer_text or "").lower()
    if any(marker in text for marker in _UNSUPPORTED_MARKERS):
        return True, "insufficient_relevant_evidence"

    return False, None


def format_reliability_diagnostics(
    answer_meta: Mapping[str, Any] | None,
) -> list[tuple[str, str]]:
    """Build concise, optional reliability diagnostics lines.

    Returns an empty list when no supported diagnostic metadata is available.
    Never includes generator_raw/normalized_raw or full internal payloads.
    """
    meta = answer_meta if isinstance(answer_meta, Mapping) else {}
    lines: list[tuple[str, str]] = []

    relevance = meta.get("relevance")
    if isinstance(relevance, Mapping):
        relevant = relevance.get("relevant")
        reason = relevance.get("reason")
        parts: list[str] = []
        if isinstance(relevant, bool):
            parts.append(f"relevant={str(relevant).lower()}")
        if isinstance(reason, str) and reason:
            parts.append(f"reason={reason}")
        for key in ("overlap_count", "max_overlap"):
            val = relevance.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                parts.append(f"{key}={val}")
        terms = relevance.get("question_terms")
        if isinstance(terms, list):
            parts.append(f"question_terms={len(terms)}")
        if parts:
            lines.append(("Relevance", "Lexical heuristic diagnostic: " + ", ".join(parts)))

    cv = meta.get("citation_validation")
    if isinstance(cv, Mapping):
        parts = []
        valid = cv.get("valid_citations")
        invalid = cv.get("invalid_citations")
        duplicates = cv.get("duplicate_citations")
        claimed = cv.get("claimed_citations")
        if isinstance(valid, list):
            parts.append(f"verified/effective={len(valid)}")
        if isinstance(claimed, list):
            parts.append(f"claimed={len(claimed)}")
        if isinstance(invalid, list):
            parts.append(f"invalid={len(invalid)}")
        if isinstance(duplicates, list):
            parts.append(f"duplicates={len(duplicates)}")
        missing = cv.get("missing_citations")
        if isinstance(missing, bool):
            parts.append(f"missing={str(missing).lower()}")
        if parts:
            lines.append(
                (
                    "Citation validation",
                    "Deterministic diagnostic (verified/effective IDs shown as citations; "
                    "invalid/duplicate IDs are not effective citations): " + ", ".join(parts),
                )
            )

    grounding = meta.get("grounding")
    if isinstance(grounding, Mapping):
        parts = []
        grounded = grounding.get("grounded")
        reason = grounding.get("reason")
        if isinstance(grounded, bool):
            parts.append(f"grounded={str(grounded).lower()}")
        if isinstance(reason, str) and reason:
            parts.append(f"reason={reason}")
        if isinstance(grounding.get("heuristic"), bool):
            parts.append(f"heuristic={str(grounding.get('heuristic')).lower()}")
        for key in ("support_overlap", "max_support_overlap"):
            val = grounding.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                parts.append(f"{key}={val}")
        if parts:
            lines.append(("Grounding", "Lexical heuristic diagnostic (reporting-only): " + ", ".join(parts)))

    selected = meta.get("selected_chunk_ids")
    if isinstance(selected, list):
        shown = [str(cid) for cid in selected if cid is not None]
        if shown:
            preview = ", ".join(shown[:5])
            suffix = " ..." if len(shown) > 5 else ""
            lines.append(("Selected chunk IDs", f"Verified/selected citation IDs: {preview}{suffix}"))

    return lines


SOURCE_EVALUATION = "Evaluation corpus (read-only)"
SOURCE_UPLOADS = "My uploaded documents"
SOURCES = (SOURCE_EVALUATION, SOURCE_UPLOADS)


def resolve_query_source(source: str, paths: Any) -> tuple[Any, Any, Any]:
    """Return (index_path, status_fn, load_fn) for the selected corpus.

    Evaluation corpus: the configured evaluation index (read-only copy, never
    written by the UI). Uploaded documents: the application-managed index,
    read under its own lock. The two are never mixed or substituted.
    """
    # Public read-only demo: only the evaluation corpus exists; uploads are never read.
    if source == SOURCE_UPLOADS and not is_read_only(paths):
        app_paths = app_document_paths(paths.repo_root)
        return (
            app_paths.index_path,
            lambda: app_index_status(app_paths),
            lambda: load_app_document_store(app_paths),
        )
    return (
        paths.index_path,
        lambda: index_status(paths.index_path),
        lambda: load_store(paths.index_path),
    )


def render() -> None:
    paths = load_app_paths()
    if is_read_only(paths):
        source = SOURCE_EVALUATION
        st.caption(
            f"Public read-only demo · searching the {corpus_label(paths)}. "
            "Uploaded documents are not available."
        )
    else:
        source = st.radio(
            "Search",
            SOURCES,
            index=0,
            horizontal=True,
            key="ask_source",
            on_change=_clear_answer,
            help="The evaluation corpus is read-only. Uploaded documents are managed on the Document Management page.",
        )
    query_index_path, status_fn, load_fn = resolve_query_source(source, paths)
    status = status_fn()

    if source == SOURCE_UPLOADS and status.get("loadable") and not status.get("chunk_count"):
        st.info("No uploaded documents yet. Upload documents on the Document Management page.")
        return

    if not status.get("loadable"):
        st.error(status.get("error") or "Index unavailable.")
        if status.get("is_temp_path"):
            st.warning(
                "Configured index is in a TEMP location and cannot be loaded. "
                "The UI will not silently create a replacement index. Point configuration to an available index to ask questions."
            )
        st.info("Question answering requires an available, compatible local index.")
        return

    st.markdown(
        f'<div class="small-note">{status_pill("Index ready", "ok")} &nbsp; '
        f"<code>{status.get('configured_path')}</code> · {status.get('embedding_model_id')} "
        f"({status.get('embedding_dimension')}d) · {status.get('chunk_count')} chunks</div>",
        unsafe_allow_html=True,
    )

    section_title("Query")
    with st.form("ask_form", clear_on_submit=False):
        question = st.text_area(
            "Question",
            placeholder="Ask a question grounded in the indexed corpus…",
            height=120,
            label_visibility="collapsed",
        )
        t1, t2, t3, t4 = st.columns([2.2, 1.2, 0.8, 0.8])
        with t1:
            st.markdown('<div class="small-note">Retrieval strategy</div>', unsafe_allow_html=True)
            strategy_label = st.selectbox(
                "Retrieval strategy",
                list(STRATEGY_LABELS.keys()),
                index=2,
                label_visibility="collapsed",
            )
        with t2:
            st.markdown('<div class="small-note">Top K</div>', unsafe_allow_html=True)
            top_k = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1, label_visibility="collapsed")
        with t3:
            st.markdown('<div class="small-note">&nbsp;</div>', unsafe_allow_html=True)
            run = st.form_submit_button("Ask", type="primary", use_container_width=True)
        with t4:
            st.markdown('<div class="small-note">&nbsp;</div>', unsafe_allow_html=True)
            clear = st.form_submit_button("Clear", use_container_width=True)

    if clear:
        _clear_answer()
        st.rerun()

    if run:
        _clear_answer()
        q = (question or "").strip()
        if not q:
            st.warning("Enter a question to retrieve grounded evidence.")
        else:
            strategy = STRATEGY_LABELS[strategy_label]
            request_id = new_request_id()
            validation_started = time.perf_counter()
            validation = validate_app_configuration(
                settings=get_settings(),
                index_path=query_index_path,
                strategy=strategy,
                top_k=int(top_k),
            )
            emit_event(
                get_logger(__name__),
                "configuration_validation_completed",
                request_id=request_id,
                stage="configuration_validation",
                outcome="success" if validation.ok else "invalid_configuration",
                duration_ms=(time.perf_counter() - validation_started) * 1000.0,
                issue_count=len(validation.issues),
            )
            if not validation.ok:
                st.session_state["ask_error"] = "Invalid configuration: " + "; ".join(validation.messages)
                st.session_state["ask_error_type"] = "invalid_configuration"
            else:
                try:
                    from measured_rag.pipeline.local import run_local_query

                    with st.spinner(f"Retrieving with {strategy_label} and generating grounded answer…"):
                        # P3.2: one consistent, detached snapshot of the selected corpus;
                        # retrieval runs on it (uploads: captured under the app lock).
                        snapshot, snapshot_err = load_fn()
                        if snapshot is None:
                            raise LocalVectorStoreError(snapshot_err or "index unavailable")
                        result = run_local_query(
                            q,
                            strategy=strategy,
                            store=snapshot,
                            top_k=int(top_k),
                            request_id=request_id,
                        )
                    st.session_state["ask_result"] = {
                        "question": q,
                        "strategy_label": strategy_label,
                        "strategy": strategy,
                        "result": result,
                    }
                except Exception as exc:
                    category, message = classify_query_error(exc)
                    st.session_state["ask_error"] = message
                    st.session_state["ask_error_type"] = category

    if st.session_state.get("ask_error"):
        st.error(f"Query failed: {st.session_state['ask_error']}")

    payload = st.session_state.get("ask_result")
    if not payload:
        st.info(
            "Submit a question to retrieve evidence and generate a grounded answer. "
            "Responses are based only on retrieved context; unsupported questions are refused."
        )
        return

    payload_map = payload if isinstance(payload, Mapping) else {}
    raw_result = payload_map.get("result")
    result: dict[str, Any] = dict(raw_result) if isinstance(raw_result, Mapping) else {}
    artifact = result.get("artifact")
    answer_meta = _answer_metadata(result, artifact)
    answer_text = str(result.get("answer") or "")
    raw_citations = result.get("citations")
    citations = list(raw_citations) if isinstance(raw_citations, (list, tuple)) else []

    refused_flag, refusal_reason = derive_refusal_state(result, answer_meta, answer_text)

    meas_raw = result.get("measurements")
    if not isinstance(meas_raw, Mapping):
        meas_raw = getattr(artifact, "measurements", {}) if artifact is not None else {}
    meas = dict(meas_raw) if isinstance(meas_raw, Mapping) else {}
    topk_actual = meas.get("top_k", "")
    strategy_label = payload_map.get("strategy_label") or payload_map.get("strategy") or "—"

    # Response
    section_title("Response")
    st.markdown(
        f'<div class="small-note">Strategy: <b>{strategy_label}</b> · Top K: <b>{topk_actual}</b>'
        f' · Retrieved: <b>{meas.get("retrieved_count", "—")}</b></div>',
        unsafe_allow_html=True,
    )
    if refused_flag:
        st.markdown(
            f'<div style="margin:0.4rem 0;">{status_pill("Unsupported / refused", "bad")}</div>',
            unsafe_allow_html=True,
        )
        if refusal_reason:
            st.warning(f"Answer not supported by retrieved evidence. Reason: `{refusal_reason}`")
        else:
            st.warning("Answer not supported by retrieved evidence.")
        if citations:
            st.caption(
                "Retrieved evidence/citations are shown below for transparency; no supported answer is claimed."
            )
    else:
        st.markdown(
            f'<div style="margin:0.4rem 0;">{status_pill("Grounded answer", "ok")}</div>',
            unsafe_allow_html=True,
        )
        st.success("Answer generated from retrieved evidence.")

    st.markdown('<div class="mr-surface" style="margin-top:0.4rem;">', unsafe_allow_html=True)
    st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.35rem;">Answer</div>', unsafe_allow_html=True)
    st.write(answer_text or "—")
    st.markdown("</div>", unsafe_allow_html=True)

    # Citations
    st.markdown('<div style="margin-top:0.75rem;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.25rem;">Citations</div>', unsafe_allow_html=True)
    if citations:
        st.code(", ".join(str(c) for c in citations))
        st.caption("Displayed citations are verified/effective IDs only; valid citation IDs do not prove that the answer is supported.")
    else:
        st.caption("No citations returned.")

    diagnostics = format_reliability_diagnostics(answer_meta)
    if diagnostics:
        with st.expander("Reliability diagnostics (heuristic)", expanded=False):
            st.caption(_RELIABILITY_NOTE)
            for label, detail in diagnostics:
                st.markdown(f"**{label}**  \n{detail}")

    # Evidence
    evidence = result.get("evidence") or []
    section_title(f"Retrieved evidence ({len(evidence)})")
    if not evidence:
        st.info("No evidence retrieved.")
    for ev in evidence:
        cid = ev.get("chunk_id")
        rank = ev.get("rank")
        score = ev.get("score")
        doc = ev.get("document_id")
        src = ev.get("source_strategy")
        score_str = fmt_metric(score, 4)
        header = f"#{rank}  ·  {cid}  ·  score {score_str}  ·  {src}  ·  doc {doc}"
        with st.expander(header, expanded=(rank == 1)):
            meta = ev.get("metadata") or {}
            prov = ev.get("provenance")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.25rem;">Retrieval</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="mr-kv">'
                    + f'<div class="k">Chunk ID</div><div class="v"><code>{cid}</code></div>'
                    + f'<div class="k">Document</div><div class="v">{doc or "—"}</div>'
                    + f'<div class="k">Rank</div><div class="v">{rank}</div>'
                    + f'<div class="k">Score</div><div class="v">{score_str}</div>'
                    + f'<div class="k">Strategy</div><div class="v">{src or "—"}</div>'
                    + "</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown('<div class="mr-kpi-label" style="margin-bottom:0.25rem;">Chunk position</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="mr-kv">'
                    + f'<div class="k">Chunk index</div><div class="v">{meta.get("chunk_index", "—")}</div>'
                    + f'<div class="k">Start char</div><div class="v">{meta.get("start_char", "—")}</div>'
                    + f'<div class="k">End char</div><div class="v">{meta.get("end_char", "—")}</div>'
                    + "</div>",
                    unsafe_allow_html=True,
                )
            st.markdown('<div class="mr-kpi-label" style="margin:0.5rem 0 0.2rem 0;">Provenance</div>', unsafe_allow_html=True)
            if is_read_only(paths) and isinstance(prov, Mapping):
                # Public demo: show provenance, not storage locations.
                prov = {k: v for k, v in prov.items() if k != "local_path"}
                if isinstance(prov.get("metadata"), Mapping):
                    prov["metadata"] = {k: v for k, v in prov["metadata"].items() if k != "local_path"}
            st.json(prov if prov is not None else {"note": "No provenance record available in store for this document."})
            st.markdown('<div class="mr-kpi-label" style="margin:0.35rem 0 0.2rem 0;">Chunk text</div>', unsafe_allow_html=True)
            st.code(ev.get("text") or "", language="markdown")

    # Measurements
    if meas:
        section_title("Technical details")
        with st.expander("Retrieval & run measurements", expanded=False):
            m1, m2, m3 = st.columns(3)
            m1.metric("Retrieval latency", f"{fmt_metric(meas.get('retrieval_latency_ms'))} ms")
            m2.metric("End-to-end latency", f"{fmt_metric(meas.get('end_to_end_latency_ms'))} ms")
            m3.metric("Retrieved", meas.get("retrieved_count", "—"))
            st.json(meas)

    st.caption("Citations and answers are derived from retrieved evidence only; this UI does not invent citations or answers.")

