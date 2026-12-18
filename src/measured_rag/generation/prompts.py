"""Prompt templates and evidence formatting for grounded generation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from measured_rag.domain.entities import RankedResult


def _source_label(meta: Mapping[str, Any], chunk_id: str) -> str:
    prov = meta.get("provenance") or meta.get("source_provenance")
    if isinstance(prov, Mapping):
        prov_info = prov.get("provenance") if isinstance(prov.get("provenance"), Mapping) else prov
        if isinstance(prov_info, Mapping):
            title = prov_info.get("title") or prov_info.get("source_title")
            url = prov_info.get("source_url")
            if title and url:
                return f"{title} ({url})"
            if title:
                return str(title)
            if url:
                return str(url)
    for key in ("source_title", "title", "source_url"):
        val = meta.get(key)
        if val:
            return str(val)
    doc_id = meta.get("document_id")
    if doc_id:
        return str(doc_id)
    return chunk_id


def format_context(results: Iterable[RankedResult], chunk_texts: Mapping[str, str]) -> str:
    blocks: list[str] = []
    for r in results:
        text = chunk_texts.get(r.chunk_id, "")
        meta = r.metadata or {}
        src = _source_label(meta, r.chunk_id)
        doc_id = meta.get("document_id")
        url = meta.get("source_url")
        prov = meta.get("provenance") or meta.get("source_provenance")
        if url is None and isinstance(prov, Mapping):
            pinfo = prov.get("provenance") if isinstance(prov.get("provenance"), Mapping) else prov
            if isinstance(pinfo, Mapping):
                url = pinfo.get("source_url")
        extras = []
        if doc_id:
            extras.append(f"document_id={doc_id}")
        if url:
            extras.append(f"url={url}")
        extra_str = (" " + " ".join(extras)) if extras else ""
        blocks.append(
            f"[chunk_id={r.chunk_id} rank={r.rank} score={float(r.score):.4f} source={src}{extra_str}]\n{text}"
        )
    return "\n\n".join(blocks)


def format_evidence(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Format structured evidence items (with text/metadata/provenance) for prompts."""
    blocks: list[str] = []
    for ev in evidence:
        cid = ev.get("chunk_id") or ev.get("id") or ""
        meta = ev.get("metadata") or {}
        if not isinstance(meta, Mapping):
            meta = {}
        src = _source_label({**dict(meta), "provenance": ev.get("provenance")}, str(cid))
        doc_id = ev.get("document_id") or meta.get("document_id")
        prov = ev.get("provenance") or meta.get("provenance")
        url = meta.get("source_url")
        if url is None and isinstance(prov, Mapping):
            pinfo = prov.get("provenance") if isinstance(prov.get("provenance"), Mapping) else prov
            if isinstance(pinfo, Mapping):
                url = pinfo.get("source_url")
        extras = []
        if doc_id:
            extras.append(f"document_id={doc_id}")
        if url:
            extras.append(f"url={url}")
        extra_str = (" " + " ".join(extras)) if extras else ""
        rank = ev.get("rank", "?")
        score = ev.get("score", 0.0)
        try:
            score_str = f"{float(score):.4f}"
        except Exception:
            score_str = str(score)
        text = ev.get("text", "")
        blocks.append(
            f"[chunk_id={cid} rank={rank} score={score_str} source={src}{extra_str}]\n{text}"
        )
    return "\n\n".join(blocks)


def build_grounded_prompt(question: str, context: str) -> str:
    return (
        "You are a cybersecurity assistant. Answer the question using ONLY the provided context. "
        "If the context is insufficient or does not support the question, explicitly state that the answer "
        "is not supported by the provided context and do not guess. "
        "Cite chunk_ids for every supported claim.\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )
