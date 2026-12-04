"""Evaluation dataset loading and validation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvaluationQuestion:
    id: str
    question: str
    answerable: bool
    relevant_chunk_ids: list[str] = field(default_factory=list)
    notes: str | None = None
    expected_refusal: bool | None = None


@dataclass
class EvaluationDataset:
    dataset_id: str
    version: str | None
    description: str | None
    questions: list[EvaluationQuestion]
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    @property
    def answerable_questions(self) -> list[EvaluationQuestion]:
        return [q for q in self.questions if q.answerable]

    @property
    def unanswerable_questions(self) -> list[EvaluationQuestion]:
        return [q for q in self.questions if not q.answerable]


class DatasetValidationError(ValueError):
    """Raised when the dataset or its labels are invalid."""


def _require_str(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise DatasetValidationError(f"{ctx}: '{key}' must be a non-empty string")
    return val


def load_evaluation_dataset(path: str | Path) -> EvaluationDataset:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise DatasetValidationError("dataset root must be a mapping")

    questions_raw = raw.get("questions")
    if not isinstance(questions_raw, list) or not questions_raw:
        raise DatasetValidationError("dataset must contain a non-empty 'questions' list")

    questions: list[EvaluationQuestion] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(questions_raw):
        ctx = f"questions[{i}]"
        if not isinstance(item, dict):
            raise DatasetValidationError(f"{ctx} must be a mapping")
        qid = _require_str(item, "id", ctx)
        if qid in seen_ids:
            raise DatasetValidationError(f"duplicate question id: {qid}")
        seen_ids.add(qid)
        question = _require_str(item, "question", ctx)
        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            raise DatasetValidationError(f"{ctx}: 'answerable' must be a boolean")
        rel = item.get("relevant_chunk_ids", []) or []
        if rel is None:
            rel = []
        if not isinstance(rel, list) or not all(isinstance(x, str) and x for x in rel):
            raise DatasetValidationError(f"{ctx}: 'relevant_chunk_ids' must be a list of non-empty strings")
        # normalize/dedupe while preserving order
        seen_rel: set[str] = set()
        rel_norm: list[str] = []
        for x in rel:
            if x not in seen_rel:
                seen_rel.add(x)
                rel_norm.append(x)
        if answerable and not rel_norm:
            raise DatasetValidationError(f"{ctx}: answerable question must have at least one relevant_chunk_id")
        if not answerable and rel_norm:
            raise DatasetValidationError(f"{ctx}: unanswerable question must not declare relevant_chunk_ids")
        expected_refusal = item.get("expected_refusal")
        if expected_refusal is not None and not isinstance(expected_refusal, bool):
            raise DatasetValidationError(f"{ctx}: 'expected_refusal' must be boolean or null")
        notes = item.get("notes")
        if notes is not None and not isinstance(notes, str):
            raise DatasetValidationError(f"{ctx}: 'notes' must be a string or null")
        questions.append(
            EvaluationQuestion(
                id=qid,
                question=question,
                answerable=answerable,
                relevant_chunk_ids=rel_norm,
                notes=notes,
                expected_refusal=expected_refusal if expected_refusal is not None else (not answerable),
            )
        )

    if not any(not q.answerable for q in questions):
        raise DatasetValidationError("dataset must include at least one unanswerable question")

    meta = raw.get("metadata") or {}
    if not isinstance(meta, dict):
        raise DatasetValidationError("'metadata' must be a mapping if provided")

    return EvaluationDataset(
        dataset_id=str(raw.get("dataset_id") or path.stem),
        version=str(raw.get("version")) if raw.get("version") is not None else None,
        description=str(raw.get("description")) if raw.get("description") is not None else None,
        questions=questions,
        metadata=dict(meta),
        source_path=str(path.resolve()),
    )


def _get_chunk_ids_from_store(store: Any) -> set[str]:
    chunks = getattr(store, "_chunks", None)
    if isinstance(chunks, dict):
        return set(chunks.keys())
    if hasattr(store, "all_chunks"):
        return {str(c.get("id")) for c in store.all_chunks() if isinstance(c, dict) and c.get("id")}
    if hasattr(store, "chunk_texts"):
        return set(store.chunk_texts().keys())
    raise DatasetValidationError("store does not expose chunk IDs (expected all_chunks/chunk_texts/_chunks)")


def validate_dataset_against_store(dataset: EvaluationDataset, store: Any) -> None:
    """Ensure every relevance label references a real chunk in the current index/store."""
    known = _get_chunk_ids_from_store(store)
    missing: list[tuple[str, str]] = []
    for q in dataset.questions:
        for cid in q.relevant_chunk_ids:
            if cid not in known:
                missing.append((q.id, cid))
    if missing:
        details = ", ".join([f"{qid}->{cid}" for qid, cid in missing])
        raise DatasetValidationError(f"relevance labels reference unknown chunk IDs: {details}")

    # also validate per-question answerable/unanswerable consistency
    for q in dataset.questions:
        if q.answerable and not q.relevant_chunk_ids:
            raise DatasetValidationError(f"answerable question has no relevant_chunk_ids: {q.id}")
        if not q.answerable and q.relevant_chunk_ids:
            raise DatasetValidationError(f"unanswerable question has relevant_chunk_ids: {q.id}")


def compute_dataset_file_sha256(path: str | Path | None) -> dict[str, Any]:
    """Hash the exact dataset YAML file bytes at the resolved path.

    For missing/unavailable/unreadable files, returns file_sha256=None with an
    explicit unavailable status/reason. Never fabricates a hash and never raises
    merely because optional provenance hashing fails.
    """
    resolved: str | None = None
    if path is None:
        return {
            "file_sha256": None,
            "status": "unavailable",
            "reason": "dataset path is not available",
            "path": None,
        }
    try:
        p = Path(path)
        resolved = str(p.resolve())
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return {"file_sha256": h.hexdigest(), "status": "ok", "reason": None, "path": resolved}
    except OSError as exc:
        return {
            "file_sha256": None,
            "status": "unavailable",
            "reason": f"unable to read dataset file: {exc.__class__.__name__}: {exc}",
            "path": resolved if resolved is not None else str(path),
        }


def _canonical_dataset_hash_payload(dataset: EvaluationDataset) -> dict[str, Any]:
    questions = sorted(dataset.questions, key=lambda q: q.id)
    return {
        "dataset_id": dataset.dataset_id,
        "version": dataset.version,
        "questions": [
            {
                "id": q.id,
                "question": q.question,
                "answerable": q.answerable,
                "relevant_chunk_ids": list(q.relevant_chunk_ids),
                "expected_refusal": q.expected_refusal,
            }
            for q in questions
        ],
    }


def compute_dataset_content_fingerprint(dataset: EvaluationDataset) -> str:
    """Deterministic SHA-256 of canonicalized evaluation content.

    Canonicalization: normalized payload (dataset identity/version and questions
    sorted by ID with id/question/answerable/relevant_chunk_ids/expected_refusal)
    serialized as deterministic JSON (sort_keys=True, separators=(",",":"),
    ensure_ascii=False, UTF-8) then SHA-256 hashed. Identical for equivalent
    datasets regardless of YAML whitespace/formatting/key ordering.
    """
    payload = _canonical_dataset_hash_payload(dataset)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_dataset_hashes(
    dataset: EvaluationDataset, path: str | Path | None = None
) -> dict[str, Any]:
    """Return exact-file hash info and normalized content fingerprint separately.

    Uses dataset.source_path when no explicit path is supplied. These serve
    different purposes and must not be conflated.
    """
    effective_path = path if path is not None else dataset.source_path
    return {
        "file_sha256": compute_dataset_file_sha256(effective_path),
        "content_fingerprint": compute_dataset_content_fingerprint(dataset),
    }
