"""Structured, privacy-conscious observability helpers for Measured RAG."""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from collections.abc import Mapping
from typing import Any

from measured_rag.security import redact_sensitive_text

_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "measured_rag_request_id", default=None
)


def new_request_id() -> str:
    return uuid.uuid4().hex


def get_request_id() -> str | None:
    return _REQUEST_ID.get()


def set_request_id(request_id: str) -> contextvars.Token[str | None]:
    return _REQUEST_ID.set(request_id)


def reset_request_context(token: contextvars.Token[str | None]) -> None:
    _REQUEST_ID.reset(token)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    return value


def emit_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    request_id: str | None = None,
    stage: str | None = None,
    outcome: str | None = None,
    duration_ms: float | None = None,
    **fields: Any,
) -> None:
    payload: dict[str, Any] = {
        "event": event,
        "timestamp": time.time(),
        "level": logging.getLevelName(level),
        "logger": logger.name,
    }
    resolved_request_id = request_id if request_id is not None else get_request_id()
    if resolved_request_id is not None:
        payload["request_id"] = resolved_request_id
    if stage is not None:
        payload["stage"] = stage
    if outcome is not None:
        payload["outcome"] = outcome
    if duration_ms is not None:
        payload["duration_ms"] = max(0.0, float(duration_ms))
    for key, value in fields.items():
        payload[key] = _sanitize_value(value)
    logger.log(level, json.dumps(payload, sort_keys=True))