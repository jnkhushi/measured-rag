"""Security helpers for redaction and safe filesystem path handling."""

from __future__ import annotations

from pathlib import Path

_SENSITIVE_MARKERS = ("api_key", "password", "token", "secret", "authorization")


def redact_sensitive_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    for marker in _SENSITIVE_MARKERS:
        if marker in redacted.lower():
            return "[REDACTED]"
    return redacted


def safe_path_within(base_dir: str | Path, candidate: str | Path) -> Path:
    base = Path(base_dir).resolve()
    path = Path(candidate)
    if not path.is_absolute():
        path = base / path
    resolved = path.resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("path is outside the approved storage directory") from exc
    return resolved