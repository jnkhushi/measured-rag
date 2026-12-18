"""Reusable file validation utilities for Phase 2 (M2.2).

Security-focused. Stdlib-only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from measured_rag.security import safe_path_within

SUPPORTED_EXTENSIONS = {".txt", ".md", ".yaml", ".yml", ".json"}
DEFAULT_MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


@dataclass
class ValidationResult:
    valid: bool
    filename: str = ""
    file_type: str = ""
    file_size: int = 0
    reason: str = ""


def validate_filename(filename: str) -> ValidationResult:
    if not filename or not isinstance(filename, str):
        return ValidationResult(valid=False, reason="filename is required")
    name = filename.strip()
    if not name:
        return ValidationResult(valid=False, reason="filename is empty")
    if "/" in name or "\\" in name:
        return ValidationResult(valid=False, reason="path separators not allowed")
    if name in (".", ".."):
        return ValidationResult(valid=False, reason="invalid filename")
    if "\x00" in name:
        return ValidationResult(valid=False, reason="null byte in filename")
    stem = Path(name).stem.upper()
    if stem in _RESERVED_NAMES:
        return ValidationResult(valid=False, reason="reserved filename")
    if len(name) > 255:
        return ValidationResult(valid=False, reason="filename too long")
    return ValidationResult(valid=True, filename=name)


def validate_path(base_dir: str | Path, candidate: str | Path) -> ValidationResult:
    try:
        resolved = safe_path_within(base_dir, candidate)
    except (ValueError, OSError) as exc:
        return ValidationResult(valid=False, reason=str(exc))
    if not resolved.exists():
        return ValidationResult(valid=False, reason="file does not exist")
    if not resolved.is_file():
        return ValidationResult(valid=False, reason="not a regular file")
    # symlink check
    if resolved.is_symlink():
        real = resolved.resolve()
        base = Path(base_dir).resolve()
        try:
            real.relative_to(base)
        except ValueError:
            return ValidationResult(valid=False, reason="symlink escapes storage root")
    return ValidationResult(valid=True, filename=resolved.name)


def validate_file_size(path: str | Path, max_size: int = DEFAULT_MAX_FILE_SIZE) -> ValidationResult:
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return ValidationResult(valid=False, reason=f"cannot stat file: {exc}")
    if size == 0:
        return ValidationResult(valid=False, reason="file is empty")
    if size > max_size:
        return ValidationResult(valid=False, reason=f"file exceeds maximum size ({max_size} bytes)")
    return ValidationResult(valid=True, file_size=size)


def validate_file_type(path: str | Path) -> ValidationResult:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidationResult(valid=False, reason=f"unsupported file type: {ext}")
    # basic content check: try reading first bytes
    try:
        with p.open("rb") as f:
            header = f.read(64)
    except OSError as exc:
        return ValidationResult(valid=False, reason=f"cannot read file: {exc}")
    if len(header) == 0:
        return ValidationResult(valid=False, reason="file is empty")
    return ValidationResult(valid=True, file_type=ext)


def validate_file(
    base_dir: str | Path,
    candidate: str | Path,
    max_size: int = DEFAULT_MAX_FILE_SIZE,
) -> ValidationResult:
    # filename validation (if candidate is a bare filename)
    if isinstance(candidate, str) and ("/" not in candidate and "\\" not in candidate):
        fn_result = validate_filename(candidate)
        if not fn_result.valid:
            return fn_result
    # path validation
    path_result = validate_path(base_dir, candidate)
    if not path_result.valid:
        return path_result
    resolved = safe_path_within(base_dir, candidate)
    # size check
    size_result = validate_file_size(resolved, max_size)
    if not size_result.valid:
        return size_result
    # type check
    type_result = validate_file_type(resolved)
    if not type_result.valid:
        return type_result
    return ValidationResult(
        valid=True,
        filename=resolved.name,
        file_type=type_result.file_type,
        file_size=size_result.file_size,
    )
