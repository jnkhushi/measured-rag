"""Tests for file validation (M2.2)."""

import os
import tempfile
from pathlib import Path

import pytest

from measured_rag.file_validation import (
    SUPPORTED_EXTENSIONS,
    validate_file,
    validate_file_size,
    validate_file_type,
    validate_filename,
    validate_path,
)


def test_supported_extensions():
    assert ".txt" in SUPPORTED_EXTENSIONS
    assert ".md" in SUPPORTED_EXTENSIONS


def test_validate_filename_valid():
    r = validate_filename("doc.txt")
    assert r.valid is True
    assert r.filename == "doc.txt"


def test_validate_filename_empty():
    assert validate_filename("").valid is False
    assert validate_filename("   ").valid is False


def test_validate_filename_path_separators():
    assert validate_filename("a/b.txt").valid is False
    assert validate_filename("a\\b.txt").valid is False


def test_validate_filename_reserved():
    assert validate_filename("CON.txt").valid is False
    assert validate_filename("NUL").valid is False


def test_validate_filename_too_long():
    assert validate_filename("a" * 256 + ".txt").valid is False


def test_validate_filename_null_byte():
    assert validate_filename("a\x00.txt").valid is False


def test_validate_path_traversal():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "safe.txt").write_text("hello")
        r = validate_path(base, "../etc/passwd")
        assert r.valid is False


def test_validate_path_absolute_outside():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        r = validate_path(base, "/etc/passwd")
        assert r.valid is False


def test_validate_path_missing_file():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        r = validate_path(base, "nonexistent.txt")
        assert r.valid is False


def test_validate_path_valid():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "doc.txt").write_text("hello")
        r = validate_path(base, "doc.txt")
        assert r.valid is True


def test_validate_file_size_empty():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "empty.txt"
        p.write_text("")
        r = validate_file_size(p)
        assert r.valid is False
        assert "empty" in r.reason


def test_validate_file_size_over_limit():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "big.txt"
        p.write_bytes(b"x" * 100)
        r = validate_file_size(p, max_size=50)
        assert r.valid is False
        assert "exceeds" in r.reason


def test_validate_file_size_ok():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "small.txt"
        p.write_text("hello")
        r = validate_file_size(p)
        assert r.valid is True
        assert r.file_size == 5


def test_validate_file_type_unsupported():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "doc.pdf"
        p.write_text("hello")
        r = validate_file_type(p)
        assert r.valid is False
        assert "unsupported" in r.reason


def test_validate_file_type_ok():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "doc.txt"
        p.write_text("hello")
        r = validate_file_type(p)
        assert r.valid is True
        assert r.file_type == ".txt"


def test_validate_file_type_empty():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "empty.txt"
        p.write_text("")
        r = validate_file_type(p)
        assert r.valid is False


def test_validate_file_full_valid():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "doc.txt").write_text("hello world")
        r = validate_file(base, "doc.txt")
        assert r.valid is True
        assert r.filename == "doc.txt"
        assert r.file_type == ".txt"
        assert r.file_size == 11


def test_validate_file_unsupported_ext():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "doc.pdf").write_text("hello")
        r = validate_file(base, "doc.pdf")
        assert r.valid is False


def test_validate_file_empty():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "empty.txt").write_text("")
        r = validate_file(base, "empty.txt")
        assert r.valid is False


def test_validate_file_traversal():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        r = validate_file(base, "../etc/passwd")
        assert r.valid is False


def test_no_filesystem_writes_during_validation():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "doc.txt").write_text("hello")
        before = set(os.listdir(base))
        validate_file(base, "doc.txt")
        after = set(os.listdir(base))
        assert before == after


def test_symlink_escape():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        base.mkdir()
        outside = Path(td) / "outside.txt"
        outside.write_text("secret")
        link = base / "link.txt"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlink not supported")
        r = validate_path(base, "link.txt")
        assert r.valid is False
