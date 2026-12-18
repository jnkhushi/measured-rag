"""Isolated PDF text-extraction worker (run as a separate, short-lived process).

Started by :mod:`measured_rag.visitor_pdf` with ``python -I <this file>``. It
reads one PDF from stdin, extracts text with pypdf under tightened resource
limits, and writes one JSON object to stdout. It never opens, reads or writes
any file, never touches the network, and imports nothing from this project, so
a hostile PDF that crashes or exhausts this process cannot affect the app.

Arguments: max_pages max_chars max_input_bytes mem_limit_bytes cpu_seconds
"""

from __future__ import annotations

import io
import json
import sys


def _emit(payload: dict) -> None:
    sys.stdout.buffer.write(json.dumps(payload, ensure_ascii=True).encode("ascii"))
    sys.stdout.buffer.flush()


def _apply_os_limits(mem_limit: int, cpu_seconds: int) -> None:
    """POSIX only (Streamlit Community Cloud runs Linux); no-op elsewhere."""
    try:
        import resource
    except ImportError:  # Windows: the parent's wall-clock timeout still applies.
        return
    for name, value in (
        ("RLIMIT_AS", mem_limit),
        ("RLIMIT_CPU", cpu_seconds),
        ("RLIMIT_FSIZE", 0),  # no file may be written (pipes are unaffected)
        ("RLIMIT_CORE", 0),
    ):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass


def main(argv: list[str]) -> int:
    try:
        max_pages, max_chars, max_input, mem_limit, cpu_seconds = (int(a) for a in argv[1:6])
    except Exception:
        _emit({"ok": False, "error": "internal"})
        return 2
    _apply_os_limits(mem_limit, cpu_seconds)

    data = sys.stdin.buffer.read(max_input + 1)
    if len(data) > max_input:
        _emit({"ok": False, "error": "too_large"})
        return 0

    try:
        import pypdf
        from pypdf.errors import FileNotDecryptedError, PdfReadError
    except Exception:
        _emit({"ok": False, "error": "unavailable"})
        return 0

    limits = {
        "maximum_declared_stream_length": 20_000_000,
        "zlib_maximum_output_length": 20_000_000,
        "lzw_maximum_output_length": 20_000_000,
        "run_length_maximum_output_length": 20_000_000,
        "brotli_maximum_output_length": 20_000_000,
        "array_based_stream_maximum_output_length": 20_000_000,
        "image_maximum_buffer_size": 20_000_000,
        "embedded_files_maximum_count": 0,
        "embedded_files_maximum_output_length": 0,
        "stream_decoding_work_maximum_length": 60_000_000,
        "xfa_decoding_work_maximum_length": 10_000_000,
        "page_tree_maximum_page_entries": 100_000,
    }
    try:
        with pypdf.apply_configuration(**limits):
            reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                # Only PDFs that open with an empty user password are accepted.
                try:
                    if not reader.decrypt(""):
                        _emit({"ok": False, "error": "encrypted"})
                        return 0
                except Exception:
                    _emit({"ok": False, "error": "encrypted"})
                    return 0
            page_count = len(reader.pages)
            pages: list[str] = []
            used = 0
            truncated_chars = False
            for i in range(min(page_count, max_pages)):
                try:
                    text = reader.pages[i].extract_text() or ""
                except FileNotDecryptedError:
                    _emit({"ok": False, "error": "encrypted"})
                    return 0
                except Exception:
                    text = ""  # one unreadable page does not reject the document
                remaining = max_chars - used
                if len(text) > remaining:
                    text = text[:remaining]
                    truncated_chars = True
                pages.append(text)
                used += len(text)
                if used >= max_chars:
                    truncated_chars = True
                    break
    except MemoryError:
        _emit({"ok": False, "error": "too_complex"})
        return 0
    except FileNotDecryptedError:
        _emit({"ok": False, "error": "encrypted"})
        return 0
    except (PdfReadError, Exception):
        _emit({"ok": False, "error": "malformed"})
        return 0

    _emit(
        {
            "ok": True,
            "page_count": page_count,
            "pages": pages,
            "truncated_pages": page_count > max_pages,
            "truncated_chars": truncated_chars,
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
