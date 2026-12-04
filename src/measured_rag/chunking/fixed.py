"""Fixed-size baseline chunker (M1, boundary-aware).

Splits on character windows close to chunk_size while preferring sentence
boundaries, then whitespace boundaries. Never splits words. Chunk sizes may
deviate slightly from the configured size to preserve boundaries and valid
overlap; start/end offsets always match the exact source slice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from measured_rag.domain.entities import Chunk, Document

from .base import Chunker

if TYPE_CHECKING:
    from measured_rag.config.settings import AppSettings


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'\u2019-"


def _is_mid_word(text: str, idx: int) -> bool:
    n = len(text)
    if idx <= 0 or idx >= n:
        return False
    return _is_word_char(text[idx - 1]) and _is_word_char(text[idx])


@dataclass
class FixedSizeChunker(Chunker):
    chunk_size: int = 500
    chunk_overlap: int = 50

    @classmethod
    def from_settings(cls, settings: AppSettings) -> FixedSizeChunker:
        return cls(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")

    def _find_sentence_end(self, text: str, start: int, target_end: int, min_end: int) -> int | None:
        # Prefer sentence-ending punctuation/newline boundaries near target_end.
        for i in range(target_end, min_end - 1, -1):
            if i <= start or _is_mid_word(text, i):
                continue
            prev = text[i - 1]
            if prev in ".!?":
                return i
            if prev == "\n":
                return i
        return None

    def _find_whitespace_end(self, text: str, start: int, target_end: int, min_end: int) -> int | None:
        # Fallback: break at whitespace boundary (never mid-word).
        for i in range(target_end, min_end - 1, -1):
            if i <= start or _is_mid_word(text, i):
                continue
            prev = text[i - 1]
            nxt = text[i] if i < len(text) else ""
            if prev.isspace() or (nxt and nxt.isspace()):
                return i
        return None

    def _choose_end(self, text: str, start: int, n: int) -> int:
        target_end = min(start + self.chunk_size, n)
        if target_end >= n:
            return n
        # Keep chunks reasonably close to target; allow limited backward search.
        min_end = max(start + 1, target_end - max(self.chunk_overlap, self.chunk_size // 2))
        end = self._find_sentence_end(text, start, target_end, min_end)
        if end is None:
            end = self._find_whitespace_end(text, start, target_end, min_end)
        if end is None:
            # No safe backward boundary: extend forward to avoid splitting a word/token.
            end = target_end
            while end < n and _is_mid_word(text, end):
                end += 1
            # Prefer to include trailing whitespace if immediately available.
            while end < n and text[end - 1].isalnum() and text[end].isspace():
                # move to after whitespace run for a cleaner boundary when possible
                j = end
                while j < n and text[j].isspace():
                    j += 1
                if j != end:
                    end = j
                break
        if end <= start:
            end = min(start + 1, n)
        if end > n:
            end = n
        return end

    def _snap_start(self, text: str, desired: int, prev_end: int, n: int) -> int:
        if desired <= 0:
            return 0
        start = min(max(0, desired), n)
        # Ensure next chunk does not start mid-word; preserve as much overlap as possible.
        while 0 < start < n and _is_mid_word(text, start):
            start += 1
        # Prefer starting at non-whitespace when boundary lands on whitespace/newline.
        while 0 < start < n and text[start].isspace() and not _is_mid_word(text, start):
            # keep overlap meaningful but avoid empty-leading chunks; stop if moving past prev_end
            if start + 1 >= prev_end:
                break
            start += 1
        # Guarantee forward progress relative to previous chunk.
        if start <= prev_end - self.chunk_overlap and prev_end < n:
            # snapped too far forward is acceptable; but ensure progress
            pass
        if start >= prev_end:
            # fallback: advance from prev_end to a valid boundary
            start = prev_end
            while 0 < start < n and _is_mid_word(text, start):
                start += 1
            while 0 < start < n and text[start].isspace():
                start += 1
        if start >= n:
            start = n
        return start

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content or ""
        if not text or text.strip() == "":
            return []
        chunks: list[Chunk] = []
        start = 0
        index = 0
        n = len(text)
        while start < n:
            end = self._choose_end(text, start, n)
            if end <= start:
                end = min(start + self.chunk_size, n)
                if end <= start:
                    break
            chunk_text = text[start:end]
            chunk_id = f"{document.id}::chunk-{index}"
            metadata = {
                **(document.metadata or {}),
                "chunk_index": index,
                "start_char": start,
                "end_char": end,
                "chunk_strategy": "fixed",
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            }
            if document.provenance:
                metadata.update(
                    {
                        "source_url": document.provenance.source_url,
                        "source_title": document.provenance.title,
                        "publication_date": document.provenance.publication_date,
                        "version": document.provenance.version,
                        "license_or_terms": document.provenance.license_or_terms,
                    }
                )
            chunks.append(
                Chunk(id=chunk_id, document_id=document.id, text=chunk_text, metadata=metadata)
            )
            if end >= n:
                break
            desired_start = max(0, end - self.chunk_overlap)
            next_start = self._snap_start(text, desired_start, end, n)
            # Deterministic forward-progress guarantee.
            if next_start <= start:
                next_start = end
                while 0 < next_start < n and _is_mid_word(text, next_start):
                    next_start += 1
            if next_start <= start:
                break
            start = next_start
            index += 1
        return chunks
