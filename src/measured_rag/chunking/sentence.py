from __future__ import annotations

import re
from dataclasses import dataclass

from measured_rag.chunking.base import Chunker
from measured_rag.domain.entities import Chunk, Document

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class SentenceChunker(Chunker):
    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("invalid overlap")

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content or ""
        if not text.strip():
            return []
        sentences = [s for s in _SENTENCE_RE.split(text) if s.strip()]
        chunks = []
        current = ""
        index = 0
        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= self.chunk_size or not current:
                current = (current + " " + sentence).strip() if current else sentence
            else:
                chunks.append(self._make(document, current, index))
                index += 1
                current = sentence
            if len(sentence) > self.chunk_size:
                # oversized sentence: split by words
                words = sentence.split()
                current = ""
                for w in words:
                    if len(current) + len(w) + 1 <= self.chunk_size or not current:
                        current = (current + " " + w).strip() if current else w
                    else:
                        chunks.append(self._make(document, current, index))
                        index += 1
                        current = w
        if current.strip():
            chunks.append(self._make(document, current, index))
        return chunks

    def _make(self, document, text, index):
        metadata = {**(document.metadata or {}), "chunk_index": index, "chunk_strategy": "sentence"}
        if document.provenance:
            metadata.update({"source_title": document.provenance.title})
        return Chunk(id=f"{document.id}::sent-{index}", document_id=document.id, text=text, metadata=metadata)


@dataclass
class ParagraphChunker(Chunker):
    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("invalid overlap")

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content or ""
        if not text.strip():
            return []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        index = 0
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                chunks.append(self._make(document, para, index))
                index += 1
            else:
                # split oversized paragraph by sentences
                from .sentence import SentenceChunker
                sc = SentenceChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
                for c in sc.chunk(Document(id=document.id, content=para, metadata=document.metadata, provenance=document.provenance)):
                    c.id = f"{document.id}::para-{index}"
                    c.metadata["chunk_index"] = index
                    c.metadata["chunk_strategy"] = "paragraph"
                    chunks.append(c)
                    index += 1
        return chunks

    def _make(self, document, text, index):
        metadata = {**(document.metadata or {}), "chunk_index": index, "chunk_strategy": "paragraph"}
        if document.provenance:
            metadata.update({"source_title": document.provenance.title})
        return Chunk(id=f"{document.id}::para-{index}", document_id=document.id, text=text, metadata=metadata)
