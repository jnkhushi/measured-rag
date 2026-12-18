from __future__ import annotations

from measured_rag.chunking.sentence import ParagraphChunker, SentenceChunker
from measured_rag.domain.entities import Document, SourceProvenance


def _doc(text):
    return Document(id="d1", content=text, metadata={}, provenance=SourceProvenance(source_url="u", title="t", publication_date="2024", version="v", license_or_terms="l"))


def test_sentence_chunker_basic():
    c = SentenceChunker(chunk_size=100, chunk_overlap=10)
    chunks = c.chunk(_doc("First sentence. Second sentence. Third sentence."))
    assert len(chunks) >= 1
    assert all("chunk_strategy" in ch.metadata for ch in chunks)


def test_sentence_chunker_empty():
    c = SentenceChunker(chunk_size=100, chunk_overlap=10)
    assert c.chunk(_doc("")) == []


def test_sentence_chunker_oversized():
    c = SentenceChunker(chunk_size=10, chunk_overlap=2)
    chunks = c.chunk(_doc("This is a very long sentence that exceeds chunk size."))
    assert len(chunks) > 1


def test_paragraph_chunker_basic():
    c = ParagraphChunker(chunk_size=100, chunk_overlap=10)
    chunks = c.chunk(_doc("Para one.\n\nPara two."))
    assert len(chunks) == 2


def test_paragraph_chunker_empty():
    c = ParagraphChunker(chunk_size=100, chunk_overlap=10)
    assert c.chunk(_doc("")) == []


def test_paragraph_chunker_oversized():
    c = ParagraphChunker(chunk_size=10, chunk_overlap=2)
    chunks = c.chunk(_doc("A very long paragraph that exceeds the configured chunk size."))
    assert len(chunks) >= 1


def test_stable_ids():
    c = SentenceChunker(chunk_size=100, chunk_overlap=10)
    a = c.chunk(_doc("Hello world."))
    b = c.chunk(_doc("Hello world."))
    assert [x.id for x in a] == [x.id for x in b]