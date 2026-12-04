from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.domain.entities import Document, SourceProvenance


def _doc(content, doc_id="doc-1", metadata=None, provenance=None):
    return Document(id=doc_id, content=content, metadata=metadata or {}, provenance=provenance)


def _assert_offsets(doc, chunks):
    for c in chunks:
        assert c.text == doc.content[c.metadata["start_char"] : c.metadata["end_char"]]
        assert c.metadata["start_char"] < c.metadata["end_char"]


def test_mid_word_end_prevention():
    # target_end would cut inside "FRAMEWORKBOUNDARYWORD" without boundary awareness
    text = "Intro " + ("alpha " * 10) + "FRAMEWORKBOUNDARYWORD tail end."
    chunker = FixedSizeChunker(chunk_size=80, chunk_overlap=10)
    chunks = chunker.chunk(_doc(text))
    assert chunks
    _assert_offsets(_doc(text), chunks)
    first = chunks[0].text
    assert "FRAMEWORKBOUNDARYWORD" not in first.split()[:-1] or first.endswith("FRAMEWORKBOUNDARYWORD tail end.") is False
    # must not end in the middle of the long token
    assert not (first.endswith("FRAMEWORKBOUND") or first.endswith("FRAMEWORKBOUNDARYWO"))
    assert doc_text_consistency(text, chunks)


def doc_text_consistency(text, chunks):
    return all(c.text == text[c.metadata["start_char"] : c.metadata["end_char"]] for c in chunks)


def test_mid_word_start_prevention():
    text = "AAAAA BBBBB CCCCC DDDDD EEEEE FFFFF GGGGG HHHHH IIIII JJJJJ KKKKK."
    # force small chunks so boundary snapping is exercised
    chunker = FixedSizeChunker(chunk_size=25, chunk_overlap=8)
    chunks = chunker.chunk(_doc(text))
    assert len(chunks) >= 2
    for c in chunks[1:]:
        s = c.metadata["start_char"]
        assert not (s > 0 and text[s - 1].isalnum() and text[s].isalnum())
        assert c.text == text[s : c.metadata["end_char"]]


def test_sentence_boundary_preference():
    text = (
        "The NIST Cybersecurity Framework provides guidance for organizations. "
        "It helps manage cybersecurity risk. "
        "Additional details follow in later sections for readers."
    )
    chunker = FixedSizeChunker(chunk_size=75, chunk_overlap=10)
    chunks = chunker.chunk(_doc(text))
    assert chunks
    first = chunks[0].text.rstrip()
    assert first.endswith(".")
    assert "provides guidance for organizations." in chunks[0].text


def test_overlap_preservation_and_actual_overlap_measurement():
    text = "Sentence one is here. Sentence two is here. Sentence three is here. Sentence four is here."
    chunker = FixedSizeChunker(chunk_size=45, chunk_overlap=15)
    chunks = chunker.chunk(_doc(text))
    assert len(chunks) >= 2
    for i in range(len(chunks) - 1):
        a, b = chunks[i], chunks[i + 1]
        overlap = a.metadata["end_char"] - b.metadata["start_char"]
        assert overlap > 0
        assert overlap <= chunker.chunk_overlap
        shared_a = text[b.metadata["start_char"] : a.metadata["end_char"]]
        shared_b = b.text[: overlap]
        assert shared_a == shared_b
        assert shared_a.strip() != ""


def test_short_documents():
    text = "Short document."
    chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk(_doc(text))
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].metadata["start_char"] == 0
    assert chunks[0].metadata["end_char"] == len(text)


def test_no_punctuation_documents():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    chunker = FixedSizeChunker(chunk_size=25, chunk_overlap=6)
    chunks = chunker.chunk(_doc(text))
    assert len(chunks) >= 2
    _assert_offsets(_doc(text), chunks)
    for c in chunks:
        s, e = c.metadata["start_char"], c.metadata["end_char"]
        assert not (s > 0 and text[s - 1].isalnum() and text[s].isalnum())
        assert not (e < len(text) and text[e - 1].isalnum() and text[e].isalnum())


def test_empty_and_whitespace_only_documents():
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=10)
    assert chunker.chunk(_doc("")) == []
    assert chunker.chunk(_doc("   \n\t  ")) == []
    assert chunker.chunk(_doc(None)) == []


def test_long_tokens_and_forward_progress():
    text = "A" * 120
    chunker = FixedSizeChunker(chunk_size=30, chunk_overlap=10)
    chunks = chunker.chunk(_doc(text))
    assert chunks
    starts = [c.metadata["start_char"] for c in chunks]
    ends = [c.metadata["end_char"] for c in chunks]
    assert starts == sorted(starts)
    assert all(e > s for s, e in zip(starts, ends, strict=True))
    assert all(b > a for a, b in zip(starts, starts[1:], strict=False))
    assert chunks[-1].metadata["end_char"] == len(text)
    _assert_offsets(_doc(text), chunks)


def test_exact_source_offset_consistency():
    text = (
        "# NIST Cybersecurity Framework (CSF) 2.0\n\n"
        "## Overview\n"
        "The NIST Cybersecurity Framework (CSF) 2.0 provides guidance for organizations to "
        "understand, assess, prioritize, and communicate cybersecurity risk. "
        "CSF 2.0 is designed to be useful for organizations of all sizes and sectors.\n"
    )
    chunker = FixedSizeChunker(chunk_size=90, chunk_overlap=20)
    doc = _doc(text)
    chunks = chunker.chunk(doc)
    assert chunks
    for c in chunks:
        assert c.text == doc.content[c.metadata["start_char"] : c.metadata["end_char"]]


def test_existing_metadata_and_provenance_preservation():
    prov = SourceProvenance(
        source_url="https://example.test/source",
        title="Example Source",
        publication_date="2024-01-01",
        version="1.0",
        license_or_terms="Public Domain",
    )
    doc = Document(
        id="nist-csf-2.0-overview",
        content="The framework provides guidance. It supports risk management.",
        metadata={"source_id": "nist-csf-2.0-overview", "format": "markdown"},
        provenance=prov,
    )
    chunker = FixedSizeChunker(chunk_size=40, chunk_overlap=5)
    chunks = chunker.chunk(doc)
    assert chunks
    for i, c in enumerate(chunks):
        assert c.id == f"{doc.id}::chunk-{i}"
        assert c.document_id == doc.id
        m = c.metadata
        assert m["source_id"] == "nist-csf-2.0-overview"
        assert m["format"] == "markdown"
        assert m["chunk_index"] == i
        assert m["chunk_strategy"] == "fixed"
        assert m["chunk_size"] == 40
        assert m["chunk_overlap"] == 5
        assert "start_char" in m and "end_char" in m
        assert m["source_url"] == prov.source_url
        assert m["source_title"] == prov.title
        assert m["publication_date"] == prov.publication_date
        assert m["version"] == prov.version
        assert m["license_or_terms"] == prov.license_or_terms


def test_deterministic_repeated_output():
    text = (
        "CSF outcomes help organizations communicate cybersecurity priorities and progress. "
        "Profiles can be used to identify gaps between current and target states."
    )
    chunker = FixedSizeChunker(chunk_size=60, chunk_overlap=12)
    doc = _doc(text)
    a = [(c.id, c.text, c.metadata["start_char"], c.metadata["end_char"]) for c in chunker.chunk(doc)]
    b = [(c.id, c.text, c.metadata["start_char"], c.metadata["end_char"]) for c in chunker.chunk(doc)]
    assert a == b


def test_markdown_headings_and_list_preservation():
    text = (
        "## Core Functions\n"
        "- **Govern (GV):** Establish and monitor the organization’s cybersecurity risk management strategy.\n"
        "- **Identify (ID):** Understand the organization’s current cybersecurity risks and assets.\n"
    )
    chunker = FixedSizeChunker(chunk_size=80, chunk_overlap=15)
    chunks = chunker.chunk(_doc(text))
    reconstructed = "".join(c.text for c in chunks)
    assert "## Core Functions" in reconstructed
    assert "- **Govern (GV):**" in reconstructed
    assert "- **Identify (ID):**" in reconstructed
    # all source content present (may appear in overlaps)
    for line in ["## Core Functions", "Govern (GV)", "Identify (ID)", "risk management strategy"]:
        assert line in reconstructed
    _assert_offsets(_doc(text), chunks)