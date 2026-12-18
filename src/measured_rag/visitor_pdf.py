"""Visitor-isolated, temporary PDF question answering for the public demo.

Design (see docs/DEPLOYMENT.md, "Try with your own PDF"):

* Each visitor gets one :class:`VisitorWorkspace`, held only in that visitor's
  Streamlit ``st.session_state`` (server-side, per browser session). Nothing
  visitor-specific is stored in module globals, caches or singletons, and no
  workspace can be looked up by an identifier: there is no registry.
* Uploaded PDFs are never written to disk by this module. Text is extracted in a
  separate short-lived process (:mod:`measured_rag._pdf_extract_worker`) that
  receives the bytes on stdin, under a wall-clock timeout and (on Linux) memory,
  CPU and file-size limits.
* Each workspace has its own in-memory :class:`EphemeralIndex`. It can never be
  saved to or loaded from disk, so visitor documents can never enter the shared
  NIST index or any other persistent file.
* Document identifiers are generated on the server (``pdf-<random hex>``).
  Visitor filenames are display labels only and are never used as paths, keys
  or identifiers.
* Workspaces expire after a period of inactivity: a per-workspace timer wipes
  the documents, index and chat, and the next page load starts a fresh one.

The only process-wide state is a concurrency semaphore for extractions and a
count of active workspaces; neither holds any visitor data.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import weakref
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from measured_rag.chunking.fixed import FixedSizeChunker
from measured_rag.domain.entities import Chunk, Document, SourceProvenance
from measured_rag.embeddings.hashing import HashingEmbedder
from measured_rag.indexing.local_store import LocalVectorStore
from measured_rag.observability import emit_event, get_logger
from measured_rag.visitor_pdf_text import (
    QUESTION_OVERVIEW,
    QUESTION_VAGUE,
    build_overview,
    classify_question,
    normalize_page_text,
    overview_focus,
    split_sections,
    strip_answer_headings,
)

_LOGGER = get_logger(__name__)
_WORKER_PATH = Path(__file__).resolve().with_name("_pdf_extract_worker.py")
PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True)
class VisitorPdfLimits:
    max_file_bytes: int = 5 * 1024 * 1024
    max_documents: int = 3
    max_pages: int = 50
    max_chars_per_document: int = 150_000
    max_chars_per_workspace: int = 300_000
    max_question_chars: int = 1_000
    max_chat_turns: int = 20
    max_questions: int = 200
    idle_ttl_seconds: int = 30 * 60
    extraction_timeout_seconds: int = 20
    extraction_memory_bytes: int = 512 * 1024 * 1024
    max_concurrent_extractions: int = 2
    extraction_wait_seconds: float = 10.0
    max_active_workspaces: int = 25
    top_k: int = 5


DEFAULT_LIMITS = VisitorPdfLimits()

# User-facing messages: no paths, exception text or stack traces.
ERROR_MESSAGES = {
    "not_pdf": "This file is not a PDF. Only PDF files are accepted.",
    "too_large": "This PDF is larger than the {max_mb} MB limit.",
    "empty_file": "The uploaded file is empty.",
    "encrypted": "This PDF is password-protected or encrypted. Remove the protection and try again.",
    "malformed": "This PDF could not be read. It may be damaged or use an unsupported format.",
    "too_complex": "This PDF is too complex to process within the demo's limits.",
    "timeout": "Processing this PDF took too long and was stopped.",
    "no_text": (
        "No extractable text was found. Scanned or image-only PDFs are not supported "
        "(this demo has no OCR)."
    ),
    "document_limit": "You can add at most {max_docs} PDFs per session. Remove one to add another.",
    "text_budget": "Your session's text limit has been reached. Remove a document to add another.",
    "busy": "The server is busy processing other PDFs. Please try again in a moment.",
    "capacity": "The demo is at capacity for uploaded documents. Please try again later.",
    "unavailable": "PDF processing is not available on this server.",
    "expired": "Your session expired and its documents were deleted. Please upload again.",
    "internal": "The PDF could not be processed.",
    "empty_question": "Enter a question.",
    "no_documents": "Upload a PDF before asking questions.",
    "question_limit": "Question limit reached for this session. Start a fresh session to continue.",
    "no_selection": "Select at least one document to search.",
    "vague_question": (
        "Please ask a more specific question (for example, name a topic, term or section), "
        "or ask for an overview, such as \"What is this document about?\""
    ),
}


class VisitorPdfError(Exception):
    """A safe, user-facing rejection. ``code`` is one of ERROR_MESSAGES."""

    def __init__(self, code: str, limits: VisitorPdfLimits = DEFAULT_LIMITS) -> None:
        self.code = code if code in ERROR_MESSAGES else "internal"
        message = ERROR_MESSAGES[self.code].format(
            max_mb=limits.max_file_bytes // (1024 * 1024),
            max_docs=limits.max_documents,
        )
        super().__init__(message)
        self.message = message


def pdf_support_available() -> bool:
    return find_spec("pypdf") is not None and _WORKER_PATH.is_file()


def sanitize_display_name(raw: Any, max_len: int = 80) -> str:
    """Return a display-only label for a visitor-supplied filename.

    Directory components (``/`` and ``\\``), control and format characters
    (including bidi overrides) are removed and the length is capped. The result
    is never used as a path, key or identifier.
    """
    text = unicodedata.normalize("NFKC", str(raw or ""))
    text = text.replace("\\", "/").split("/")[-1]
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("C"))
    text = " ".join(text.split()).strip(" .")
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text or "document.pdf"


class EphemeralIndex(LocalVectorStore):
    """In-memory, never-persisted LocalVectorStore for one visitor workspace.

    ``save`` is a no-op (nothing is ever written) and ``load``/``reload`` refuse,
    so this index cannot read or overwrite any file, including the NIST index.
    """

    def __init__(self) -> None:
        embedder = HashingEmbedder()
        super().__init__(
            Path(os.devnull),
            embedding_dimension=embedder.dimension,
            embedding_model_id=embedder.model_id,
            auto_load=False,
            embedding_type=embedder.embedding_type,
            embedding_normalize=embedder.normalize,
            chunking={"strategy": "fixed", "chunk_size": 500, "chunk_overlap": 50},
        )

    def save(self) -> None:  # never persisted
        return None

    def load(self) -> None:
        raise PermissionError("ephemeral visitor index cannot be loaded from disk")

    def reload(self) -> None:
        raise PermissionError("ephemeral visitor index cannot be loaded from disk")

    def document_ids(self) -> set[str]:
        return set(self._sources.keys())


# --- process-wide, data-free admission control -------------------------------

_EXTRACTION_SLOTS = threading.BoundedSemaphore(DEFAULT_LIMITS.max_concurrent_extractions)
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_WORKSPACES: set[int] = set()  # opaque counters only; no references to workspaces
_SLOT_COUNTER = iter(range(1, sys.maxsize))


def _release_active(slot: int) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_WORKSPACES.discard(slot)


def active_workspace_count() -> int:
    with _ACTIVE_LOCK:
        return len(_ACTIVE_WORKSPACES)


# --- extraction ---------------------------------------------------------------


@dataclass
class ExtractedPdf:
    page_count: int
    pages: list[str]
    truncated_pages: bool
    truncated_chars: bool


def _child_env() -> dict[str, str]:
    keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "LANG", "LC_ALL")
    return {k: os.environ[k] for k in keep if k in os.environ}


def extract_pdf_text(
    data: bytes,
    *,
    max_chars: int,
    limits: VisitorPdfLimits = DEFAULT_LIMITS,
) -> ExtractedPdf:
    """Validate and extract text in an isolated subprocess. Raises VisitorPdfError."""
    if not data:
        raise VisitorPdfError("empty_file", limits)
    if len(data) > limits.max_file_bytes:
        raise VisitorPdfError("too_large", limits)
    if PDF_MAGIC not in data[:1024]:
        raise VisitorPdfError("not_pdf", limits)
    if not pdf_support_available():
        raise VisitorPdfError("unavailable", limits)
    if not _EXTRACTION_SLOTS.acquire(timeout=limits.extraction_wait_seconds):
        raise VisitorPdfError("busy", limits)
    try:
        args = [
            sys.executable,
            "-I",
            str(_WORKER_PATH),
            str(limits.max_pages),
            str(max(0, int(max_chars))),
            str(limits.max_file_bytes),
            str(limits.extraction_memory_bytes),
            str(limits.extraction_timeout_seconds),
        ]
        try:
            proc = subprocess.run(  # noqa: S603 - fixed argv, no shell, bytes on stdin
                args,
                input=data,
                capture_output=True,
                timeout=limits.extraction_timeout_seconds,
                cwd=tempfile.gettempdir(),
                env=_child_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:  # run() kills the child on timeout
            raise VisitorPdfError("timeout", limits) from None
        except OSError:
            raise VisitorPdfError("internal", limits) from None
    finally:
        _EXTRACTION_SLOTS.release()

    try:
        payload = json.loads(proc.stdout.decode("ascii")) if proc.stdout else None
    except (ValueError, UnicodeDecodeError):
        payload = None
    if not isinstance(payload, dict):
        # Killed by a resource limit (e.g. memory) or crashed: no usable output.
        raise VisitorPdfError("too_complex" if proc.returncode else "malformed", limits)
    if not payload.get("ok"):
        raise VisitorPdfError(str(payload.get("error") or "malformed"), limits)
    pages = payload.get("pages")
    if not isinstance(pages, list) or not all(isinstance(p, str) for p in pages):
        raise VisitorPdfError("malformed", limits)
    return ExtractedPdf(
        page_count=int(payload.get("page_count") or 0),
        pages=pages,
        truncated_pages=bool(payload.get("truncated_pages")),
        truncated_chars=bool(payload.get("truncated_chars")),
    )


# --- workspace ----------------------------------------------------------------


@dataclass(frozen=True)
class VisitorDocument:
    doc_id: str
    display_name: str
    size_bytes: int
    page_count: int
    pages_indexed: int
    char_count: int
    chunk_count: int
    truncated: bool
    # Extracted characters charged to the workspace text budget (before normalisation).
    budget_chars: int = 0


@dataclass
class ChatTurn:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[str]
    evidence: list[dict[str, Any]] = field(default_factory=list)
    # "retrieval": hybrid retrieval + shared extractive generator and reliability policy.
    # "overview": positional selection from opening/summary sections (see visitor_pdf_text).
    mode: str = "retrieval"
    # The retrieval rank-1 passage, shown even when the answer did not select it.
    top_passage: dict[str, Any] | None = None
    # Display names of the documents this question searched (the visitor's selection).
    searched: list[str] = field(default_factory=list)


def _expire_callback(ref: weakref.ReferenceType) -> None:
    ws = ref()
    if ws is not None:
        ws._on_timer()


class VisitorWorkspace:
    """One visitor's temporary documents, in-memory index and chat history."""

    def __init__(self, limits: VisitorPdfLimits = DEFAULT_LIMITS, *, clock=time.monotonic) -> None:
        self.limits = limits
        self._clock = clock
        self._lock = threading.RLock()
        # Random, never shown, never accepted from a client: not an auth token.
        self.workspace_id = secrets.token_hex(16)
        self.index = EphemeralIndex()
        self.documents: dict[str, VisitorDocument] = {}
        # Per document: section-aligned passages cited by overview answers (in memory only).
        self.section_passages: dict[str, list[dict[str, Any]]] = {}
        # Per document: the normalised page text that was indexed (preview) and the indexed
        # chunks, vectors and document record (to search a subset of documents). Memory only.
        self.page_text: dict[str, list[str]] = {}
        self._indexed: dict[str, tuple[list[Chunk], Any, Document]] = {}
        self.chat: list[ChatTurn] = []
        self.questions_asked = 0
        self.expired = False
        self.last_activity = clock()
        self._slot = next(_SLOT_COUNTER)
        self._timer: threading.Timer | None = None
        weakref.finalize(self, _release_active, self._slot)

    # -- lifecycle --
    def touch(self) -> None:
        with self._lock:
            self.last_activity = self._clock()

    def idle_seconds(self) -> float:
        return self._clock() - self.last_activity

    def is_expired(self) -> bool:
        with self._lock:
            if not self.expired and self.idle_seconds() >= self.limits.idle_ttl_seconds:
                self._wipe_locked(expired=True)
            return self.expired

    def _arm_timer(self) -> None:
        if self._timer is not None or not self.documents:
            return
        delay = max(1.0, self.limits.idle_ttl_seconds - self.idle_seconds())
        timer = threading.Timer(delay, _expire_callback, args=(weakref.ref(self),))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _on_timer(self) -> None:
        with self._lock:
            self._timer = None
            if not self.is_expired():
                self._arm_timer()

    def _wipe_locked(self, *, expired: bool) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.index.close()
        self.index = EphemeralIndex()
        self.documents.clear()
        self.section_passages.clear()
        self.page_text.clear()
        self._indexed.clear()
        self.chat.clear()
        self.expired = self.expired or expired
        _release_active(self._slot)

    def reset(self) -> None:
        """Delete all documents, the index and the chat history."""
        with self._lock:
            self._wipe_locked(expired=False)
            self.touch()

    # -- documents --
    def total_chars(self) -> int:
        """Characters charged to the text budget (extracted text, before normalisation)."""
        return sum(max(d.budget_chars, d.char_count) for d in self.documents.values())

    def add_pdf(self, filename: Any, data: bytes) -> VisitorDocument:
        limits = self.limits
        with self._lock:
            if self.is_expired():
                raise VisitorPdfError("expired", limits)
            self.touch()
            if len(self.documents) >= limits.max_documents:
                raise VisitorPdfError("document_limit", limits)
            budget = min(limits.max_chars_per_document, limits.max_chars_per_workspace - self.total_chars())
            if budget <= 0:
                raise VisitorPdfError("text_budget", limits)
            if not self.documents:
                with _ACTIVE_LOCK:
                    if self._slot not in _ACTIVE_WORKSPACES and len(_ACTIVE_WORKSPACES) >= limits.max_active_workspaces:
                        raise VisitorPdfError("capacity", limits)
                    _ACTIVE_WORKSPACES.add(self._slot)
        size = len(data or b"")
        started = time.perf_counter()
        try:
            extracted = extract_pdf_text(data, max_chars=budget, limits=limits)
        except VisitorPdfError as exc:
            with self._lock:
                if not self.documents:
                    _release_active(self._slot)
            emit_event(_LOGGER, "visitor_pdf_rejected", stage="visitor_pdf", outcome=exc.code,
                       duration_ms=(time.perf_counter() - started) * 1000.0)
            raise
        if not any(p.strip() for p in extracted.pages):
            with self._lock:
                if not self.documents:
                    _release_active(self._slot)
            raise VisitorPdfError("no_text", limits)

        # Undo PDF layout artefacts (wrapped lines, control-character bullets)
        # before chunking; page boundaries are kept. Re-apply the text budget,
        # since Unicode normalisation can expand ligatures.
        pages: list[str] = []
        remaining = budget
        for raw_page in extracted.pages:
            text = normalize_page_text(raw_page)[: max(0, remaining)]
            pages.append(text)
            remaining -= len(text)

        doc_id = f"pdf-{secrets.token_hex(8)}"
        name = sanitize_display_name(filename)
        chunker = FixedSizeChunker()
        embedder = HashingEmbedder()
        chunks: list[Chunk] = []
        section_passages: list[dict[str, Any]] = []
        for page_no, text in enumerate(pages, start=1):
            if not text.strip():
                continue
            page_doc = Document(id=f"{doc_id}-p{page_no}", content=text)
            for c in chunker.chunk(page_doc):
                meta = dict(c.metadata or {})
                meta.update({"page": page_no, "document_name": name})
                chunks.append(Chunk(id=f"{doc_id}:p{page_no}:c{meta.get('chunk_index', 0)}",
                                    document_id=doc_id, text=c.text, metadata=meta))
            # Section passages for overview answers: each labelled section chunked on its
            # own, so that no cited passage spans two sections. They are kept beside the
            # retrieval index, not in it, so retrieval ranking is unchanged.
            index = 0
            for offset, segment in split_sections(text):
                for c in chunker.chunk(Document(id=f"{doc_id}-p{page_no}", content=segment)):
                    meta = c.metadata or {}
                    section_passages.append({
                        "id": f"{doc_id}:p{page_no}:s{index}",
                        "document_id": doc_id,
                        "text": c.text,
                        "metadata": {
                            "page": page_no,
                            "document_name": name,
                            "chunk_index": index,
                            "start_char": int(meta.get("start_char", 0)) + offset,
                            "end_char": int(meta.get("end_char", 0)) + offset,
                        },
                    })
                    index += 1
        vectors = embedder.embed_texts([c.text for c in chunks])
        document = Document(
            id=doc_id,
            content="",
            metadata={"document_name": name, "page_count": extracted.page_count},
            provenance=SourceProvenance(source_url="visitor-upload (temporary)", title=name),
        )
        record = VisitorDocument(
            doc_id=doc_id,
            display_name=name,
            size_bytes=size,
            page_count=extracted.page_count,
            pages_indexed=len(pages),
            char_count=sum(len(p) for p in pages),
            chunk_count=len(chunks),
            truncated=extracted.truncated_pages or extracted.truncated_chars,
            budget_chars=sum(len(p) for p in extracted.pages),
        )
        with self._lock:
            if self.expired:
                raise VisitorPdfError("expired", limits)
            self.index.upsert(chunks, vectors, documents=[document], embedding_model_id=embedder.model_id)
            self.documents[doc_id] = record
            self.section_passages[doc_id] = section_passages
            self.page_text[doc_id] = pages
            self._indexed[doc_id] = (chunks, vectors, document)
            self.touch()
            self._arm_timer()
        emit_event(_LOGGER, "visitor_pdf_indexed", stage="visitor_pdf", outcome="success",
                   duration_ms=(time.perf_counter() - started) * 1000.0, chunk_count=len(chunks))
        return record

    def remove_document(self, doc_id: str) -> bool:
        """Remove one of this workspace's own documents and its text (unknown ids are ignored).

        Earlier answers hold copies of passages, so an answer that quotes the document goes with
        it, and its passages leave the evidence of the answers that stay.
        """
        with self._lock:
            if doc_id not in self.documents:
                return False
            self.index.remove_document_chunks(doc_id)
            self.index.remove_document_metadata(doc_id)
            del self.documents[doc_id]
            self.section_passages.pop(doc_id, None)
            self.page_text.pop(doc_id, None)
            self._indexed.pop(doc_id, None)
            own = f"{doc_id}:"  # every passage id starts with its document's id
            self.chat[:] = [t for t in self.chat if not any(str(c).startswith(own) for c in t.citations)]
            for turn in self.chat:
                turn.evidence = [e for e in turn.evidence if not str(e.get("chunk_id")).startswith(own)]
                if turn.top_passage and str(turn.top_passage.get("chunk_id")).startswith(own):
                    turn.top_passage = None
            if not self.documents:
                self.chat.clear()
                _release_active(self._slot)
            self.touch()
            return True

    # -- questions --
    def page_preview(self, doc_id: str, page: int) -> str | None:
        """The indexed (normalised) text of one page of this workspace's own document."""
        with self._lock:
            pages = self.page_text.get(doc_id)
            if pages is None or not 1 <= page <= len(pages):
                return None
            self.touch()
            return pages[page - 1]

    def _scoped_index(self, doc_ids: list[str]) -> LocalVectorStore:
        """The full index, or a temporary in-memory index holding only the selected documents.

        The same chunks, vectors and retrieval run on fewer documents: searching a subset
        changes which documents are searched, not how they are searched.
        """
        if set(doc_ids) == set(self.documents):
            return self.index
        scoped = EphemeralIndex()
        for doc_id in doc_ids:
            chunks, vectors, document = self._indexed[doc_id]
            scoped.upsert(chunks, vectors, documents=[document], embedding_model_id=HashingEmbedder().model_id)
        return scoped

    def ask(self, question: Any, doc_ids: Any = None) -> ChatTurn:
        """Answer from this workspace's documents; ``doc_ids`` limits the search (default: all)."""
        from measured_rag.pipeline.local import run_local_query

        limits = self.limits
        q = " ".join(str(question or "").split())
        if not q:
            raise VisitorPdfError("empty_question", limits)
        q = q[: limits.max_question_chars]
        with self._lock:
            if self.is_expired():
                raise VisitorPdfError("expired", limits)
            if not self.documents:
                raise VisitorPdfError("no_documents", limits)
            # Only this workspace's own document ids are honoured; anything else is ignored.
            selected = list(self.documents) if doc_ids is None else [
                d for d in self.documents if d in {str(x) for x in doc_ids}]
            if not selected:
                raise VisitorPdfError("no_selection", limits)
            if self.questions_asked >= limits.max_questions:
                raise VisitorPdfError("question_limit", limits)
            kind = classify_question(q)
            if kind == QUESTION_VAGUE:
                raise VisitorPdfError("vague_question", limits)
            self.questions_asked += 1
            self.touch()
            names = {d: self.documents[d].display_name for d in selected}
            if kind == QUESTION_OVERVIEW:
                passages = [p for doc_id in selected for p in self.section_passages.get(doc_id, [])]
                turn = _build_overview_turn(q, passages, names)
            else:
                store = self._scoped_index(selected)
                result = run_local_query(q, strategy="hybrid_rrf", store=store, top_k=limits.top_k)
                if store is not self.index:
                    store.close()
                corpus = [str(getattr(c, "text", "") or "") for d in selected for c in self._indexed[d][0]]
                turn = _build_turn(q, result, names, corpus)
            turn.searched = [names[d] for d in selected]
            self.chat.append(turn)
            del self.chat[: max(0, len(self.chat) - limits.max_chat_turns)]
            return turn


# Visitor workspace only: the shared answer policy accepts evidence that shares a single
# meaningful term with the question, so an off-topic question sharing one everyday word
# ("six") could be "answered". The workspace additionally requires the cited passages to
# cover at least half of the question's key terms. The shared pipeline and the published
# NIST evaluation are unchanged.
MIN_QUESTION_COVERAGE = 0.5


def question_coverage(question: str, text: str) -> tuple[int, int]:
    """(key question terms found in ``text``, key question terms); filler ignored, synonyms mapped."""
    from measured_rag.visitor_answer import coverage

    return coverage(question, text)


def _build_turn(question: str, result: dict[str, Any], names: dict[str, str],
                corpus: list[str] | None = None) -> ChatTurn:
    from measured_rag.visitor_answer import refine_answer

    meta = {}
    artifact = result.get("artifact")
    if artifact is not None and isinstance(getattr(artifact, "answer_metadata", None), dict):
        meta = artifact.answer_metadata
    refused = bool(meta.get("refused", result.get("refused", False)))
    reason = meta.get("refusal_reason") if refused else None
    evidence = []
    for ev in result.get("evidence") or []:
        md = ev.get("metadata") or {}
        evidence.append(
            {
                "chunk_id": str(ev.get("chunk_id")),
                "rank": ev.get("rank"),
                "score": ev.get("score"),
                "document_name": names.get(str(ev.get("document_id")), "document"),
                "page": md.get("page"),
                "text": str(ev.get("text") or "")[:2000],
            }
        )
    citations = [str(c) for c in (result.get("citations") or [])]
    top = next((e for e in evidence if e.get("rank") == 1), None)
    # Presentation only: headings the shared selector kept at the start of a sentence are
    # removed from the displayed answer; citations and evidence are unchanged.
    answer = strip_answer_headings(str(result.get("answer") or ""), {e["chunk_id"]: e["text"] for e in evidence})
    if not refused:
        texts = {e["chunk_id"]: e["text"] for e in evidence}
        answer, kept = refine_answer(question, answer, texts, corpus or list(texts.values()))
        if kept is not None:
            citations = kept
        cited_text = " ".join(texts.get(c, "") for c in citations)
        covered, total = question_coverage(question, cited_text)
        if kept == [] or (total and covered / total < MIN_QUESTION_COVERAGE):
            _LOGGER.info("visitor answer refused: %s of %s key terms covered, %s sentences kept",
                     covered, total, len(kept or []))
            refused, reason, citations = True, "insufficient_relevant_evidence", []
            answer = ("Answer is not supported by the provided context: the passages found do not "
                      f"cover the question (they match {covered} of its {total} key terms).")
    return ChatTurn(
        question=question,
        answer=answer,
        refused=refused,
        refusal_reason=reason if isinstance(reason, str) else None,
        citations=citations,
        evidence=evidence,
        mode="retrieval",
        top_passage=dict(top) if top else None,
    )


def _build_overview_turn(
    question: str, chunks: list[dict[str, Any]], names: dict[str, str]
) -> ChatTurn:
    overview = build_overview(chunks, names, focus=overview_focus(question))
    answer = overview["answer"]
    if not overview["refused"]:
        answer = overview["label"] + "\n" + answer
    return ChatTurn(
        question=question,
        answer=answer,
        refused=bool(overview["refused"]),
        refusal_reason=overview["refusal_reason"],
        citations=list(overview["citations"]),
        evidence=list(overview["evidence"]),
        mode="overview",
        top_passage=None,
    )
