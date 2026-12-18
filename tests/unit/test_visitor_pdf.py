"""Visitor-isolated temporary PDF Q&A ("Try with your own PDF", public demo).

PDF inputs are generated in memory by tests/pdf_factory.py; they are test
inputs, not real deployment results. The two-visitor tests drive the real public
entry point (app/streamlit_public.py) with two independent Streamlit AppTest
sessions in one process, so they share module globals exactly as concurrent
sessions on one Streamlit server do.
"""

from __future__ import annotations

import hashlib
import re
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pypdf")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdf_factory import make_pdf  # noqa: E402

from measured_rag import deployment, visitor_pdf  # noqa: E402
from measured_rag.config.settings import get_settings  # noqa: E402
from measured_rag.deployment import ReadOnlyModeError  # noqa: E402
from measured_rag.visitor_pdf import (  # noqa: E402
    EphemeralIndex,
    VisitorPdfError,
    VisitorPdfLimits,
    VisitorWorkspace,
    sanitize_display_name,
)

REPO = Path(__file__).resolve().parents[2]
PUBLIC_ENTRY = REPO / "app/streamlit_public.py"
NIST_INDEX = REPO / "data/index/snapshots/nist-only-reliability-v1/nist-only-index.json"
NIST_MANIFEST = REPO / "data/raw/nist_only_source_manifest.yaml"
PDF_LABEL = "AI Workspace"

DOC_A = make_pdf([
    "Orbital maintenance manual.\nThe coolant pump must be inspected every 90 days by a certified technician.",
    "Spare filters are stored in locker seven of the lower deck.",
])
DOC_B = make_pdf([
    "Ferret husbandry notes.\nFerret colonies prefer warm burrows lined with fresh straw.",
    "Kits are weaned at roughly eight weeks of age.",
])


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def public(monkeypatch, tmp_path):
    monkeypatch.setenv("MEASURED_RAG_MODE", "public_demo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_dir"))
    get_settings.cache_clear()
    before = {p: _sha(p) for p in (NIST_INDEX, NIST_MANIFEST)}
    yield tmp_path
    get_settings.cache_clear()
    # The protected NIST snapshot is never modified by visitor activity.
    assert {p: _sha(p) for p in before} == before
    assert not (tmp_path / "data_dir").exists()


def _doc_ids(ws: VisitorWorkspace) -> set[str]:
    return {c["document_id"] for c in ws.index.all_chunks()}


# ------------------------------------------------------------------ workspace isolation (module level)


def test_two_workspaces_are_fully_isolated():
    a, b = VisitorWorkspace(), VisitorWorkspace()
    da = a.add_pdf("a.pdf", DOC_A)
    db = b.add_pdf("b.pdf", DOC_B)
    assert a.index is not b.index and a.documents is not b.documents and a.chat is not b.chat
    assert a.workspace_id != b.workspace_id and da.doc_id != db.doc_id
    assert _doc_ids(a) == {da.doc_id} and _doc_ids(b) == {db.doc_id}

    ta = a.ask("How often must the coolant pump be inspected?")
    assert not ta.refused and "90 days" in ta.answer
    assert all(c.startswith(da.doc_id) for c in ta.citations)
    assert {e["document_name"] for e in ta.evidence} == {"a.pdf"}

    # Visitor A asking about B's content never sees B's text.
    tx = a.ask("At what age are ferret kits weaned?")
    assert "eight weeks" not in tx.answer and "Ferret" not in tx.answer
    assert all(db.doc_id not in e["chunk_id"] for e in tx.evidence)
    assert len(b.chat) == 0 and len(a.chat) == 2

    tb = b.ask("At what age are ferret kits weaned?")
    assert "eight weeks" in tb.answer and all(c.startswith(db.doc_id) for c in tb.citations)

    # A cannot remove B's document by id; B's data is untouched.
    assert a.remove_document(db.doc_id) is False
    assert db.doc_id in b.documents and _doc_ids(b) == {db.doc_id}


def test_document_ids_are_server_generated_and_unpredictable():
    ws = VisitorWorkspace()
    ids = {ws.add_pdf("same-name.pdf", DOC_A).doc_id, ws.add_pdf("same-name.pdf", DOC_A).doc_id}
    assert len(ids) == 2
    for doc_id in ids:
        assert doc_id.startswith("pdf-") and len(doc_id) == 20
        int(doc_id[4:], 16)  # random hex, independent of the filename


def test_unknown_or_nist_document_ids_cannot_be_removed():
    ws = VisitorWorkspace()
    ws.add_pdf("a.pdf", DOC_A)
    for doc_id in ("nist-csf-2.0-overview", "../nist-only-index.json", "", "pdf-0000000000000000"):
        assert ws.remove_document(doc_id) is False
    assert len(ws.documents) == 1


# ------------------------------------------------------------------ filenames and paths


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\Windows\\System32\\config.pdf", "config.pdf"),
        ("C:\\Users\\victim\\secret.pdf", "secret.pdf"),
        ("/var/lib/app/../../root/.ssh/id_rsa.pdf", "id_rsa.pdf"),
        ("report\x00.pdf\x07", "report.pdf"),
        ("\u202egpj.pdf", "gpj.pdf"),  # bidi override removed
        ("...", "document.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
    ],
)
def test_filenames_are_display_only_and_sanitized(raw, expected):
    assert sanitize_display_name(raw) == expected


def test_long_filename_is_capped():
    assert len(sanitize_display_name("a" * 500 + ".pdf")) <= 80


def test_malicious_filenames_never_touch_the_filesystem(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = VisitorWorkspace()
    for name in ("../../evil.pdf", "..\\..\\evil.pdf", str(tmp_path / "abs.pdf"), "<script>alert(1)</script>.pdf"):
        doc = ws.add_pdf(name, DOC_A)
        assert "/" not in doc.display_name and "\\" not in doc.display_name
        ws.remove_document(doc.doc_id)
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path.parent / "evil.pdf").exists()


# ------------------------------------------------------------------ invalid inputs


def _encrypted() -> bytes:
    return make_pdf(["top secret"], encrypt_password="hunter2")


@pytest.mark.parametrize(
    "data,code",
    [
        (b"", "empty_file"),
        (b"MZ\x90\x00 not a pdf at all", "not_pdf"),
        (b"<html><body>fake</body></html>", "not_pdf"),
        (b"%PDF-1.7\n" + b"\x00garbage" * 200, "malformed"),
        (b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >>\nendobj\ntrailer << /Root 1 0 R >>\n%%EOF", "malformed"),
        (make_pdf([""]), "no_text"),
        (b"%PDF-1.7\n" + b"0" * (5 * 1024 * 1024), "too_large"),
    ],
)
def test_invalid_pdfs_are_rejected_safely(data, code):
    ws = VisitorWorkspace()
    with pytest.raises(VisitorPdfError) as exc:
        ws.add_pdf("x.pdf", data)
    assert exc.value.code == code
    msg = exc.value.message
    assert "Traceback" not in msg and "\\" not in msg and "/" not in msg
    assert str(REPO).lower() not in msg.lower() and "pypdf" not in msg.lower()
    assert ws.documents == {} and ws.index.count_chunks() == 0


def test_encrypted_pdf_is_rejected():
    ws = VisitorWorkspace()
    with pytest.raises(VisitorPdfError) as exc:
        ws.add_pdf("locked.pdf", _encrypted())
    assert exc.value.code == "encrypted" and ws.documents == {}


def test_pdf_with_empty_user_password_is_accepted():
    ws = VisitorWorkspace()
    doc = ws.add_pdf("owner-only.pdf", make_pdf(["Owner restricted but openable text."], encrypt_password=""))
    assert doc.chunk_count >= 1


def test_page_and_character_limits_truncate_with_notice():
    limits = VisitorPdfLimits(max_pages=2, max_chars_per_document=60)
    ws = VisitorWorkspace(limits)
    doc = ws.add_pdf("long.pdf", make_pdf([f"Page {i} has a sentence about topic {i}." for i in range(5)]))
    assert doc.page_count == 5 and doc.pages_indexed <= 2 and doc.char_count <= 60 and doc.truncated


def test_document_count_and_text_budget_limits():
    ws = VisitorWorkspace(VisitorPdfLimits(max_documents=2))
    ws.add_pdf("1.pdf", DOC_A)
    ws.add_pdf("2.pdf", DOC_B)
    with pytest.raises(VisitorPdfError) as exc:
        ws.add_pdf("3.pdf", DOC_A)
    assert exc.value.code == "document_limit"

    ws2 = VisitorWorkspace(VisitorPdfLimits(max_chars_per_workspace=50, max_chars_per_document=50))
    ws2.add_pdf("1.pdf", DOC_A)
    with pytest.raises(VisitorPdfError) as exc:
        ws2.add_pdf("2.pdf", DOC_B)
    assert exc.value.code == "text_budget"


def test_extraction_timeout_kills_worker(monkeypatch, tmp_path):
    slow = tmp_path / "slow_worker.py"
    slow.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(visitor_pdf, "_WORKER_PATH", slow)
    ws = VisitorWorkspace(VisitorPdfLimits(extraction_timeout_seconds=2))
    started = time.monotonic()
    with pytest.raises(VisitorPdfError) as exc:
        ws.add_pdf("slow.pdf", DOC_A)
    assert exc.value.code == "timeout" and time.monotonic() - started < 15


def test_worker_crash_is_reported_generically(monkeypatch, tmp_path):
    crash = tmp_path / "crash_worker.py"
    crash.write_text("raise SystemExit(137)\n", encoding="utf-8")
    monkeypatch.setattr(visitor_pdf, "_WORKER_PATH", crash)
    with pytest.raises(VisitorPdfError) as exc:
        VisitorWorkspace().add_pdf("x.pdf", DOC_A)
    assert exc.value.code == "too_complex"


def test_question_limits():
    ws = VisitorWorkspace(VisitorPdfLimits(max_questions=1, max_chat_turns=1))
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("anything")
    assert exc.value.code == "no_documents"
    ws.add_pdf("a.pdf", DOC_A)
    with pytest.raises(VisitorPdfError):
        ws.ask("   ")
    ws.ask("coolant pump " * 500)  # over-long question is truncated, not rejected
    assert len(ws.chat) == 1 and len(ws.chat[0].question) <= 1000
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("coolant")
    assert exc.value.code == "question_limit"


# ------------------------------------------------------------------ cleanup and expiry


def test_idle_workspace_expires_and_is_wiped():
    now = [1000.0]
    ws = VisitorWorkspace(VisitorPdfLimits(idle_ttl_seconds=60), clock=lambda: now[0])
    ws.add_pdf("a.pdf", DOC_A)
    ws.ask("coolant pump inspection")
    assert ws.index.count_chunks() > 0
    now[0] += 59
    assert not ws.is_expired()
    now[0] += 2
    assert ws.is_expired()
    assert ws.documents == {} and ws.chat == [] and ws.index.count_chunks() == 0
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("coolant")
    assert exc.value.code == "expired"


def test_expiry_timer_wipes_without_any_visitor_request():
    ws = VisitorWorkspace(VisitorPdfLimits(idle_ttl_seconds=1))
    ws.add_pdf("a.pdf", DOC_A)
    deadline = time.monotonic() + 10
    while ws.documents and time.monotonic() < deadline:
        time.sleep(0.2)
    assert ws.expired and ws.documents == {} and ws.index.count_chunks() == 0


def test_remove_and_reset_release_everything():
    ws = VisitorWorkspace()
    d1 = ws.add_pdf("a.pdf", DOC_A)
    ws.add_pdf("b.pdf", DOC_B)
    ws.ask("coolant pump")
    assert ws.remove_document(d1.doc_id)
    assert d1.doc_id not in _doc_ids(ws) and len(ws.documents) == 1
    ws.reset()
    assert ws.documents == {} and ws.chat == [] and ws.index.count_chunks() == 0 and not ws.expired


def test_removing_a_document_removes_its_text_from_earlier_answers():
    ws = VisitorWorkspace()
    a = ws.add_pdf("a.pdf", DOC_A)
    ws.add_pdf("b.pdf", DOC_B)
    about_a = ws.ask("How often must the coolant pump be inspected?")
    about_b = ws.ask("What bedding do ferret colonies prefer?")
    assert any(c.startswith(a.doc_id) for c in about_a.citations)
    assert about_b.citations and not any(c.startswith(a.doc_id) for c in about_b.citations)
    assert any(e["chunk_id"].startswith(a.doc_id) for e in about_b.evidence)  # retrieved, not cited

    assert ws.remove_document(a.doc_id)
    assert ws.chat == [about_b]  # the answer that quoted the document is gone; the other stays
    assert about_b.evidence and "coolant pump" not in repr(ws.chat)
    assert a.doc_id not in repr([(t.citations, t.evidence, t.top_passage) for t in ws.chat])
    ws.reset()


def test_active_workspace_capacity_is_released():
    limits = VisitorPdfLimits(max_active_workspaces=visitor_pdf.active_workspace_count() + 1)
    first = VisitorWorkspace(limits)
    first.add_pdf("a.pdf", DOC_A)
    second = VisitorWorkspace(limits)
    with pytest.raises(VisitorPdfError) as exc:
        second.add_pdf("b.pdf", DOC_B)
    assert exc.value.code == "capacity"
    first.reset()
    second.add_pdf("b.pdf", DOC_B)  # slot released by reset
    second.reset()


# ------------------------------------------------------------------ NIST / protected files


def test_ephemeral_index_never_reads_or_writes_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    idx = EphemeralIndex()
    with pytest.raises(PermissionError):
        idx.load()
    with pytest.raises(PermissionError):
        idx.reload()
    ws = VisitorWorkspace()
    ws.add_pdf("a.pdf", DOC_A)
    ws.index.save()  # no-op
    assert list(tmp_path.iterdir()) == []


def test_visitor_activity_in_public_mode_never_changes_nist_or_guards(public):
    before = _sha(NIST_INDEX)
    ws = VisitorWorkspace()
    doc = ws.add_pdf("a.pdf", DOC_A)
    ws.ask("What is the NIST Cybersecurity Framework?")
    assert _sha(NIST_INDEX) == before
    nist_text = NIST_INDEX.read_text(encoding="utf-8")
    assert doc.doc_id not in nist_text and "coolant" not in nist_text
    # Global read-only guards are still enforced after visitor activity.
    with pytest.raises(ReadOnlyModeError):
        deployment.ensure_writable("writing an index")
    from measured_rag.indexing.local_store import LocalVectorStore

    nist_store = LocalVectorStore(NIST_INDEX)
    with pytest.raises(ReadOnlyModeError):
        nist_store.save()
    assert _sha(NIST_INDEX) == before


# ------------------------------------------------------------------ two real app sessions (public entry point)


def _open_pdf_page(testing):
    at = testing.AppTest.from_file(str(PUBLIC_ENTRY), default_timeout=120)
    at.run()
    at.radio(key="mr_nav").set_value(PDF_LABEL).run()
    assert not at.exception and not at.error
    return at


def _texts(at) -> str:
    out = []
    for kind in ("markdown", "caption", "info", "error", "warning", "success", "code", "text", "json"):
        for el in getattr(at, kind, []):
            out.append(str(getattr(el, "value", "")))
            out.append(str(getattr(el, "label", "")))
    for el in at.expander:
        out.append(str(el.label))
    return "\n".join(out)


def _workspace(at) -> VisitorWorkspace:
    return at.session_state["visitor_pdf_workspace"]


def test_two_visitors_in_the_public_app_are_isolated(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    alice, bob = _open_pdf_page(testing), _open_pdf_page(testing)

    alice.file_uploader[0].upload("alice-manual.pdf", DOC_A, "application/pdf").run()
    assert not alice.exception and not alice.error, [e.value for e in alice.error]
    bob.file_uploader[0].upload("bob-ferrets.pdf", DOC_B, "application/pdf").run()
    assert not bob.exception and not bob.error

    wa, wb = _workspace(alice), _workspace(bob)
    assert wa is not wb and wa.index is not wb.index
    assert [d.display_name for d in wa.documents.values()] == ["alice-manual.pdf"]
    assert [d.display_name for d in wb.documents.values()] == ["bob-ferrets.pdf"]
    assert "alice-manual.pdf" in _texts(alice) and "bob-ferrets.pdf" not in _texts(alice)
    assert "bob-ferrets.pdf" in _texts(bob) and "alice-manual.pdf" not in _texts(bob)

    alice.chat_input[0].set_value("How often must the coolant pump be inspected?").run()
    assert not alice.exception and not alice.error
    ta = _texts(alice)
    assert "90 days" in ta and "Ferret" not in ta

    bob.chat_input[0].set_value("How often must the coolant pump be inspected?").run()
    tb = _texts(bob)
    assert "90 days" not in tb and "coolant pump must be inspected" not in tb
    assert "alice-manual.pdf" not in tb
    bob.chat_input[0].set_value("At what age are kits weaned?").run()
    assert "eight weeks" in _texts(bob)

    # Follow-up in the same session keeps history; the other visitor's chat is separate.
    alice.chat_input[0].set_value("Where are spare filters stored?").run()
    assert len(wa.chat) == 2 and len(wb.chat) == 2
    assert all("ferret" not in t.question.lower() for t in wa.chat)
    assert "locker seven" in _texts(alice)

    # Removing in one session leaves the other untouched.
    next(b for b in alice.button if b.label == "Remove").click().run()
    assert wa.documents == {} and len(wb.documents) == 1
    next(b for b in bob.button if b.label == "Reset workspace").click().run()
    assert wb.documents == {} and wb.chat == []


def test_hostile_filename_is_rendered_as_plain_text(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    name = "<img src=x onerror=alert(1)>[click](evil.example) ..%2F..%2Fx.pdf"
    at.file_uploader[0].upload(name, DOC_A, "application/pdf").run()
    assert not at.exception and not at.error
    rendered = "\n".join(str(m.value) for kind in ("markdown", "success", "caption") for m in getattr(at, kind))
    # Every markup character is backslash-escaped, so nothing renders as HTML or a link.
    assert not re.search(r"(?<!\\)<img", rendered) and not re.search(r"(?<!\\)\]\(evil", rendered)
    assert "\\<img" in rendered
    assert any("onerror" in str(t.value) for t in at.text)  # listed literally via st.text
    assert [d.display_name for d in _workspace(at).documents.values()] == [sanitize_display_name(name)]


def test_crafted_filename_rejected_by_streamlit_reveals_nothing(public):
    # Browsers cannot send "/" in a filename; only a crafted request can. Streamlit
    # rejects it before the page runs. The visitor sees only the generic message
    # (client.showErrorDetails="none" in the public entry point), and no workspace
    # data is created.
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    at.file_uploader[0].upload("evil.example/x.pdf/", DOC_A, "application/pdf").run()
    shown = " ".join(str(getattr(e, "message", "")) + str(getattr(e, "stack_trace", "")) for e in at.exception)
    assert "Traceback" not in shown and "File \"" not in shown
    assert str(REPO).lower() not in shown.lower() and "site-packages" not in shown
    ws = at.session_state["visitor_pdf_workspace"]
    assert ws.documents == {}


@pytest.mark.parametrize(
    "data,fragment",
    [
        (_encrypted(), "password-protected"),
        (b"not a pdf", "not a PDF"),
        (make_pdf([""]), "No extractable text"),
    ],
)
def test_app_shows_safe_errors_for_bad_uploads(public, data, fragment):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    at.file_uploader[0].upload("bad.pdf", data, "application/pdf").run()
    assert not at.exception
    errors = " ".join(str(e.value) for e in at.error)
    assert fragment in errors
    assert "Traceback" not in errors and str(REPO).lower() not in errors.lower()
    assert _workspace(at).documents == {}


def test_page_is_not_offered_in_local_mode(monkeypatch):
    monkeypatch.delenv("MEASURED_RAG_MODE", raising=False)
    sys.path.insert(0, str(REPO))
    from app import streamlit_app as sa

    assert PDF_LABEL not in " ".join(sa.page_options(read_only=False))
    assert PDF_LABEL in " ".join(sa.page_options(read_only=True))


# ------------------------------------------------------------------ AI Workspace: scope, preview, multi-upload


def test_questions_search_only_the_selected_documents():
    ws = VisitorWorkspace()
    da, db = ws.add_pdf("a.pdf", DOC_A), ws.add_pdf("b.pdf", DOC_B)
    both = ws.ask("At what age are ferret kits weaned?")
    assert "eight weeks" in both.answer and both.searched == ["a.pdf", "b.pdf"]

    only_a = ws.ask("At what age are ferret kits weaned?", [da.doc_id])
    assert only_a.searched == ["a.pdf"]
    assert "eight weeks" not in only_a.answer
    assert all(e["chunk_id"].startswith(da.doc_id) for e in only_a.evidence)
    only_b = ws.ask("At what age are ferret kits weaned?", [db.doc_id])
    assert "eight weeks" in only_b.answer and all(c.startswith(db.doc_id) for c in only_b.citations)
    # The full index is unchanged by scoped questions.
    assert _doc_ids(ws) == {da.doc_id, db.doc_id}

    overview = ws.ask("What is this document about?", [db.doc_id])
    assert all(e["chunk_id"].startswith(db.doc_id) for e in overview.evidence)


def test_selection_accepts_only_own_documents():
    ws, other = VisitorWorkspace(), VisitorWorkspace()
    ws.add_pdf("a.pdf", DOC_A)
    foreign = other.add_pdf("b.pdf", DOC_B)
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("How often must the coolant pump be inspected?", [])
    assert exc.value.code == "no_selection"
    with pytest.raises(VisitorPdfError) as exc:
        ws.ask("At what age are ferret kits weaned?", [foreign.doc_id])
    assert exc.value.code == "no_selection"
    assert ws.questions_asked == 0


def test_page_preview_is_the_indexed_text_and_is_deleted_with_the_document():
    ws = VisitorWorkspace()
    doc = ws.add_pdf("a.pdf", DOC_A)
    assert "coolant pump" in ws.page_preview(doc.doc_id, 1)
    assert "locker seven" in ws.page_preview(doc.doc_id, 2)
    assert ws.page_preview(doc.doc_id, 0) is None and ws.page_preview(doc.doc_id, 3) is None
    assert ws.page_preview("pdf-unknown", 1) is None
    ws.remove_document(doc.doc_id)
    assert ws.page_text == {} and ws._indexed == {} and ws.page_preview(doc.doc_id, 1) is None
    ws.add_pdf("a.pdf", DOC_A)
    ws.reset()
    assert ws.page_text == {} and ws._indexed == {}


def test_full_workspace_journey_in_the_public_app(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    # Two PDFs in one upload.
    at.file_uploader[0].upload("manual.pdf", DOC_A, "application/pdf").upload(
        "ferrets.pdf", DOC_B, "application/pdf").run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    ws = _workspace(at)
    assert sorted(d.display_name for d in ws.documents.values()) == ["ferrets.pdf", "manual.pdf"]
    text = _texts(at)
    assert "manual.pdf" in text and "ferrets.pdf" in text and "passages indexed" in text
    assert "2 of 2 pages" in text

    # Preview the extracted text of the second page.
    a_id = next(d.doc_id for d in ws.documents.values() if d.display_name == "manual.pdf")
    at.number_input(key=f"visitor_pdf_preview_{a_id}").set_value(2).run()
    assert "locker seven" in _texts(at)

    # Search only the manual: a ferret question finds no ferret evidence.
    b_id = next(d for d in ws.documents if d != a_id)
    at.checkbox(key=f"visitor_pdf_sel_{b_id}").uncheck().run()
    at.chat_input[0].set_value("At what age are ferret kits weaned?").run()
    assert not at.exception
    turn = ws.chat[-1]
    assert turn.searched == ["manual.pdf"] and "eight weeks" not in turn.answer

    # Search both: answered with a citation and a page reference.
    at.checkbox(key=f"visitor_pdf_sel_{b_id}").check().run()
    at.chat_input[0].set_value("At what age are ferret kits weaned?").run()
    turn = ws.chat[-1]
    assert "eight weeks" in turn.answer and turn.citations
    assert any(e["page"] == 2 and e["document_name"] == "ferrets.pdf" for e in turn.evidence)
    text = _texts(at)
    assert "Searched 2 documents" in text and len(ws.chat) == 2  # history kept

    # An unsupported question is reported as insufficient evidence.
    at.chat_input[0].set_value("What is the boiling point of tungsten?").run()
    if ws.chat[-1].refused:
        assert "Insufficient evidence" in _texts(at)

    # Deselecting everything disables asking.
    for d in ws.documents:
        at.checkbox(key=f"visitor_pdf_sel_{d}").uncheck()
    at.run()
    assert at.chat_input[0].disabled and "Select at least one document" in _texts(at)

    # Remove one document, then reset the workspace.
    next(b for b in at.button if b.label == "Remove").click().run()
    assert len(ws.documents) == 1 and not at.exception
    next(b for b in at.button if b.label == "Reset workspace").click().run()
    assert ws.documents == {} and ws.chat == [] and ws.page_text == {}
    assert "No documents yet" in _texts(at)


def test_uploading_more_files_than_the_limit_adds_only_what_fits(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    up = at.file_uploader[0]
    for i in range(4):
        up = up.upload(f"doc{i}.pdf", DOC_A, "application/pdf")
    up.run()
    assert not at.exception
    assert len(_workspace(at).documents) == 3
    assert "1 file(s) not added" in _texts(at)


def test_sample_documents_load_and_suggested_question_is_answered_with_numbered_sources(public):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = _open_pdf_page(testing)
    next(b for b in at.button if b.label == "Load sample documents").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    ws = _workspace(at)
    assert sorted(d.display_name for d in ws.documents.values()) == [
        "checkout-outage-postmortem.pdf", "northwind-employee-handbook.pdf"]
    next(b for b in at.button if b.label == "What caused the checkout outage?").click().run()
    assert not at.exception and not at.error
    turn = ws.chat[-1]
    assert not turn.refused and turn.citations
    shown = [str(t.value) for t in at.text]
    answer = next(s for s in shown if "caused by a configuration change" in s)
    assert "[1]" in answer and "chunk_id=" not in answer and "Citations:" not in answer


def test_display_answer_numbers_citations_without_changing_sentences():
    from app.ui.pages.pdf_playground import display_answer

    raw = ("Grounded extractive answer (selected from retrieved evidence; not an LLM-generated answer):\n"
           "- First sentence. [chunk_id=pdf-a:p1:c0]\n- Second sentence. [chunk_id=pdf-b:p2:c1]\n\n"
           "Citations: [pdf-a:p1:c0, pdf-b:p2:c1]")
    assert display_answer(raw, {"pdf-a:p1:c0": 1, "pdf-b:p2:c1": 2}) == (
        "- First sentence. [1]\n- Second sentence. [2]")
    refused = "Answer is not supported by the provided context. Retrieved chunk_ids: ['pdf-a:p1:c0']"
    assert display_answer(refused, {}) == "Answer is not supported by the provided context."

def _samples_workspace():
    ws = VisitorWorkspace()
    for p in sorted((REPO / "app" / "assets" / "samples").glob("*.pdf")):
        ws.add_pdf(p.name, p.read_bytes())
    return ws


@pytest.mark.parametrize("question", [
    "What are the six CSF 2.0 Functions: Govern, Identify, Protect, Detect, Respond, Recover?",
    "What are the six CSF 2.0 Functions?",
    "How many days does a ferret pregnancy last?",
])
def test_off_topic_question_sharing_one_common_word_is_refused(question):
    # I-1 (production verification): one shared everyday word ("six", "days") must not
    # be enough for an answer; the cited passages must cover the question's key terms.
    turn = _samples_workspace().ask(question)
    assert turn.refused and turn.refusal_reason == "insufficient_relevant_evidence"
    assert turn.citations == [] and "key terms" in turn.answer


def test_suggested_sample_questions_are_still_answered():
    from app.ui.pages.pdf_playground import SAMPLE_QUESTIONS

    ws = _samples_workspace()
    for question in [q for qs in SAMPLE_QUESTIONS.values() for q in qs]:
        turn = ws.ask(question)
        assert not turn.refused and turn.citations, question


def test_question_coverage_counts_key_terms():
    from measured_rag.visitor_pdf import question_coverage

    assert question_coverage("What is the capital of France?", "Paris is lovely.") == (0, 2)
    assert question_coverage("Where are spare filters stored?", "Spare filters are stored in locker seven.") == (3, 3)
    assert question_coverage("what is it", "anything") == (0, 0)

# ------------------------------------------------------------------ answer quality (visitor refinement)

ANSWERABLE = [  # (question, phrase the answer must contain) - direct, paraphrase, reordered, filler
    ("How many vacation days do employees get?", "28 days"),
    ("How much holiday do staff receive each year?", "28 days"),
    ("Employees get how many days of vacation?", "28 days"),
    ("Could you please tell me, in simple terms, how many vacation days employees get?", "28 days"),
    ("For how many minutes was the checkout service down?", "47 minutes"),
    ("How quickly do I need to report a lost laptop?", "within one hour"),
    ("Can unused vacation days be carried over?", "carried over"),
    # the shared selector misses this sentence; it is recovered from the cited passage
    ("How much money is there for setting up a home office?", "600 euros"),
]


@pytest.mark.parametrize("question,phrase", ANSWERABLE)
def test_valid_questions_are_not_falsely_refused(question, phrase):
    turn = _samples_workspace().ask(question)
    assert not turn.refused and phrase in turn.answer and turn.citations


@pytest.mark.parametrize("question", [
    "What is the policy on company cars?", "Who won the football world cup in 2018?",
    "What is the boiling point of tungsten?",
])
def test_off_topic_questions_are_not_falsely_accepted(question):
    assert _samples_workspace().ask(question).refused


def test_weakly_related_and_duplicate_sentences_are_dropped():
    ws = _samples_workspace()
    turn = ws.ask("How many vacation days do employees get?")
    assert "remotely" not in turn.answer and "Equipment" not in turn.answer
    turn = ws.ask("How often are fully remote arrangements reviewed?")
    sentences = [ln for ln in turn.answer.splitlines() if ln.startswith("- ")]
    assert len(sentences) == 1 and "PARENTAL" not in turn.answer
    assert len(turn.citations) == 1


def test_every_answer_sentence_is_contained_in_its_cited_passage():
    from measured_rag.visitor_answer import ANSWER_LINE_RE, supported

    ws = _samples_workspace()
    for question, _ in ANSWERABLE:
        turn = ws.ask(question)
        texts = {e["chunk_id"]: e["text"] for e in turn.evidence}
        for line in turn.answer.splitlines():
            m = ANSWER_LINE_RE.match(line)
            if m:
                assert m.group(2) in turn.citations and supported(m.group(1), texts[m.group(2)])


def test_two_part_question_keeps_both_cited_sentences():
    ws = VisitorWorkspace()
    ws.add_pdf("manual.pdf", DOC_A)
    turn = ws.ask("How often is the coolant pump inspected and where are spare filters stored?")
    assert not turn.refused and len(turn.citations) == 2
    assert "90 days" in turn.answer and "locker seven" in turn.answer


def test_refine_answer_drops_unsupported_and_duplicate_lines():
    from measured_rag.visitor_answer import refine_answer

    raw = ("Grounded extractive answer (selected from retrieved evidence; not an LLM-generated answer):\n"
           "- The pump is inspected every 90 days. [chunk_id=a]\n"
           "- inspected every 90 days. [chunk_id=b]\n"
           "- The pump is painted blue. [chunk_id=a]\n\nCitations: [a, b]")
    passages = {"a": "The pump is inspected every 90 days.", "b": "is inspected every 90 days. Other."}
    answer, cites = refine_answer("How often is the pump inspected?", raw, passages, list(passages.values()))
    assert cites == ["a"] and "painted" not in answer and answer.count("[chunk_id=") == 1
    assert refine_answer("q", "no sentence lines", passages, [])[1] is None


def test_refine_answer_recovers_a_missed_sentence_only_from_cited_passages():
    from measured_rag.visitor_answer import refine_answer

    raw = ("Grounded extractive answer (selected from retrieved evidence; not an LLM-generated answer):\n"
           "- Every employee receives a laptop for the home office. [chunk_id=a]\n\nCitations: [a]")
    passages = {"a": "Every employee receives a laptop for the home office. A one-time home office "
                     "allowance of 600 euros covers a desk.",
                "b": "The home office money is 900 euros for everyone in this other passage."}
    answer, cites = refine_answer("How much money is there for a home office?", raw, passages,
                                  list(passages.values()))
    assert "600 euros" in answer and "900" not in answer and cites == ["a"]
