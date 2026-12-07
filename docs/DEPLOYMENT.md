# Deployment and startup readiness

## Installation

Supported Python version: 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
```

## Configuration

Copy `.env.example` to `.env` and adjust values. Do not commit secrets.

Required runtime resources:

- A configured NIST-only index path.
- A compatible embedding configuration.

## Running

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

## Startup diagnostics

```powershell
.\.venv\Scripts\python.exe scripts/startup_check.py
```

## Public demo (Streamlit Community Cloud)

- Entry point: `app/streamlit_public.py`. Dependencies: `app/requirements.txt`. Python 3.12.
- The entry point forces `MEASURED_RAG_MODE=public_demo`. In that mode the app serves only the
  NIST-only snapshot pinned (by SHA-256) in `configs/deploy/public_demo.yaml`. Every persistent
  write is refused on the server side, and uncaught errors show no tracebacks to visitors
  (`client.showErrorDetails = "none"`).
- `.streamlit/config.toml` sets `server.maxUploadSize = 10`. Streamlit rejects larger upload
  requests with HTTP 413. That is the same 10 MB as the local document limit.
- Pages: Home, AI Workspace (visitor PDFs), Explore Reliability (the published, hash-verified
  NIST-only reports, including all 972 ablation rows with CSV export) and NIST corpus (Ask,
  Documents and Index health, read-only).
- **Redeploying:** Streamlit Community Cloud did not always pick up a push to `main` by itself
  during this project. After pushing, check the live app for the change; if it is missing, use
  **Reboot app** in the Streamlit Cloud dashboard (requires the owner's sign-in). A push alone
  is not evidence of a deploy.

### AI Workspace: questions about your own PDFs (public demo only)

This is a separate page in the public demo. Visitors can ask questions about their own PDFs. The
page is not shown in local mode, and it never reads or writes the NIST index or the local
document store.

**Isolation**

- Each browser session gets one `VisitorWorkspace` (`src/measured_rag/visitor_pdf.py`), stored only
  in that session's server-side `st.session_state`.
- There is no global registry, cache or singleton holding visitor data, and no workspace can be
  looked up by an identifier.
- Workspace and document IDs are random and generated on the server (`secrets`). Visitor filenames
  are display labels only. They are sanitized and never used as paths or keys.

**Storage**

- Uploaded bytes are never written to disk by the app.
- Text is extracted by a short-lived subprocess (`_pdf_extract_worker.py`, run with
  `python -I`). It receives the bytes on stdin and returns JSON on stdout.
- Each workspace has its own in-memory `EphemeralIndex`: its `save()` does nothing and `load()`
  is refused.
- Retrieval reuses the existing pipeline: `run_local_query` with hybrid RRF, the hashing-384
  embedder and the extractive generator. Nothing is persisted, and no LLM or paid service is used.

**Answer handling (`src/measured_rag/visitor_pdf_text.py`, visitor PDFs only)**

- Before chunking, extracted page text is normalised:
  - NFKC Unicode normalisation;
  - control, format and private-use characters removed (for example a bullet glyph extracted
    as U+0007); at the start of a line they become list markers;
  - visually wrapped lines joined into sentences, keeping headings, list items, title and
    tagline lines, and page boundaries. Numbered headings stay attached to their paragraph,
    where the shared extractive selector can match them.
- Document-level questions get a positional answer built from the document's structure,
  labelled as not relevance-ranked:
  - "What is this about?": the opening sentences plus one sentence each from sections
    labelled objective, problem, approach (for example "How the Project Works"), outcomes
    and conclusion, in document order.
  - "What is the main objective?": the labelled objective section only. Sentences from other
    sections are never borrowed. With no usable objective section, the answer says so and is
    refused.
  - "Key takeaways": the conclusion and outcomes sections.
  - Numbered headings ("1. Main Objective") and headings glued to their paragraph are
    recognised. Titles, taglines, dates, metadata lines and labelled notes (such as
    "NOTE - ...") are excluded, and repeated sentences are shown once.
  - Every sentence is verbatim from, and cited to, one passage, shown with its page and
    passage ID. A sentence that no single passage contains is dropped. With no usable
    sentence, the answer is refused.
  - These answers cite section passages (IDs ending `:s<n>`). They are chunked one labelled
    section at a time, so a cited passage never runs into the next section. They are kept in
    the workspace's memory beside the retrieval index, not in it, and are wiped with it.
    Retrieval passages (`:c<n>`) and their ranking are unchanged.
- Questions with no content words get "please ask a more specific question".
- Retrieval answers are refined after the shared generator, for visitor documents only
  (`src/measured_rag/visitor_answer.py`):
  - every sentence must be contained, word for word, in the passage it cites, or it is dropped;
  - sentences are scored by the question's key terms (IDF-weighted, with a small synonym table
    and prefix matching for word forms). Sentences scoring below half of the best are dropped,
    near-duplicates (for example from chunk overlap) are shown once, and at most 3 are kept;
  - for "how much / how many / how long / when" questions, sentences stating a number rank
    higher;
  - complete sentences of the passages the generator already cited are also candidates, so a
    sentence the shared selector missed can still be shown. Uncited passages are never mined.
- Coverage gate: if the cited passages contain fewer than half of the question's key terms,
  the answer is refused as insufficient evidence (`MIN_QUESTION_COVERAGE = 0.5` in
  `visitor_pdf.py`). The reason code is logged, not shown to the visitor.
- Retrieval answers: a numbered section heading that the shared extractive selector kept at
  the start of a sentence ("The Problem Official monitoring ...") is removed from the displayed
  sentence. This happens only when the cited passage has that heading on its own numbered line
  directly before the sentence. The rest of the sentence is unchanged, and citations are not
  affected.
- Every retrieval answer also shows the retrieval rank-1 passage, marked as cited or not cited.
  When the answer does not cite it, the page says it is ranked by retrieval score only and may
  not support the answer. In the evidence list, each passage is marked "cited in the answer" or
  "retrieved, not cited".
- The shared extractive generator, retrievers, embedder, thresholds and the NIST pipeline
  are unchanged.

**Extraction safeguards**

- `%PDF-` signature check and size check before parsing.
- pypdf decompression and parsing limits tightened, and embedded files disabled.
- 20 s wall-clock timeout; the worker is killed on timeout.
- On Linux, the worker also has a 512 MB address-space limit, a CPU-time limit and a zero
  file-size limit.
- At most 2 extractions run at once.
- Encrypted PDFs are rejected, unless they open with an empty password.
- Image-only PDFs are rejected; there is no OCR.

**Limits**

| Limit | Value |
| --- | --- |
| File size | 5 MB per file |
| PDFs per session | 3 |
| Pages indexed per PDF | first 50 |
| Characters per document | 150,000 |
| Characters per session | 300,000 |
| Question length | 1,000 characters |
| Chat history kept | 20 turns |
| Questions per session | 200 |
| Active workspaces with documents, server-wide | 25 |

**Cleanup**

- Visitors can remove one document or start a fresh session.
- After 30 minutes of inactivity, a per-workspace timer wipes the documents, index and chat, even
  if the visitor never returns.
- When a browser session ends, Streamlit drops its session state (by default 120 s after
  disconnect) and the workspace is garbage-collected.
- Everything is lost on app restart, which is by design.

**Known limitations**

- Visitor data is held in the memory of the single shared app process, so isolation is logical,
  not process- or VM-level.
- Streamlit keeps uploaded bytes in memory for the session until the uploader widget is replaced.
  The page replaces it after each upload.
- A crafted upload request whose filename Streamlit itself rejects (for example, a name containing
  `/`) produces Streamlit's generic error for that visitor only. Browsers cannot send such names.
- Answers are extractive passages with lexical-heuristic checks, not semantic verification.
- Do not upload confidential or personal data; the page says so to visitors.

Dependency: `pypdf==7.2.0` (pure Python) is listed in `app/requirements.txt` only. Without it, the
page reports that PDF processing is unavailable, and the PDF tests are skipped.

## Limitations

This is a local-first application. It has not been validated for multi-user production, horizontal scaling, high availability, or production security certification.