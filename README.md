# Measured RAG

**Measured RAG** is an evaluation-first retrieval-augmented question-answering project. It compares
retrieval strategies on a small, pinned NIST Cybersecurity Framework 2.0 corpus and publishes the
measured results with hash-verified provenance. It runs locally on CPU, with no paid services and no
LLM in the public demo.

- **Live demo:** https://measured-rag-jnkhushi.streamlit.app/
- **Release report:** [docs/RELEASE_REPORT.md](docs/RELEASE_REPORT.md)
- **Live verification:** [docs/production_verification.md](docs/production_verification.md)

> **Integrity:** every figure shown by the app comes from the published reports in
> `data/published/nist-only/`, whose SHA-256 values are pinned in
> `configs/deploy/public_reports.yaml`. The app refuses to load a report whose hash does not match.
> The evaluation is small (6 retrieval queries, 15 reliability cases, single runs) and is
> presented with those caveats; it is not a general benchmark.

## What the public demo offers

| Page | What it does |
|---|---|
| **Home** | What the project is, and the headline facts computed from the published reports. |
| **AI Workspace** | Upload up to 3 PDFs (or load two fictional samples) and ask questions. Answers are sentences copied verbatim from the PDFs, each with a numbered source (page and passage). Questions can be limited to chosen documents. When the passages do not cover the question, the answer is refused as insufficient evidence. Uploads live in that browser session's memory only and are wiped after 30 idle minutes. |
| **Explore Reliability** | The published NIST-only evaluations: strategy comparison (dense, BM25, hybrid RRF), the 54-configuration chunking/embedding ablation, all 972 ablation rows (search, filters, CSV export), the 15-case reliability run, and the methodology. Missing and not-applicable values are shown as such, never as zero. |
| **NIST corpus** | Ask questions of the pinned NIST CSF 2.0 index, list its documents and check index health. Read-only. |

The public entry point is `app/streamlit_public.py`. It forces read-only public mode: no write to the
NIST index, the document store or the reports is possible from the web.

## What is implemented

- Ingestion from a provenance manifest, fixed-size chunking, deterministic hashing embedder
  (384-dim) and optional sentence-transformers embedder.
- Local JSON vector index with a pinned, hash-verified NIST-only snapshot.
- Retrieval: dense, BM25 and hybrid reciprocal-rank fusion (`src/measured_rag/retrieval/`).
- Extractive grounded generator with citation validation; optional Ollama generator for local use.
- Evaluation: retrieval metrics (MRR, Hit rate@k, Recall@k, Precision@k), the ablation runner,
  and the reliability evaluation (answer, citation and refusal behaviour).
- Report publishing with sanitisation and CISA/local-path checks (`scripts/publish_reports.py`).
- Local Streamlit app with document management, Benchmark Lab and dashboards
  (`app/streamlit_app.py`), including cross-process file locking for the local document store.
- Visitor PDF workspace with per-session in-memory indexes and subprocess PDF extraction.

## Run locally

Requires Python 3.11 or newer (3.12 is used by the public deployment).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
.\.venv\Scripts\python.exe -m pip install -r app/requirements.txt
```

Local app (all features, including Benchmark Lab):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Public read-only demo, as deployed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_public.py
```

Checks:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe scripts/publish_reports.py --check
.\.venv\Scripts\python.exe scripts/startup_check.py
```

Reproducing the published results is described in
[docs/RELEASE_REPORT.md](docs/RELEASE_REPORT.md#10-reproducing-the-published-reliability-results).

## Documentation

- [Deployment and public demo](docs/DEPLOYMENT.md): entry point, isolation, limits, answer handling.
- [Release report](docs/RELEASE_REPORT.md): final test counts, verification, limitations.
- [Live verification](docs/production_verification.md).
- [Architecture](docs/architecture.md) and [Evaluation plan](docs/evaluation.md): early-milestone
  design documents, with status notes on what has since been built.
- [Windows 11 setup](docs/setup_windows.md).
- [Corpus sources and licensing](docs/corpus_sources.md).

## Corpus attribution and licensing caveats

- The public demo uses one source: a project-authored overview of NIST CSF 2.0
  (`nist-csf-2.0-overview`), recorded in `data/raw/nist_only_source_manifest.yaml`. It is not a
  substitute for the official NIST publication.
- Raw source files are not committed; only the pinned NIST-only index is. Earlier local work also
  used a CISA-derived excerpt; it is excluded from the public demo and its published reports.
- The project's MIT licence ([LICENSE](LICENSE)) covers original code only, not third-party
  materials, datasets, model weights or dependencies.

## Limitations

- Small evaluation: 6 retrieval queries (one with no answer), 15 reliability cases, single runs.
  Only 2 of the 54 ablation configurations have relevance labels comparable to the pinned index.
- Answers are extractive. Relevance and refusal decisions use lexical heuristics (key-term
  coverage, a small synonym table), not semantic verification. Paraphrases with no shared or
  listed-synonym words can be refused.
- Visitor isolation is logical (one shared app process), not process- or VM-level.
- Not validated for multi-user production, scaling or high availability.

## License

Original project code is licensed under the MIT License — see [LICENSE](LICENSE). Third-party
materials and dependencies remain under their respective terms.
