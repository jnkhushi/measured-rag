# Release report — Measured RAG public demo

- **Date:** 2026-12-07
- **Commit ID note:** the tested commit was `cfef013` when these checks ran. On 2026-12-15 its commit
  message was edited, which changed its ID to `86ca48c`; its files are identical. Recorded command output
  below keeps the original ID.
- **Final tested code commit:** `86ca48c5c45a97d53a01b620507ee1c34d45d0bd` (`main`). This report and the
  verification document are committed in a documentation-only commit on top of it; no code changed
  after the tests below.
- **Status vocabulary:** PASS, FAIL, BLOCKED (could not be done without access I do not have),
  NOT TESTED (deliberately not run; reason given).

## 1. Final commit

| Check | Status | Evidence |
|---|---|---|
| `86ca48c` is on GitHub `main` | PASS | `git ls-remote origin main` → `cfef013a98807ae843eaa7a5874d74fc6054dcdc`. Pushed as a fast-forward from `8d3f564`; no force-push. |
| Protected files unchanged | PASS | Index `data/index/snapshots/nist-only-reliability-v1/nist-only-index.json` sha256 `7193667ddf43…04eec78`; manifest `data/raw/nist_only_source_manifest.yaml` sha256 `6a3bf4c2ab85…4d8fea5`. `git diff 8d3f564 -- data configs` is empty. |

## 2. Deployment

| Check | Status | Evidence |
|---|---|---|
| URL | — | https://measured-rag-jnkhushi.streamlit.app/ (entry point `app/streamlit_public.py`, dependencies `app/requirements.txt`) |
| Live app serves `86ca48c` code | PASS | Behaviour that only `86ca48c` has is live: the home-office question now includes the 600-euro sentence ([production_verification.md](production_verification.md), 8.1). |
| Exact deployed SHA | BLOCKED | The app does not expose its commit, and the Streamlit Cloud dashboard needs the owner's sign-in. |
| Streamlit Cloud settings (branch, entry point, Python version) | BLOCKED | Same reason. The live pages match `app/streamlit_public.py` on `main`. |
| Redeploy behaviour | Note | Earlier pushes needed a manual **Reboot app** in the dashboard. This one was picked up without a reboot request. Check the live app after each push. |

## 3. Tests

All commands run from the repository root on Windows 11, Python 3.14.6 in `.venv`, with
`PYTHONDONTWRITEBYTECODE=1`, `MEASURED_RAG_MODE` unset and temp files on `D:`.

| Check | Command | Result |
|---|---|---|
| Full test suite (run 1) | `python -m pytest -q -p no:cacheprovider -o addopts="" --basetemp D:/…/.pytest_tmp_mr --durations=10` | **1013 passed, 3 skipped**, exit 0, 118 s |
| Full test suite (run 2) | same, with `-rs` | **1013 passed, 3 skipped**, exit 0, 103 s |
| Concurrency (3 parallel processes) | 3 × `python -m pytest …` at once over `test_ablation_rows_and_labels.py`, `test_document_upload_p32.py`, `test_document_update_m2.py`, `test_file_lock_p32.py`, `test_visitor_pdf.py` | 116 passed in each process |
| Lint | `python -m ruff check .` | All checks passed |
| Published-report integrity | `python scripts/publish_reports.py --check` | exit 0 |
| Public startup diagnostics | `MEASURED_RAG_MODE=public_demo python scripts/startup_check.py` | exit 0; NIST-only snapshot and manifest verified, fingerprint matches |

**Skipped tests (environmental, not failures):** `test_app_storage_m1.py:187` (8.3 short names
unavailable on this volume), `test_app_storage_r1.py:155` (opt-in: maps a temporary drive letter),
`test_evaluation_benchmark.py:84` (local stage index not present).

**Test failures found and resolved.** On `8d3f564` the full suite had 14–16 failures in the
cross-process lock tests ("timed out waiting for child process result"), and the run took more than
17 minutes. The tests passed in isolation. Root cause:

1. `tests/unit/test_ablation_rows_and_labels.py`, added in `8d3f564`, runs Streamlit `AppTest` on
   `app/streamlit_public.py`. AppTest leaves that script registered as `sys.modules["__main__"]`.
2. The lock tests start child processes with the `spawn` method, which re-executes `__main__` in
   each child before running its target. Each child therefore ran `app/streamlit_public.py`, which
   forces `MEASURED_RAG_MODE=public_demo`.
3. In public mode the lock refuses to open its file, so the child failed with
   `LockAcquisitionError: … ReadOnlyModeError`. Children that never reported back made the parent
   wait out its 60 s limit.

The fault was reproduced deterministically: that test file followed by `test_document_upload_p32.py`
gave 1 failed, 5 passed, and the child traceback showed the `ReadOnlyModeError`. A direct check showed
`multiprocessing.spawn.get_preparation_data()["init_main_from_path"]` pointing at the Streamlit script
after an AppTest run. Spawn start-up on its own took 0.5 s, so load was not the cause.

**Fix:** an autouse fixture in `tests/conftest.py` restores `sys.modules["__main__"]` after every
test. No assertion, timeout or skip was changed. The same combination then passed (47 passed,
17 s), and so did the full suite. This was a test-isolation defect; the product code was not at fault.

## 4. Functional results (live, after `86ca48c`)

Full evidence is in [production_verification.md](production_verification.md), section 8.

| Area | Status | Summary |
|---|---|---|
| Home | PASS | Hero, four facts computed from the published reports, both entry points. |
| AI Workspace: samples, upload, selection, remove, reset, deselect-all, invalid upload, source popovers | PASS | All exercised with real clicks and typing. Answers came only from the selected documents. |
| Answer quality: direct, paraphrase, synonym, off-topic, other-corpus | PASS, one PARTIAL | "Why did checkout go down?" is answered without the cause sentence (see limitations). |
| Explore Reliability: 5 sections | PASS | 0 exceptions; no CISA text. |
| 972-row table: search, filter, pagination | PASS | 972 → 162 (search) → 6 (comparable labels); page 20 shows rows 951–972. |
| 972-row CSV | PASS (button), NOT TESTED (file) | The button tracks the filter; no file was downloaded live. CSV content is unit-tested. |
| NIST corpus | PASS | Read-only; readable sources "NIST CSF 2.0 overview · passage N"; no raw markers or codes. |
| Mobile 375 px | PASS | No horizontal overflow on any page; source chips wrap and show the page. |

Local answer-quality set (23 questions on the two samples: 17 answerable, covering direct,
paraphrase, synonym, reordered, filler, multi-part and number questions, and 6 that must be
refused): 23 of 23 as expected. Regression tests:
`tests/unit/test_visitor_pdf.py` (163 visitor tests including `test_visitor_pdf_quality.py`).

## 5. Security and privacy

| Check | Status | Evidence |
|---|---|---|
| Uploads are session-only | PASS (live) | A second browser session saw "0 of 3", no messages and none of the first session's file names. |
| Uploads never written to server disk | NOT TESTED live | The Streamlit Cloud filesystem cannot be inspected. In code, `EphemeralIndex` refuses save and load, and extraction runs in a subprocess on in-memory bytes. Unit tests cover this. |
| Expiry and limits | PASS (unit tests) | 30-minute idle wipe (timer-driven), 3 PDFs, 5 MB, 50 pages, character, question and workspace caps: `test_visitor_pdf.py`. Not waited out live. |
| Visitor workspace isolated from the NIST index | PASS (live + tests) | A NIST question in the workspace was refused; no NIST passages appeared. |
| NIST corpus read-only in public mode | PASS (live) | No uploaders; only Ask and Clear. |
| Report hashes valid, fail-closed loading | PASS | `publish_reports.py --check` exit 0; startup check verifies the pins. |
| No CISA or mixed-corpus content | PASS | No "cisa" in the published reports or the app UI sources (`git grep -i cisa -- data/published app/ui`), nor in any live page tested. |
| No secrets or private local paths committed | PASS | `git grep` for user-profile paths, the owner's e-mail, and `sk-`, `ghp_` and `AKIA` key patterns found nothing. |
| No new dependencies or paid services | PASS | `pyproject.toml`, `uv.lock` and `app/requirements.txt` unchanged in this release. No LLM, API key or paid service is used. |

## 6. Dataset provenance and integrity

- **Corpus:** one project-authored overview of NIST CSF 2.0 (`nist-csf-2.0-overview`), indexed into
  the pinned snapshot (5 chunks, hashing-384 embeddings). The raw source and CISA material are
  gitignored; only the NIST-only index and manifest are committed.
- **Published reports** (`data/published/nist-only/`, sha256 pinned in
  `configs/deploy/public_reports.yaml`, provenance in `provenance.json`):
  - `retrieval_eval_nist_v1.json`: 6 queries (5 answerable, 1 with no answer) × dense, BM25 and
    hybrid RRF on the pinned index. Linked to the index by snapshot ID, not by a hash in the report.
  - `ablation_results.json`: 972 rows = 54 configurations × 6 queries × 3 strategies. It was run on
    54 separate local ablation indexes built from the same source (source content hash matches),
    not on the deployed index. Only 2 of the 54 configurations have relevance labels comparable to
    the pinned index.
  - `reliability_20261127T190320Z.json` and `reliability_20261128T090638Z_postfix.json`: 15 cases in
    `retrieved_snapshot` mode. They test answer, citation and refusal behaviour on fixed excerpts
    stored in the dataset, not retrieval. All 14 excerpts trace sentence by sentence to the
    pinned source.
- Measured values were copied unchanged; publishing only rewrites local paths and drops machine
  details. No benchmark methodology or published value was changed in this release.

## 7. Limitations

- **Small evaluation.** 6 retrieval queries, 15 reliability cases, single runs, and only 2 of 54
  ablation configurations with comparable labels. The results describe this corpus and setup, not
  general performance.
- **Extractive, lexical answers.** Relevance, refusal and sentence choice use key-term overlap, IDF
  weights, a small synonym table and a number preference, not semantic understanding:
  - paraphrases with no shared or listed-synonym words can be refused;
  - loosely related extra sentences can appear (for example, the learning budget in the holiday
    answer);
  - "Why did checkout go down?" misses the cause sentence, while "What caused the checkout outage?"
    finds it;
  - headings glued to a sentence ("PAID TIME OFF Employees get…") and a Markdown `**` in one NIST
    answer come from the shared generator, which is intentionally unchanged.
- **Isolation.** Visitor isolation is logical, within one shared app process. Data is lost on app
  restart by design.
- **Deployment.** The exact deployed SHA cannot be read from the app; deploys sometimes need a manual
  reboot.
- **Scope.** Not validated for multi-user production, scaling or high availability.

## 8. Blockers

| Item | Needs |
|---|---|
| Exact deployed SHA, Streamlit Cloud settings | Owner sign-in to the Streamlit Cloud dashboard. |
| Server-side proof that uploads never touch disk | Access to the hosting filesystem (not offered by Streamlit Community Cloud). |

Neither blocks the demonstration. Behaviour that only `86ca48c` has was observed live.

## 9. Running locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ui]"
.\.venv\Scripts\python.exe -m pip install -r app/requirements.txt
# Full local app (document management, Benchmark Lab):
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
# Public read-only demo, as deployed:
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_public.py
```

Checks: `python -m pytest`, `python -m ruff check .`, `python scripts/publish_reports.py --check`,
`python scripts/startup_check.py`.

## 10. Reproducing the published reliability results

The evaluation inputs are **not in the repository**: `data/eval/datasets/`, `data/raw/` and
`data/eval/runs/` are gitignored. Only the pinned index, the NIST-only manifest and the published
reports are committed. Reproduction therefore needs the owner's local data:

| Input | sha256 (as recorded) |
|---|---|
| `data/eval/datasets/reliability_eval_nist_v1.yaml` | `27348f37ef0ce598f92df742da8c899e5120ff7df9186dcc588c9565ce4ebdef` |
| `data/eval/datasets/retrieval_eval_nist_v1.yaml` | `2e8a2fb4904add3da35624f741c5ac8a1ed120406360244067ea7cbf8aa22905` (local file) |
| pinned index | `7193667ddf43419baf9ab8f8c1c851194c797eb6c1b1918cb8211263d04eec78` |

With those files present, write new runs to a scratch directory, never over the originals:

```powershell
# Reliability (15 cases, fixed excerpts)
.\.venv\Scripts\python.exe scripts/reliability_eval.py --dataset data/eval/datasets/reliability_eval_nist_v1.yaml --execution-mode retrieved_snapshot --output-dir D:\scratch\repro
# Retrieval (6 queries x 3 strategies on the pinned index)
.\.venv\Scripts\python.exe scripts/retrieval_eval.py --output D:\scratch\repro\retrieval_eval_nist_v1.json
```

| Report | Status | Result of the reproduction on 2026-12-07 |
|---|---|---|
| Reliability, postfix run (`reliability_20261128T090638Z_postfix.json`) | PASS | `metrics` identical. Per case, all 15 identical except `end_to_end_latency_ms`. |
| Reliability, first run (`reliability_20261127T190320Z.json`) | Differs as expected | M8/M9 differ (the first run excluded the controlled invalid-citation and duplicate cases; current code evaluates them). The later "postfix" run is the one current code reproduces. |
| Retrieval (`retrieval_eval_nist_v1.json`) | PASS | Identical except the 18 `latency_ms` values. |
| Ablation (`ablation_results.json`) | NOT TESTED | `scripts/ablation_eval.py` writes to fixed paths (`data/eval/runs/ablation/` and `data/index/ablation/`) and would overwrite the original results and indexes that the published report is checked against. To reproduce, run it in a separate copy of the working tree and compare the output with the published file. |

Latency values are machine-dependent and are not expected to reproduce.

## 11. Release decision

**READY WITH DOCUMENTED LIMITATIONS.**

Every journey a recruiter would take works on the live site after the final deployment:
- landing page;
- PDF workspace, with uploads, selection, cited sources, refusals, remove and reset;
- interactive reliability explorer, with all 972 rows;
- read-only NIST corpus;
- desktop and mobile layouts.

The full test suite passes (1013 passed, 3 environmental skips), and the published results are
hash-verified, with retrieval and reliability reproduced. Security and privacy controls held under
live testing.

The decision is not an unqualified "ready" because:
- answer selection is lexical, so some paraphrases get incomplete or padded answers;
- the evaluation is small;
- two items (exact deployed SHA, server disk) cannot be verified without hosting access.

All of these are stated in the app and in this report.
