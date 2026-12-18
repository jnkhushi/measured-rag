# Phase 3 P3.2 Implementation Report (Concurrency Safety)

## Status

**P3.2 IMPLEMENTATION COMPLETE — AWAITING INDEPENDENT AUDIT**

The core lock layer, the service write path, the read accessor and the
Streamlit UI wiring now follow the approved design
(`docs/PHASE_3_P3_2_CONCURRENCY_DESIGN.md`, unchanged). They are verified on
Windows with real separate processes. The two earlier blockers (UI bypass and
split lock roots; the Phase 2 test conflicting with fail-closed construction)
were fixed with the user's authorization on 2026-12-04 (§8). UI document
writes are now separated from all evaluation indexes into
`<DATA_DIR>/app_documents/` (user-approved design, §9). Still open for
the audit to weigh: **the POSIX (`fcntl`) path has not been executed**, plus
the review items in §7. This report is implementation evidence only; it is
not an audit approval.

Audit finding M1 (`DATA_DIR` could place app storage inside protected data)
was remediated on 2026-12-04 (§10): **P3.2 M1 REMEDIATION COMPLETE —
AWAITING INDEPENDENT REVIEW**. Findings M2 and L1–L7 are unchanged.

The follow-up review rejected P3.2 because two Windows path spellings
(`\\?\` extended-length paths and `\\localhost\C$` admin shares) still
bypassed that guard (finding R1). R1 was remediated on 2026-12-04 (§11):
**P3.2 R1 REMEDIATION COMPLETE — AWAITING INDEPENDENT REVIEW**. M2 and
N1–N5 are unchanged.

The final audit rejected P3.2 only on M2 (a shrinking document update left the
old version's chunks indexed). M2 was fixed on 2026-12-04 (§12): **M2
REMEDIATION COMPLETE — READY FOR SEPARATE REVIEW**.

Date: 2026-12-04. Platform actually exercised: Windows 11 (`win32`),
Python 3.14.6, pytest 9.2.0, ruff 0.17.4, streamlit 1.67.0. **No POSIX run was performed.**

## 1. Corrections to the previous version of this report

The previous version (01-12-2026 02:24) said the code was "repaired" and the tests had "passed".
Source and test evidence on 2026-12-04 showed:

| Previous claim | Actual state found |
|---|---|
| `file_lock.py` repaired | Every transaction raised `TypeError` (`_LockEntry` missing `mutex`). The opened `fd` was discarded and `None` was locked. `msvcrt` and `fcntl` were both imported unconditionally. `entry` was undefined in `_lock_file`. The platform test was `hasattr(os, "O_NONBLOCK")`. Cleanup errors were swallowed. |
| Process-wide `LockManager` | Each service or accessor built its own `LockManager()` with its own dict, so nothing was shared process-wide. |
| Upload uses a 30 s timeout | `timeout=self.max_file_size` (10 MB, read as seconds). |
| P3.1 recovery preserved | `_rollback_locked` had been **deleted** but was still called. `_persist_index` used an undefined name `content` (NameError on every upload). |
| `snapshot_all` duplicate removed | Both definitions were still present (ruff F811). |
| `test_document_upload_p31.py` passed; concurrency tests run | Baseline: **55 failed, 1 collection error**. `test_document_upload_p32.py` had a SyntaxError and contained no multiprocessing. `test_store_accessor.py` never imported the accessor. |
| "Ruff clean already" | 42 ruff errors in `src` and `tests`. |

Git history cannot settle any of this. `git` is not installed on PATH, and
the repository's only commit (`Initial commit: establish Measured RAG
foundation`, read directly from `.git/objects`) contains no Phase 2/P3.x files.
No P3.1 implementation or audit report exists in `docs/`.

## 2. Defects confirmed and corrected

### A. Platform detection — `src/measured_rag/file_lock.py`
Uses `_IS_WINDOWS = os.name == "nt"`. `msvcrt` is imported only on Windows and
`fcntl` only elsewhere. Windows uses `msvcrt.locking(fd, LK_NBLCK, 1)` on byte 0
(seeking to 0 first). POSIX uses `fcntl.flock(fd, LOCK_EX | LOCK_NB)`. Contention
(`BlockingIOError` or errno `EACCES/EAGAIN/EWOULDBLOCK/EDEADLK`) is retried until
the deadline. Any other `OSError` fails closed immediately.

### Lock manager per the design — `file_lock.py`
- Entries live in a module-level `_ENTRIES` dict guarded by `_MANAGER_LOCK`.
  Every `LockManager()` instance shares them. The key is the canonical path
  `abspath(realpath(<root>/document_management.lock))`, normcased.
- Order: manager lock (lookup only) → entry mutex (`acquire(timeout=…)`) →
  open lock file → exclusive OS lock, all under one deadline.
- `_LockEntry` holds only `path` and `mutex`. No OS handle is kept between
  transactions.
- `transaction(root, timeout)` is the only acquisition API. The broken
  partial-acquire methods (`acquire`, `acquire_os_lock`, `release_os_lock`)
  were removed. Nothing called them.
- Timeout must be a finite, non-negative number or `None`. `0` means try once.

### C. Cleanup failures — `file_lock.py`
Release order: OS unlock → close (always attempted, even if unlock failed) →
release the mutex (always, last). If the operation succeeded but any cleanup
step failed, `LockCleanupError` is raised with `.failures` in order and
`__cause__` set to the first failure, so the transaction is reported as
failed. If the operation raised, its exception stays primary and the cleanup
failures are attached via `add_note` and logged. Diagnostics carry only the
lock file name and errno/strerror, never directory paths. If acquisition
fails, the handle is closed and any close failure is attached as a note.

### B. One transaction per accessor call — `src/measured_rag/store_accessor.py`
Every public method enters exactly one `transaction`. It builds a fresh
`LocalVectorStore`/`DocumentRegistry` inside the lock (so it loads committed
state), copies the results and returns. No public method calls another, so
there is no nested acquisition. Snapshots are `@dataclass(frozen=True)`.
`DocumentSnapshot.records` and `RetrievalSnapshot.records` are deep-copied
`dict[document_id, DocumentRecord]`. `RetrievalSnapshot.chunks` is a list
sorted by chunk ID, as the design specifies.
**Deviation for audit:** the design says the accessor derives index and
registry paths "via the same conventions as `DocumentUploadService`". The
service has no such convention: it receives store objects from the caller,
and the app uses the configured index path plus `<repo>/data/document_registry.json`.
The previous code's `<root>/data/index.json` matched nothing. The accessor
therefore takes `index_path=` and `registry_path=` as required keyword
arguments. Signature: `DocumentStoreAccessor(storage_root, *, index_path,
registry_path, lock_timeout=30.0)`.

### P3.1 regression restored — `src/measured_rag/document_upload.py`
`_rollback_locked` and `_persist_index` were restored to match the last
compiled P3.1 module. That is
`src/measured_rag/__pycache__/document_upload.cpython-314.pyc`, written
01-12-2026 00:03, before the P3.2 edits; it was disassembled read-only. The
restored code covers before-state restoration of index and registry,
post-restoration verification (chunk IDs, embeddings, source metadata,
registry presence), then `rolled_back` is appended. The content hash is
`document.content.encode("utf-8")`, exactly as compiled. The `.pyc` source
itself is unavailable, so the auditor should compare against any P3.1 source
of record they hold.

### E / cross-process consistency — `document_upload.py`
- **Stale in-memory index (lost updates):** `LocalVectorStore` caches state
  in memory and the service never reloaded it, so a second service instance
  or process overwrote earlier commits on `save()`. Each public transaction
  (`upload`, `delete_document`, `recover`) now begins with `_begin_locked()`,
  which runs `index.load()` under the lock. The registry and journal are
  already read from disk on every call.
- **Peer crash with a long-lived service:** a `prepared` entry left by a
  killed peer used to be recovered only on the next *restart*, after the
  survivors had already worked on top of the partial state. `_begin_locked()`
  now also rolls back unresolved `prepared` entries before the operation.
  **This is a behavioural change for audit:** recovery now runs at the start
  of every transaction, not only at construction. It is idempotent and a
  no-op when there is nothing to recover. A `RecoveryError` fails the
  operation closed.
- **Recovery idempotence (latent P3.1 defect, fixed because the change above
  depends on it):** recovery skipped only `committed` ops, so an op already
  `rolled_back` was rolled back again on every later recovery pass. That
  restores its before-state and **overwrites later committed changes to the
  same document**. `rolled_back` now counts as resolved. Regression test:
  `test_recovery_does_not_roll_back_an_already_rolled_back_op_again`.
- Lock timeout: new constructor argument `lock_timeout` (default 30.0,
  backward compatible). This replaces `timeout=self.max_file_size`.
- `LockAcquisitionError` is re-exported from `document_upload` (design §11).
- Error surfacing is unchanged from before. `upload()` turns any exception,
  including `LockAcquisitionError` and `LockCleanupError`, into
  `UploadResult(valid=False, action="error")`. `delete_document()` and
  `recover()` raise. If cleanup fails *after* a commit, the data change is
  durable (journal `committed`) but the call reports failure, as design §8
  requires ("never success").

### Duplicate method — `src/measured_rag/indexing/local_store.py`
Removed the first of two identical `snapshot_all` definitions. Behaviour is unchanged.

## 3. Files changed

| File | Change |
|---|---|
| `src/measured_rag/file_lock.py` | Rewritten to the approved design (A, C, process-wide manager, fail-closed). |
| `src/measured_rag/document_upload.py` | Restored P3.1 `_rollback_locked`/`_persist_index`. Per-transaction reload and pending recovery. Idempotent recovery. `lock_timeout`. |
| `src/measured_rag/store_accessor.py` | Rewritten: one transaction per call, fresh loads, detached frozen snapshots, explicit paths. |
| `src/measured_rag/indexing/local_store.py` | Removed duplicate `snapshot_all`. |
| `tests/unit/test_document_upload_p32.py` | Replaced: 14 real multiprocessing tests. |
| `tests/unit/_p32_workers.py` | New: spawn-importable child entry points (not collected). |
| `tests/unit/test_file_lock_p32.py` | New: 21 in-process lock and cleanup semantics tests. |
| `tests/unit/test_store_accessor.py` | Replaced: 24 accessor tests. |
| `src/measured_rag/store_accessor.py` (§8) | Added `read_index_store()` and `DetachedIndexSnapshot`. |
| `app/ui/data.py` (§8) | Shared storage-root/registry helpers, `store_accessor()`. `load_store`/`index_status` read through the accessor. |
| `app/ui/pages/ask_documents.py` (§8) | Retrieval runs on a detached snapshot (`run_local_query(store=…)`). |
| `app/ui/pages/benchmark_lab.py` (§8) | Benchmark runs on a detached snapshot. |
| `app/ui/pages/document_management.py` (§8) | Listing from one accessor snapshot. Upload and delete share one service on the shared root. |
| `tests/unit/test_document_upload.py` (§8) | One Phase 2 test: create the storage directory before constructing the service. |
| `app/ui/data.py` (§9) | App-managed storage (`app_document_paths`, `check_app_write_target`, `prepare_app_storage`, `app_store_accessor`, `load_app_document_store`, `app_index_status`, `AppStorageError`). `load_store`/`index_status` now serve the evaluation index only, as a read-only copy without the app lock. Removed the §8 helpers `document_storage_root`, `document_registry_path` and `store_accessor`. |
| `app/ui/pages/document_management.py` (§9) | Writer and listing use the app-managed storage only. `service_for_upload` fails closed for any other index or registry. New `app_document_service`. |
| `app/ui/pages/ask_documents.py` (§9) | Source selector, "Evaluation corpus (read-only)" or "My uploaded documents", via `resolve_query_source`. |
| `app/ui/pages/benchmark_lab.py` (§9) | `load_store(paths.index_path)` (evaluation index; signature change only). |
| `tests/unit/test_ui_p32_wiring.py` (§8, rewritten §9) | 26 tests: storage separation, lock domain, fail-safe configuration, real-page `AppTest`s. |
| `tests/unit/test_document_management_ui.py` (§9) | 3 M2.5 service tests now pass app-managed index/registry paths (the writer refuses others). Assertions unchanged. |
| `docs/PHASE_3_P3_2_IMPLEMENTATION_REPORT.md` | This report. |

Not modified: the design document, journal and registry modules, Phase 1/2
backend code, Docker files, lockfiles, configuration files, `data/` (see §5).
No dependencies were installed.

## 4. Tests and results (Windows only)

Commands run from the repo root with `.venv\Scripts\python.exe`:

| Command | Result |
|---|---|
**Final full suite (after §9):** `python -m pytest -p no:cacheprovider -o addopts="" -q` →
`662 passed, 1 skipped in 40.15s`

- Passed: **662**
- Failed: **0**
- Skipped: **1**
- Collection errors: **0**

(The project's `addopts = "-q"` combined with `-q` hides pytest's summary
line, so the line above was produced with `-o addopts=""`. A JUnit XML run of
the same suite gave tests=663, failures=0, errors=0, skipped=1.)

P3.2 test files (collected counts, 2026-12-04, final):

| File | Tests |
|---|---|
| `tests/unit/test_file_lock_p32.py` | 21 |
| `tests/unit/test_store_accessor.py` | 24 |
| `tests/unit/test_document_upload_p32.py` (multiprocessing) | 14 |
| `tests/unit/test_ui_p32_wiring.py` | 26 |
| **Total P3.2 tests** | **85** |

History, kept for traceability:

| Stage | Result |
|---|---|
| Baseline before any changes | 586 collected: 530 passed, 55 failed, 1 collection error, 1 skipped |
| After core fixes (§2) | 635 collected: 633 passed, 1 failed, 1 skipped |
| After UI wiring (§8) | 652 collected: 651 passed, 0 failed, 1 skipped |
| After storage separation (§9), final | 663 collected: 662 passed, 0 failed, 1 skipped |
| `test_document_upload_p32.py` alone, Windows | 14 passed (10.9 s); repeated 5 more times, 14 passed each time |

**Test-count reconciliation.** An earlier row reported "43 passed" for
`test_file_lock_p32.py` + `test_store_accessor.py`. That was correct when it
ran (21 + 22) but went stale when `read_index_store` was added to the
accessor's parametrized checks (22 → 24, so 45 today). A chat summary also
quoted "57 new tests" (14 + 21 + 22) before the UI tests existed. The table
above is the authoritative final count.

- **Skipped (environment, pre-existing):**
  `test_evaluation_benchmark.py::TestDatasetValidation::test_load_and_validate_real_dataset`
  ("stage index not present").

### Multiprocessing evidence (separate OS processes, `spawn`)
- Mutual exclusion: 4 processes × 25 non-atomic read-modify-write increments
  under the lock gave a counter of exactly 100, and 200 log lines that strictly
  alternate enter/exit for the same PID.
  **Negative control** (scratch script, not in the suite, same workload with
  the lock removed): counter **3/100**, **89** interleaved critical sections.
  With the lock: 100/100, 0 interleaved. The test can detect failure.
- While another process holds the lock, `timeout=0` acquisitions from a
  second process *and* from the parent both fail. After the holder's
  transaction ends (success or exception), they succeed while the holder
  process is **still alive**, so the release came from transaction cleanup,
  not process exit.
- `timeout=0.5` against a held lock: `LockAcquisitionError` after ≥ 0.5 s,
  and the message does not contain the storage path.
- Holder killed (`Process.kill`) → the parent acquires the lock (bounded 30 s wait).
- A held lock on root A does not block root B (child process and parent).
- Cleanup failure inside a child process: success path → `LockCleanupError`.
  Operation-failure path → the original `ValueError` with the unlock note attached.
- Service races: 2 processes × 3 distinct uploads → 6 records, index matches
  registry, journal fully resolved. Identical content in 2 processes →
  exactly `new` + `unchanged`, one record. 3 processes × 4 updates to one
  document → final version = 1 + number of committed updates, versions
  contiguous, no lost updates. 2 processes racing startup recovery → exactly
  one `rolled_back`. A peer killed after its index write but before its
  registry commit → the parent's long-lived service rolls it back on its next
  operation. Reader process taking retrieval snapshots while a writer process
  commits 8 versions → 0 consistency violations.

### Platform verification status
- **Windows (`msvcrt.locking`): executed and passing**, as above.
- **POSIX (`fcntl.flock`): not executed.** The code path exists and the same
  tests are written to run there, but no POSIX machine or CI was available.
  The POSIX branch is unverified.
- Network filesystems: out of scope, not tested.

### Ruff
- **New issues:** `ruff check src tests --no-cache` → **All checks passed** (0; baseline 42).
- **Existing unrelated issues:** `ruff check app --no-cache` → 3 errors, the
  same 3 recorded before any app edits in this work. They are I001 in
  `benchmark_lab.py` (from its pre-existing `io, json, csv` import order),
  I001 in `dashboard.py`, and F401 in `knowledge_base.py` (`status_pill`).
  None was introduced here. Left as is (unrelated refactoring is out of scope).

## 5. Protected artifacts
- **Before/after evidence (2026-12-04):** SHA-256 of all **81** files under
  `data/` was recorded immediately before and after the final full suite run.
  **0 differences.** No `data/app_documents/` folder and no
  `document_management.lock` exist in the repository. The newest file under
  `data/` is dated 28-11-2026, before this work began.
- All tests use temporary directories with synthetic evaluation indexes. The
  separation tests (§9) prove byte-identical evaluation-index folders after
  UI upload, update and delete.
- The configured evaluation index `data/index/measured-rag-index.json`
  **does not currently exist** on disk. No registry, journal or lock had ever
  been written under `data/`, so nothing needed migrating.
- CISA content was not used. Protected-artifact **cryptographic integrity
  against a trusted baseline remains unverified**, because no trusted baseline
  hashes exist; the before/after hashes only prove this work changed nothing.
  The NIST corpus fingerprints were not recomputed.

## 6. Remaining limitations
- POSIX locking unverified (see above). Single machine only.
- Reads hold the exclusive lock (design choice), so reads and writes serialize.
- If cleanup fails after a commit, the change is durable but the call reports failure (by design).
- Canonical-path limitation (symlinks/junctions not resolved by `realpath`) is unchanged from the design.
- Direct `LocalVectorStore`/`DocumentRegistry` construction is still possible and bypasses the lock (design §5, review-enforced).
- **Pre-existing, outside P3.2, observed 2026-12-04:** an update that
  shrinks a document leaves stale chunks in the index. Measured: v1 = 21
  chunks, v2 = 1 chunk, so 21 index chunks remain for the document while the
  registry lists 1. Old `document_version` "1" chunks stay retrievable.
  `_persist_index` upserts chunks without removing the previous version's.
  Not fixed (Phase 2 / P3.1 code); needs separate authorization. It now
  affects only the app-managed index (§9), never an evaluation index.
- ~~UI uploads write into the configured evaluation index~~ — **resolved in §9.**
- `DATA_DIR` is read through the cached `get_settings()`, so changing it
  needs an app restart. Relative values resolve against the repository root,
  not the current working directory.
- The evaluation index is read without the app lock. The app has no writer
  for it, and `scripts/index.py` (which also does not use the lock) replaces
  it atomically.
- Uploaded documents use the service's `HashingEmbedder`. Evaluation
  retrieval quality is not comparable to the uploaded-documents index.

## 7. Open items for the audit
1. **POSIX verification run** (`fcntl.flock` path) on a Linux/macOS machine
   or CI. Not executed; the same test suite is written to run there.
2. **Review** of the P3.1 rollback code reconstructed from bytecode, the
   per-transaction recovery change, the accessor signature deviation, the
   `read_index_store()` addition (§8), and the storage separation (§9).
3. The live Streamlit app was not launched; UI verification is by unit tests
   and Streamlit `AppTest` only.

## 8. Former blockers, resolved 2026-12-04 (user-authorized)

### UI wiring (former blocker 1)
- **One lock domain.** `app/ui/data.py` defines `document_storage_root(repo_root)`
  = `<repo>/data` and `document_registry_path(repo_root)`. Every UI reader
  (via `store_accessor()`) and the single writer service use that root, so all
  of them take `<repo>/data/document_management.lock`.
- **Deletes.** `index_delete_document(service, document_id)` now deletes
  through the *same* service instance as uploads. The previous code built a
  second service with `storage_root=Path(".")`, i.e. a different lock. Lock or
  cleanup failures come back as an error `UploadResult`, never as success.
- **Listing.** `_render_listing` takes registry records and index chunks from
  one `read_document_management_snapshot()`.
- **Ask Documents / Benchmark Lab / Knowledge Base / Dashboard.** These use
  `load_store()`/`index_status()`, which now return a
  `DetachedIndexSnapshot` from the new `DocumentStoreAccessor.read_index_store()`.
  The whole index (chunks, embeddings, sources, model/dimension metadata) is
  loaded inside one transaction. The copy's `save()`/`load()` raise, so it
  can never be written back. Ask Documents calls `run_local_query(store=snapshot)`
  instead of `index_path=`. `run_local_query` neither saves nor closes a
  caller-supplied store, so retrieval, ranking and generation logic are
  unchanged; only the data source moved to the detached snapshot (design §6).
  One side effect: the run measurements' `index_path` field is now `None` for
  UI queries.
- **Design note:** design §5 lists per-field reads (`read_index_chunks`,
  `read_chunk`, `read_retrieval_snapshot`). Existing retrieval and benchmark
  code consume a `LocalVectorStore`-shaped object, including embedding
  metadata that `RetrievalSnapshot` does not carry. `read_index_store()`
  provides that object as a detached copy rather than rewriting retrieval.
  This is an addition for the audit to confirm.
- Lock busy → the UI shows "Index is busy … Try again" (fail closed), not a stale read.
- If the configured index is missing, Document Management now disables
  upload/delete with a message. It previously raised `AttributeError` when
  the service received `index=None`.
- Remaining by design: `document_management.py` still constructs one
  `LocalVectorStore` for the writer service. The service reloads it under the
  lock at the start of every transaction.
- Tests (`tests/unit/test_ui_p32_wiring.py`, 15):
  - reader and writer resolve to the same lock file;
  - a held lock makes a UI delete fail closed;
  - `load_store` returns a read-only detached copy, fails closed while a
    writer holds the lock, and sees the latest commit;
  - a missing index is never substituted;
  - AST checks show no read-path module constructs `LocalVectorStore`/`DocumentRegistry`;
  - Ask Documents passes `store=` and not `index_path=`;
  - a real-page Streamlit `AppTest` submits a question and confirms that
    retrieval receives a `DetachedIndexSnapshot`.

### Phase 2 test (former blocker 2)
`tests/unit/test_document_upload.py::test_upload_oversized_custom_limit` now
creates the storage directory before constructing the service (one-line
reorder; assertion unchanged). The service keeps the design's fail-closed
behaviour for a missing storage root.

### Still pre-existing, unchanged by request scope
- Stale chunks after a shrinking update (§6).

*Note: §8's lock root `<repo>/data` and the helpers `document_storage_root`,
`document_registry_path` and `store_accessor` were superseded by §9.*

## 9. Storage separation (user-approved design, 2026-12-04)

### Paths before §9 (inspected)
| Workflow | Index | Writes? |
|---|---|---|
| `scripts/benchmark.py`, `scripts/reliability_eval.py` | `configs/eval/default_eval.yaml` `index.path` = `data/index/measured-rag-index.json` (or `--index`) | No |
| `scripts/ablation_eval.py` / `scripts/retrieval_eval.py` | `data/index/ablation/*` / snapshot argument | Builds its own / no |
| UI Benchmark Lab, Ask Documents, Knowledge Base, Dashboard | configured evaluation index | No |
| **UI Document Management (upload, update, delete)** | **configured evaluation index** (plus `<index>.journal.json`), registry `data/document_registry.json`, lock `data/document_management.lock`, staging `data/.dm_upload_*` | **Yes** |

### Paths after §9
| Purpose | Path | Access |
|---|---|---|
| Evaluation index (benchmarks, scripts, Knowledge Base, Dashboard, Ask Documents "Evaluation corpus") | `configs/eval/default_eval.yaml` `index.path` (unchanged) | Read-only from the UI (`DetachedIndexSnapshot`; `save`/`load` raise) |
| App-managed storage root, the single lock domain for app documents | `<DATA_DIR>/app_documents/` (default `<repo>/data/app_documents/`) | Read/write |
| App-managed index | `<root>/index.json` | Written only by `DocumentUploadService` |
| App index journal | `<root>/index.json.journal.json` | Service |
| App document registry | `<root>/document_registry.json` | Service; read via accessor |
| Lock file | `<root>/document_management.lock` | All app-managed reads and writes |
| Upload staging (temporary) | `<root>/.dm_upload_*` (deleted after each upload) | UI |

`DATA_DIR` comes from the existing `AppSettings.data_dir` (env `DATA_DIR`,
default `./data`). A relative value resolves against the repository root, as
`default_eval.yaml` paths do. No new configuration key or file was added. The
folder is created only when Document Management is opened with valid storage.
Nothing is created by read-only pages.

### Safety rules (fail closed, never redirect)
`check_app_write_target` / `prepare_app_storage` raise `AppStorageError` and
writes are disabled (the page shows an error) when:
- the writer's index is not exactly `<root>/index.json`, or its registry is
  not `<root>/document_registry.json`;
- the target equals the configured evaluation index, or the evaluation index
  lies inside app storage;
- app storage is `DATA_DIR` itself, or overlaps a protected `DATA_DIR`
  subfolder (`index`, `eval`, `raw`, `processed`, `performance`) in either direction;
- the folder cannot be created or is not a directory.

### Ask Documents
A source selector offers **"Evaluation corpus (read-only)"** (default,
previous behaviour) and **"My uploaded documents"**.
`resolve_query_source()` maps each to its own index and loader. The two
corpora are never mixed or substituted. Uploads are read through the app
lock as a detached copy. If there are no uploads yet, the page says so and
creates nothing.

### Tests (`tests/unit/test_ui_p32_wiring.py`, 26)
Each test builds a temp repo with a synthetic evaluation index under
`data/index/` and hashes that folder before and after.

| Requirement | Test(s) |
|---|---|
| 1. Upload leaves eval index unmodified | `test_upload_does_not_modify_evaluation_index` |
| 2. Update leaves it unmodified | `test_update_does_not_modify_evaluation_index` |
| 3. Delete leaves it unmodified | `test_delete_does_not_modify_evaluation_index` |
| 4. UI operations use the app index | `test_ui_operations_use_application_managed_index` |
| 5. Evaluation/benchmark keep their index | `test_evaluation_reads_use_configured_index_read_only`, `test_ask_documents_sources_map_to_distinct_indexes`, `test_benchmark_lab_uses_configured_evaluation_index`, `AppTest` per source |
| 6. Shared lock domain | `test_ui_reader_and_writer_share_app_lock_domain`, `test_held_app_lock_blocks_ui_delete_and_reads` |
| 7. Missing/invalid config fails safely | `test_writer_refuses_evaluation_index_without_redirect`, `test_eval_index_configured_inside_app_storage_is_refused`, `test_unusable_data_dir_fails_closed`, `test_app_storage_overlapping_protected_data_is_refused`, `test_document_management_page_disables_writes_on_invalid_storage` (`AppTest`) |
| 8. Behaviour still works | `test_upload_update_delete_and_retrieval_on_app_index`, `test_no_uploads_yet_reads_empty_without_creating_files`, `test_missing_eval_index_never_creates_substitute`, plus the full suite |
| No bypasses (static AST) | 5 read-path modules construct no `LocalVectorStore`/`DocumentRegistry`/`DocumentUploadService`; Document Management constructs only the app writer's store; Ask Documents passes `store=` |

Result: 26 passed. The 3 M2.5 tests in `test_document_management_ui.py`
were updated to pass app-managed paths, since the writer now refuses any other
index. Their assertions are unchanged; 7 passed.

## 10. M1 remediation: DATA_DIR overlap with protected data (2026-12-04)

### Root cause
`check_app_write_target` derived the protected folders from the configured
`DATA_DIR` (`<DATA_DIR>/index`, ...). With `DATA_DIR=data/index` the protected
set became `data/index/index`, ..., so `data/index/app_documents/` passed and
uploads, the journal, registry and lock file were written inside protected
evaluation data. The read accessor also took its lock (creating the lock file)
without any validation.

### Fix (`app/ui/data.py` only)
- `AppDocumentPaths` gains `repo_root` (set by `app_document_paths`; when
  omitted the guard uses this repository, `REPO_ROOT`).
- New `check_app_storage_root`, called by `check_app_write_target` (and so by
  `prepare_app_storage` before `mkdir`) and by `app_store_accessor` before any
  lock is taken. It rejects a storage root that equals, is inside, or contains:
  - `<repo>/data/{index,eval,raw,processed,performance}`, whatever `DATA_DIR` is;
  - `<DATA_DIR>/{same}` (unchanged rule);
  - the folder holding the configured evaluation index.
- Paths are compared canonically (`abspath` → `realpath`, which resolves
  symlinks and junctions → `normcase`), with containment via `Path.parents`,
  never string prefixes. The error names the overlapping area and tells the
  user to choose a `DATA_DIR` outside the protected folders. Nothing is
  redirected.

Unchanged: P3.1 journal/recovery, locking semantics, the evaluation index and
its configuration, M2, L1–L7.

### Tests (`tests/unit/test_app_storage_m1.py`, 37)
- All five unsafe `DATA_DIR` values, relative and absolute.
- A pre-existing `data/index/app_documents` is neither read nor locked.
- A storage root that contains protected folders, and one at the repo root,
  are rejected; so is a junction pointing `app_documents` at `data/`.
- `..` and `.` aliases; case aliases; a trailing dot; 8.3 short names.
- Junction and directory-symlink aliases.
- Storage inside the configured evaluation index's folder is rejected.
- Valid relative and absolute custom locations, and the default `data`, keep
  working.
- The real repository's protected folders are guarded by default (validation
  only, nothing created).
- Every rejection asserts that the temp repo's `data/` tree (files and
  folders) and the synthetic evaluation index are byte-identical.

Results: 37 passed, 0 skipped (symlinks, junctions and 8.3 names were all
available). Negative control: re-running the file with the pre-fix guard
patched in memory gave 34 failed, 3 passed (the three valid-location tests).
Full suite: 699 passed, 1 skipped, 0 failed, 700 collected.

### Limitation
If the configured evaluation index sits in a broad folder (for example the
repository root), the "evaluation index folder" rule refuses every app
storage location inside it. This fails closed by design; the default
`data/index/` layout is unaffected.

## 11. R1 remediation: Windows path-alias bypass (2026-12-04)

### Root cause
The §10 guard compared paths by spelling after `os.path.realpath`. On Windows,
`realpath` keeps a `\\?\` prefix and does not map a loopback admin share
(`\\localhost\C$\...`) back to `C:\...`. So `DATA_DIR=\\?\C:\...\data\index`
or `\\localhost\C$\...\data\eval` did not match the protected folder, and a
real upload wrote the app index, journal, registry, lock and staging file
inside it (reproduced end to end in a temp repo).

### Fix (`app/ui/data.py` only)
Two independent layers in `check_app_storage_root`, which both the writer
setup (before `mkdir`) and the reader (before taking the lock) already call:
1. **Path-form rule** (`_unsupported_path_form`): app storage must be an
   ordinary local-drive path. `DATA_DIR`/storage roots spelled, or resolving
   via `realpath`, as `\\?\…`, `\\?\UNC\…`, `\\.\…`, `\??\…`, or any UNC /
   network / administrative share (including `//` spellings) are refused with
   an actionable message.
2. **Filesystem identity** (`_identity_overlap`, `_same_location`): in
   addition to the canonical-string comparison, each existing ancestor of the
   storage root is compared with each protected folder by file identity
   (`os.path.samefile`), and vice versa. This catches spellings normalisation
   misses (subst drives, share vs drive). If identity cannot be determined
   (`OSError`), the guard refuses. The dedicated-folder check
   (storage root ≠ `DATA_DIR`) also uses identity.

Unchanged: journal and rollback, locking, the evaluation index and its
configuration, storage layout, Ask Documents source selection, M2, N1–N5.

### Tests (`tests/unit/test_app_storage_r1.py`, 20; Windows-only)
- `\\?\` aliases of all five protected folders.
- `\\localhost\C$` aliases of `data/index` and `data/eval`.
- `\\?\UNC\…`, `\\.\…`, `//?/` and `//localhost/C$` spellings.
- UNC storage outside protected data, which is also refused.
- A planted `data/index/app_documents` behind a `\\?\` alias is not locked.
- Identity layer alone (path-form rule disabled): the admin-share and `\\?\`
  aliases are still refused, and `samefile(share, drive path)` is asserted.
- `subst` drive alias (opt-in via `MEASURED_RAG_TEST_SUBST=1`, because it
  maps a temporary drive letter; it was run once explicitly and passed, and
  the mapping was removed).
- Junction and symlink aliases.
- Ordinary relative and absolute local storage, and the default, still work.

Every refusal is checked through both the writer and the reader, and the
whole temp tree (files and folders) plus the evaluation index are compared
before and after.

### Results
- R1 file: 19 passed, 1 skipped (the opt-in subst test; 1 passed when run).
- M1 tests: 37 passed. P3.2 tests: 85 passed.
- Full suite: 718 passed, 2 skipped, 0 failed, 720 collected.
- Negative control (old guard patched in): 14 failed, 6 passed. The six that
  pass are the valid-path controls plus subst, junction and symlink, which
  `realpath` already handled.
- End-to-end probe: `\\?\`, admin share and trailing space are now refused
  before any write; nothing is created under protected folders.

### Limitation
App document storage on a network share or mapped network drive is not
supported. A repository that itself lives on a UNC path cannot enable
uploads. Both fail closed.

## 12. M2 remediation: document update replaces its chunks (2026-12-04)

### Root cause
Chunk ids are positional (`<doc>::chunk-<i>`, `chunking/fixed.py:145`), and
`_persist_index` only upserted the new version's chunks. An update producing
fewer chunks overwrote `chunk-0…k-1` and left the old `chunk-k…` (with
embeddings) indexed and searchable, while the registry listed only the new
ids (reproduced: 14 → 1 chunk left 14 indexed, 13 stale).

### Fix (`src/measured_rag/document_upload.py`, `_persist_index`)
The first step is now `self.index.remove_document_chunks(document.id)`, then
the existing `upsert_document` and `upsert_chunk` calls. `remove_document_chunks`
filters by `document_id`, so other documents are untouched.

Transaction order (one lock, one journaled operation, unchanged otherwise):
1. reload index; recover any unresolved entry;
2. append `prepared` with the full before-snapshot (registry, source, all
   chunks, embeddings);
3. remove this document's chunks;
4. upsert source, then the new chunks;
5. write the registry record (`chunk_ids` = new ids);
6. append `committed`.

A failure or crash at steps 3–5 leaves `prepared`, and the existing rollback
restores the exact before-state at the next transaction or restart. New
uploads are unaffected: the removal is a no-op.

### Tests (`tests/unit/test_document_update_m2.py`, 7)
1. **Shrinking update (14 → 1):** the index holds exactly `chunk-0` for the
   document, with new text and version 2. None of the 13 old ids remain in
   chunks or embeddings. Registry `chunk_ids` equal the index ids. Another
   document's chunks, embeddings, source and record are unchanged. A fresh
   reader sees only the new chunk.
2. **Growing update (3 → 6):** only the six version-2 chunks remain.
3. **Failed update** (three failure points: right after removal, mid-insert,
   registry write): the error is reported, partial state and `prepared` are
   observed, then a restart restores the complete original index and
   registry exactly (`prepared` → `rolled_back`).
4. **Recovery after a real process kill mid-replacement** (spawned process
   killed after the old chunks were removed and 2 of 3 new chunks written):
   recovery restores exactly the original, not a mix. Re-running the update
   then commits cleanly.
5. Repeated recovery after a committed replacement does not revert it.

Results: 7 passed. Negative control with the pre-fix `_persist_index`
patched in: 3 failed (the shrinking update, the after-removal failure point
and the repeated-recovery test), 3 passed; the killed-process test was
excluded because its worker does not see the patch. Full suite: 725 passed,
2 skipped, 0 failed, 727 collected.

### Limitation (pre-existing, unchanged)
After a failed write, the before-state is restored at the next write
transaction or restart, not immediately. Until then a reader can see the
partially applied state. This is P3.1 recovery behaviour, which this fix does
not change.
