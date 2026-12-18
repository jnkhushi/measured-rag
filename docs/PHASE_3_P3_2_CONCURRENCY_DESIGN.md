# Phase 3 P3.2 Concurrency Safety — Design Report

## 1. Verified current architecture (facts)

**`document_upload.py`:** `DocumentUploadService.__init__` creates `JournalStore(index.path.parent / (index.path.name + ".journal.json"))`, a `threading.Lock` (`self._lock`), sets `self._recovered = False`, then calls `self._recover()`. Public methods `upload`, `delete_document`, `recover` acquire `self._lock` and delegate to `*_locked` private methods. Private methods assume the lock is held. Recovery runs under the lock in `__init__` before any operation.

**`document_registry.py`:** `DocumentRegistry(path)` — `load()`/`save(docs)` (atomic `tempfile.mkstemp` + `fsync` + `os.replace`), `get`, `add`, `update`, `remove`, `replace_document_state(document_id, previous_record_or_None)`, `all_records()`. No internal locking.

**`local_store.py`:** `LocalVectorStore(path)` — `load()`/`save()` (atomic), `_sources`, `_chunks`, `_embeddings`, `upsert_document`, `upsert_chunk`, `replace_document_state(...)`, `remove_document_chunks`, `remove_document_metadata`, `get_source`, `get_chunk`, `all_chunks`. No internal locking.

**`journal.py`:** `JournalStore(path)` — `load()`/`save(journal)`/`append(entry)`/`replace_entries(entries)` (atomic), `JournalEntry` (schema v1, states `prepared`/`committed`/`rolled_back`). No internal locking.

**UI read paths (independently constructed store instances, outside service lock):**
- `app/ui/data.py` — `load_store` constructs `LocalVectorStore(index_path)` directly, read-only.
- `app/ui/pages/document_management.py` — `_render_listing` reads `registry.all_records()` + `index.all_chunks()` directly; `index_delete_document` constructs a throwaway `DocumentUploadService` and calls `delete_document`.
- `app/ui/pages/benchmark_lab.py` — constructs `LocalVectorStore(paths.index_path)` directly.
- `app/ui/pages/ask_documents.py` — reads index/retrieval directly via `run_local_query` which constructs `LocalVectorStore(index_path)` and calls `retriever.retrieve()`, `assemble_evidence()` (reads chunks via `store.get_chunk`/`store.chunk_texts()`), source metadata via `store.get_source()`.

**Confirmed post-deletion upload semantics (from source):**
- `delete_document` removes the registry record entirely via `registry.remove`; no content-hash index retained.
- `upload` duplicate detection iterates `registry.all_records()` comparing `content_hash`; filename match checks `record.filename`.
- After deletion: same filename + same content → `is_update=False` → `doc_id = DocumentRecord.generate_id()` → **new document ID**. Same filename + different content → new document ID. Different filename + identical content → new document ID (record removed, so no dedupe). Duplicate dedupe only triggers when **another** registered document still has the same content hash.

## 2. Definitive process-wide lock-manager design

**Owner:** `src/measured_rag/file_lock.py` (new module). Module-level `LockManager` keyed by canonical absolute lock-file path.

**Structure:** module-level `dict[str, _LockEntry]` guarded by a module-level `threading.Lock` (the **manager lock**). Each `_LockEntry` holds: one `threading.Lock` (process-wide transaction mutex) and the canonical lock-file path string. Each `_LockEntry` holds **no** OS lock handle between transactions. The manager lock is held **only** briefly to create/retrieve entries; never held while acquiring either inner lock or performing any mutation.

**Canonical path:** `os.path.abspath(os.path.realpath(storage_root / "document_management.lock"))` — `abspath` resolves relative paths; `realpath` resolves symlinks/junctions where supported. Both `DocumentUploadService` and `DocumentStoreAccessor` derive the lock-file path identically from the same storage root, so equivalent storage roots resolve to the same entry. Limitation: if two distinct symlinks/junctions to the same storage root are not resolved by `realpath` (e.g., on Windows where junction resolution may be incomplete), they would obtain different lock entries; the documented contract is that callers pass the same absolute storage-root path to guarantee shared locking.

**Acquisition order (consistent everywhere, for reads and writes):**
1. Acquire manager lock briefly.
2. Retrieve/create the lock entry.
3. Release manager lock.
4. Acquire process-wide transaction mutex.
5. Open/create lock file.
6. Acquire exclusive OS lock.
7. Perform complete operation.
8. Attempt OS lock release.
9. Attempt file-handle close regardless of OS lock-release outcome.
10. Release process-wide transaction mutex after both OS cleanup attempts.

**Why deadlock-free:** the manager lock is never held while waiting for either inner lock, so no wait cycle can form. Two threads/processes targeting the same storage root share the same process-wide mutex (in-process serialization) and the same OS file lock (cross-process serialization). Different storage roots use different lock entries (independent domains — correct).

**Lock-manager lifetime:** module-level, process lifetime. Entries cached indefinitely (lightweight; keyed by path). Not removed during normal operation (safe; no removal needed). If explicit removal is desired, it must be guarded by the manager lock and only when no thread holds the entry's in-process lock (practically never needed).

**Timeout:** configurable, default 30 s. On timeout → `LockAcquisitionError`, fail closed, no operation, no state change.

**Process termination/crash:** OS file locks bound to file descriptor/process; OS releases automatically on process termination. No stale lock remains. Lock file may remain on disk (harmless; lock state is in OS, not file contents).

**Multiple service instances / accessor instances in one process:** each contends on the same lock-manager entry → same process-wide mutex → serialized correctly.

**Multiple processes:** each process's service/accessor contends on the same OS file lock → serialized correctly.

**Startup recovery:** `__init__` acquires both locks (manager lock briefly → process-wide mutex → OS file lock), runs P3.1 recovery under both, releases both before permitting operations. Normal operations block until recovery completes.

**Never bypass:** a process must never proceed after a lock-acquisition failure.

### 3. Lock ordering consistency (used throughout)

**Order:** manager lock (brief) → process-wide transaction mutex → OS file lock. **Release:** OS file lock → attempt file-handle close regardless of OS lock-release outcome → release process-wide transaction mutex → (manager lock already released).

**Never hold manager lock while waiting for transaction or OS lock.** This avoids the wait cycle:
- Thread A holds manager lock briefly, releases it, then holds process mutex and waits for OS file lock.
- Thread B holds manager lock briefly, releases it, then holds process mutex and waits for OS file lock.
- No thread holds the manager lock while waiting, so no cycle can form between A and B.

All coordinated reads, mutations, startup recovery, and journal cleanup use this same order.

### 4. Old per-service mutex decision

**Removed.** `DocumentUploadService.self._lock` is replaced by the process-wide transaction mutex from the `LockManager` keyed by the canonical storage lock path. Rationale: redundant per-service locks would not serialize across service instances in the same process; the lock-manager entry guarantees both same-process and cross-process serialization for the same storage root. Retaining `self._lock` in addition would create redundant locking and a potential ordering hazard.

**Verification:**
- Startup recovery (`__init__` → `_recover_locked`) uses the same lock entry (acquired via `LockManager`).
- Upload, deletion, explicit recovery use the same lock entry.
- Every coordinated read uses the same lock entry.
- Private already-locked methods do not reacquire it.
- No public method reacquires the non-reentrant mutex through nested calls.

**Constructor recovery + concurrent construction:** multiple `DocumentUploadService` instances constructed concurrently for the same storage root serialize on the lock-manager entry; recovery runs once per instance under the shared entry lock. Idempotent recovery means concurrent constructions converge safely.

### 5. Coordinated read accessor (concrete design)

**Module:** `src/measured_rag/store_accessor.py` (new). Class `DocumentStoreAccessor`.

**Construction:** `DocumentStoreAccessor(storage_root: str | Path)` — derives lock-file path, index path, registry path via the same conventions as `DocumentUploadService`. Does **not** construct `DocumentUploadService` (no recovery trigger). Acquires nothing at construction.

**API (exclusive lock for reads and writes):**
- `read_document_management_snapshot() -> DocumentSnapshot` — acquire file lock (exclusive) + process-wide transaction mutex → `registry.all_records()` + `index.all_chunks()` → deep-copy both → release locks → return combined snapshot.
- `read_retrieval_snapshot() -> RetrievalSnapshot` — acquire file lock (exclusive) + process-wide transaction mutex → `registry.all_records()` → `index.all_chunks()` → `index.snapshot_all()` → deep-copy all → release locks → return combined snapshot.
- `read_index_chunks() -> list[dict]` — acquire locks → `index.all_chunks()` → deep copies → release locks.
- `read_source(document_id) -> dict | None` — acquire locks → `index.get_source(document_id)` → deep copy → release locks.
- `read_chunk(chunk_id) -> dict | None` — acquire locks → `index.get_chunk(chunk_id)` → deep copy → release locks.
- `read_registry_record(document_id) -> DocumentRecord | None` — acquire locks → `registry.get(document_id)` → deep copy → release locks.

**Snapshot classes:** `DocumentSnapshot(records: dict[str, DocumentRecord], chunks: list[dict])` — deep-copied, detached from live stores. `RetrievalSnapshot(records: dict[str, DocumentRecord], chunks: list[dict], embeddings: dict[str, list[float]], sources: dict[str, dict])` — deep-copied, detached from live stores; contains every field retrieval requires (chunks with text/metadata, embeddings with vectors, source metadata with provenance, registry records for document_id/content_hash resolution).

**Snapshot-export boundary (definitive):** `DocumentStoreAccessor` does **not** reach into private `LocalVectorStore._embeddings`/`_sources`. `LocalVectorStore` gains a deliberate method `snapshot_all() -> tuple[dict[str, dict], dict[str, list[float]], dict[str, dict]]` returning `(chunks, embeddings, sources)` detached copies, callable only while the caller holds the coordinated lock. `DocumentStoreAccessor.read_retrieval_snapshot()` calls `store.snapshot_all()` while holding the lock. `DocumentRegistry.all_records()` returns detached copies of records. This keeps private-field access inside `LocalVectorStore`/`DocumentRegistry` themselves and makes the export boundary explicit.

**Exception/timeout handling:** lock-acquisition failure → `LockAcquisitionError`, fail closed, no partial state. Store load/snapshot errors propagate (`DocumentRegistryError`/`LocalVectorStoreError`) after lock release. Locks released in `finally`.

**Callers:** UI modules (`data.py`, `document_management.py`, `benchmark_lab.py`, `ask_documents.py`) construct one `DocumentStoreAccessor` per UI session/page lifetime and route all registry/index reads through it instead of constructing `LocalVectorStore`/`DocumentRegistry` directly. `DocumentUploadService` remains the writer path (uses the same `LockManager` entry → consistent).

**Preventing bypass:** documented convention + code review. Direct `LocalVectorStore`/`DocumentRegistry` construction remains technically possible (no runtime enforcement without module-level access control), so the design documents that **all shared-storage reads must go through the accessor** and treats direct construction as a bypass bug to be caught in review. Do not claim "all reads protected" by enforcement if direct construction remains syntactically possible; claim "protected when routed through the accessor."

**Which callers need what:**
- `document_management.py` `_render_listing` → `read_document_management_snapshot()` (combined registry+index).
- `document_management.py` `index_delete_document` → uses `DocumentUploadService` (writer path), not accessor.
- `data.py` `load_store`/`index_status` → `read_index_chunks()` / `read_source()` as needed.
- `benchmark_lab.py` → `read_index_chunks()` / `read_chunk()`.
- `ask_documents.py` → `read_retrieval_snapshot()` for retrieval (chunks, embeddings, sources, records under one lock).

### 6. Retrieval-read consistency — detached retrieval snapshot

**Correction:** Retrieval in `ask_documents.py` → `run_local_query` → `build_retriever` + `retriever.retrieve()` + `assemble_evidence()` reads chunks, embeddings (dense/hybrid), and source metadata across multiple store calls. Separate per-method lock acquisitions **do not** guarantee a consistent view across one retrieval operation.

**Approach:** `DocumentStoreAccessor.read_retrieval_snapshot() -> RetrievalSnapshot` — acquire exclusive file lock + process-wide transaction mutex once → load registry records via `registry.all_records()` → load chunks + embeddings + sources via `index.snapshot_all()` → deep-copy all → release locks → return detached snapshot.

**Retrieval flow change:** `ask_documents.py` → `run_local_query` currently takes a live `store`. New flow: `ask_documents.py` calls `accessor.read_retrieval_snapshot()` once while holding the lock, then constructs an in-memory retriever/generator over the snapshot (chunk texts from snapshot chunks, embeddings from snapshot embeddings, provenance from snapshot sources). Retrieval runs against the immutable snapshot after releasing the lock. **No live store reads occur outside the retrieval snapshot lock.**

**Exact `ask_documents.py` change:** replace `run_local_query(q, ..., index_path=...)` (which constructs a live store and reads it outside any lock) with a snapshot-based retrieval: acquire snapshot via accessor, then run the existing retrieval/scoring/generation logic against snapshot data. The retrieval algorithm and ranking behavior are preserved; only the data source changes from a live store to a detached snapshot.

**benchmark_lab.py** → `read_index_chunks()` (single read under one lock acquisition).

### 7. Exact duplicate/upload/delete semantics (from source)

- **Re-upload same filename + same content after deletion, no other record has that hash:** registry record removed on deletion → `is_update=False` → `doc_id = DocumentRecord.generate_id()` → **new document ID**. (Not the old identity.)
- **Re-upload same filename, different content after deletion:** record removed → `is_update=False` → **new document ID**.
- **Upload same content under different filename after deletion, no other record has that hash:** record removed → `is_update=False` → **new document ID**.
- **Upload content whose hash is still present in another registered document:** `existing_by_hash` non-empty → `action="unchanged"`, same existing `document_id`, same version, no new chunks/embeddings. (Only dedupe path post-deletion.)

Existing service semantics preserved; no changes to duplicate-detection or deletion semantics.

### 8. OS lock-handle lifecycle (definitive)

**Per-transaction handle lifecycle:**
1. Acquire manager lock briefly.
2. Retrieve/create the lock entry.
3. Release manager lock.
4. Acquire process-wide transaction mutex.
5. Open/create lock file.
6. Acquire exclusive OS lock.
7. Perform complete operation.
8. Attempt OS lock release.
9. Attempt file-handle close regardless of OS lock-release outcome.
10. Release process-wide transaction mutex after both OS cleanup attempts.

**Lock-handle lifecycle detail:**
- `_LockEntry` retains only the process-wide transaction mutex and canonical path. It does **not** retain an OS lock handle between transactions.
- Each transaction opens/creates the lock file, acquires the exclusive OS lock, performs its operation, releases the OS lock, and closes the file handle.
- `portalocker.Lock` (or platform equivalent) is instantiated per transaction against the lock file path; it is not retained in the lock-manager entry.
- Reads and writes use the same exclusive OS lock; no shared-lock API.

**Behavior on failures:**
- **Lock-file open failure:** `LockAcquisitionError`, fail closed, no operation, no state change.
- **Lock-acquisition timeout:** `LockAcquisitionError`, fail closed, no operation, no state change.
- **Operation exception:** exception propagates; OS lock released and file handle closed in `finally`; journal left `PREPARED` if before commit; caller receives failure result.
- **Lock-release failure:** original operation result/exception takes precedence; lock-release failure is logged as a redacted diagnostic. Transaction still considered failed if the operation failed; if operation succeeded but lock release failed, report failure (do not claim success).
- **Handle-close failure:** operation succeeds but handle close fails → failure, never success; operation fails and handle close fails → preserve the operation exception as primary and retain the handle-close failure as redacted diagnostic information.
- **Process termination while holding the lock:** OS releases the lock automatically when the process terminates; next process acquires cleanly.

**Cleanup semantics (definitive):**
- Operation succeeds; lock release succeeds; handle close succeeds → success.
- Operation succeeds; lock release fails → failure, never success.
- Operation succeeds; handle close fails → failure, never success.
- Operation fails; cleanup succeeds → preserve the original operation failure.
- Operation fails; cleanup also fails → preserve the operation exception as primary and retain cleanup failures as chained/attached diagnostic information.
- Lock release fails → still attempt handle close.
- In every case → release the process-wide mutex after OS lock cleanup attempts.

**Cleanup failures are surfaced:** redacted diagnostic (no sensitive paths/data), logged. Lock release failure does not imply the OS lock was released; fail-closed response and evidence required to verify the selected platform mechanism.

**`DocumentUploadService.close()` / context-manager support:** removed from expected changes. No persistent resource requires them with per-transaction locking.

### 9. Windows locking verification requirement

The selected concrete mechanism (`portalocker` or platform abstraction) must be verified during implementation:
- Windows exclusive-lock behavior and timeout semantics.
- Cross-process contention and release after process termination.
- Same-process serialization through the process-wide mutex.
- Fail-closed behavior when acquisition fails.
- Supported filesystem scope (local filesystem only).

Do not claim cross-process correctness based solely on design description or unit tests that do not exercise separate processes.

### 10. Deterministic test matrix

All tests use isolated temp directories, deterministic local embeddings (`HashingEmbedder`), `multiprocessing.Event`/`Barrier`/queues/pipes for explicit ordering (no arbitrary sleeps), no protected data, no external providers:

| Test | Actors | Sync | Expected final state |
|---|---|---|---|
| Two identical uploads | 2 subprocesses | Event barrier (start together), capture commit order via shared queue | 1 registry record, 1 doc ID, chunks = N, 2nd returns `unchanged` |
| Two different-document uploads | 2 subprocesses | none | both docs present, both retrievable, no duplicates |
| Concurrent updates v1→v2→v3 | doc X v1 | 2 subprocesses | Barrier + shared queue recording commit order | final version 3, final content = last committed update, no stale chunks |
| Update first, then delete | doc X v1 | 2 subprocesses | Event: update signals `COMMITTED` persisted before delete starts | doc absent |
| Delete first, then upload | doc X v1 | 2 subprocesses | Event: delete signals `COMMITTED` before upload starts | doc absent; subsequent upload → new doc ID |
| Concurrent deletions | doc X v1 | 2 subprocesses | none | X deleted; 2nd returns missing-document, not false success |
| Startup recovery racing with process | PREPARED entry | 2 subprocesses | none | one recovers, other blocks on lock, consistent state |
| Two processes recovery | PREPARED entry | 2 subprocesses | none | one recovers, other skips committed/rolled_back, no corruption |
| Lock timeout | lock held by A | B waits | B timeout < hold | B raises `LockAcquisitionError`, no state change |
| Process termination holding lock | A holds lock, partial state | A killed, B starts | none | B acquires lock (OS released), recovers, proceeds |
| Thread-level serialization | empty | 1 proc, N threads | Barrier | serialized, no lost updates |
| Retrieval during write | doc X v1 | 2 subprocesses | Barrier | reader sees v1-committed or v2-committed snapshot, never partial/torn |
| Fresh-process restart + retrieval | doc X v2 committed | fresh process | none | X retrievable, state consistent |
| Journal cleanup during transaction | PREPARED + committed | 2 subprocesses | none | cleanup does not remove PREPARED; committed preserved |
| Two service instances same process, same storage | empty | 2 services, 2 threads | Barrier | serialized via shared lock-manager entry |
| Two accessor instances same process, same storage | doc X v1 | 2 accessors, 2 threads | Barrier | serialized reads, consistent snapshots |

**Assertions:** registry state, `get_source`, `all_chunks` count/content, embeddings, version/content hash, retrieval visibility, journal state, unrelated docs preserved. **Failure condition:** any divergence, orphan chunks, duplicate records, committed-doc loss, silent success after failure, stale lock after crash.

**For each test, distinguish:** simultaneous start vs. deliberately forced operation order (via Events). For update/delete races, prove the first operation committed (via `COMMITTED` journal entry or shared confirmation) before the second proceeds.

### 11. Expected implementation file changes
- `src/measured_rag/file_lock.py` (new) — `LockManager` keyed by canonical path; cross-process lock abstraction (`portalocker` preferred, `msvcrt`/`fcntl` fallback).
- `src/measured_rag/store_accessor.py` (new) — `DocumentStoreAccessor` coordinated read accessor + `DocumentSnapshot` + `RetrievalSnapshot`.
- `src/measured_rag/document_upload.py` — use `LockManager` for cross-process lock around all public mutating entry points and `__init__` recovery; remove `self._lock`; add `LockAcquisitionError`.
- `src/measured_rag/document_registry.py` — no logic change (reads coordinated by accessor).
- `src/measured_rag/indexing/local_store.py` — add `snapshot_all() -> tuple[dict[str, dict], dict[str, list[float]], dict[str, dict]]` returning detached chunks, embeddings, and sources; callable only while caller holds coordinated lock.
- `src/measured_rag/journal.py` — keep cleanup under service lock.
- `app/ui/data.py`, `app/ui/pages/document_management.py`, `app/ui/pages/benchmark_lab.py`, `app/ui/pages/ask_documents.py` — route reads through `DocumentStoreAccessor`; `ask_documents.py` retrieval uses snapshot.
- `tests/unit/test_document_upload_p32.py` — new multi-process concurrency tests.
- `docs/PHASE_3_P3_2_CONCURRENCY_DESIGN.md` — this design record (this file).
- Dependency declaration — only if `portalocker` chosen.

No changes to M2.1–M2.6 code or protected artifacts.

### 12. P3.1 preservation analysis (unchanged)
All P3.1 guarantees preserved because the cross-process lock wraps existing P3.1 transaction code:
- `PREPARED` before mutation: unchanged.
- `COMMITTED` sole durable commit point: unchanged; success only after commit persisted.
- Exact rollback of incomplete upload/update/deletion: unchanged (`_rollback_locked`).
- Post-restoration verification before `ROLLED_BACK`: unchanged.
- Idempotent recovery: unchanged.
- Fail-closed startup: `__init__` acquires both locks, runs recovery, fails closed on `RecoveryError` or lock-acquisition failure.
- Safe journal cleanup: cleanup under same lock; cannot race with transactions.

**File-lock acquisition interacts with startup recovery:** `__init__` acquires both locks, runs recovery under both, releases both before permitting operations. Normal operations block until recovery completes. A process must never bypass the lock after a timeout/acquisition error.

### 13. Known limitations
- Single-machine, multi-process only; no distributed/multi-node.
- `portalocker` dependency not yet added; zero-dependency fallback available but unverified in this read-only task.
- Read-side locking touches UI modules; correctness depends on all read paths using the accessor. Direct `LocalVectorStore`/`DocumentRegistry` construction elsewhere bypasses the lock (documented convention, code-review enforced; not runtime-enforced).
- Long-held lock (service lifetime) alternative rejected; per-transaction locking selected.
- Exclusive lock for reads (reads block during writes); no reader/writer lock in initial design (shared-lock reliability on Windows unverified).
- Canonical-path limitation: if two distinct symlinks/junctions to the same storage root are not resolved by `os.path.realpath`, they obtain different lock entries; documented contract is callers pass the same absolute storage-root path.

### 14. Acceptance criteria (design ready for implementation)
- All shared-storage access paths identified and locked per-transaction, including read paths via coordinated accessor.
- Retrieval snapshots contain every field actual retrieval code requires (chunks, embeddings, source metadata, registry records).
- Realistic cross-process races analyzed with interleavings and permitted serialized outcomes.
- Windows-compatible locking strategy justified (`portalocker` preferred; exclusive-only fallback).
- Lock ordering explicit (manager lock briefly → process-wide mutex → OS file lock; single lock pair per entry → deadlock-free).
- Startup recovery and journal cleanup covered by the lock.
- P3.1 guarantees preserved (verified by M2.1–M2.6 regression).
- Failure/crash behavior specified (fail closed, OS releases on crash, timeout error).
- Deterministic multi-process tests planned (including same-process multi-instance/accessor cases).
- Scope and expected file changes bounded.
- No protected artifacts require modification.

**DESIGN READY FOR IMPLEMENTATION** — pending separate implementation authorization. No repository files modified in this design task. P3.3 not started.
