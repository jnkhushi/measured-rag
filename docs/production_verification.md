# Production verification — public demo

- **URL:** https://measured-rag-jnkhushi.streamlit.app/ (app frame tested directly at `/~/+/`)
- **Commit ID note:** the tested commit was `cfef013` when these checks ran. On 2026-12-15 its commit
  message was edited, which changed its ID to `86ca48c`; its files are identical. Recorded command output
  below keeps the original ID.
- **Date:** 2026-12-07 (first pass on `9a37715`/`63e3194`; final pass on `86ca48c`, section 8)
- **Method:** live interaction in a real browser (Chromium, built-in browser pane) against the public
  deployment, at desktop width and at a 375 × 812 mobile viewport. Local test results are not
  counted as evidence for any live result below.

## 1. Deployment identity

| Check | Result | Evidence |
|---|---|---|
| GitHub `main` is at `9a37715` | PASS | `git ls-remote origin main` → `9a37715304d7992584e0a405ec0a2f7c26c37e7d`; no later commits. |
| Live app contains code introduced in `9a37715` / `ccb14f4` | PASS | Top navigation "Home · AI Workspace · Explore Reliability · NIST corpus" (added in `9a37715`); "Load sample documents" loads `checkout-outage-postmortem.pdf` and `northwind-employee-handbook.pdf` (files added in `ccb14f4`); answers show `[n]` source numbering (added in `ccb14f4`). None of these exist in `6388550` or earlier. |
| Exact deployed commit SHA | BLOCKED | The app does not expose its commit, and the Streamlit Cloud dashboard was not accessible (not signed in). The deployed code is shown to contain `9a37715`'s changes, and `main` has nothing later, but the SHA itself is not verified. Branch and entry-point settings were not visible either. |

## 2. AI Workspace (live)

| # | Test | Result | Evidence |
|---|---|---|---|
| 2.1 | Load sample documents | PASS | Both samples listed: "3 pages · 6 passages" and "3 pages · 7 passages"; success notices shown. |
| 2.2 | Answerable question, grounded | PASS | "How many vacation days do employees get?" → "Employees get 28 days of paid vacation per calendar year…" [1]. This is the sample's own sentence (handbook page 2). |
| 2.3 | Every citation points to the right passage and page | PASS | Opened all three source popovers. [1] → handbook p. 2, passage `…:p2:c0`, which contains the 28-days sentence. [2] → p. 1, `…:p1:c2`, contains "Equipment remains company property…". [3] → p. 1, `…:p1:c0`, contains "REMOTE WORK POLICY…". The pages match the generated PDFs. |
| 2.4 | Upload two real PDFs; both appear independently | PASS | Uploaded `maintenance-manual.pdf` and `ferret-notes.pdf` in one action through the page's file input. Two separate cards, each "Ready · 2 pages · 2 passages"; two "ready — 2 of 2 pages" notices. |
| 2.5 | Select only document A and ask | PASS | With ferret-notes unticked (header showed "Searching 1 of 2 documents"), "At what age are ferret kits weaned?" → **Insufficient evidence**, "Searched 1 document: maintenance-manual.pdf". "Where are spare filters stored?" → "…locker seven of the lower deck. [1]", maintenance-manual.pdf p. 2. |
| 2.6 | Change selection to document B and ask | PASS | With only ferret-notes ticked: the coolant-pump question → **Insufficient evidence** (searched ferret-notes.pdf only). The ferret question → "Kits are weaned at roughly eight weeks of age. [1]", ferret-notes.pdf p. 2. |
| 2.7 | Retrieval respects selection | PASS | Results 2.5–2.6: every answer and source came only from the ticked documents. With both ticked, both questions were answered from the correct document. |
| 2.8 | Preview extracted text | PASS | The preview for maintenance-manual page 1 showed the exact page text. |
| 2.9 | Remove a document; it is no longer searchable | PASS | Removed maintenance-manual: the card disappeared, the count read "1 of 3", and the notice read "Document removed and deleted from memory." The coolant-pump question then gave **Insufficient evidence**. |
| 2.10 | Deselect all | PASS | Chat input disabled; warning "Select at least one document to search." |
| 2.11 | Reset workspace | PASS | "0 of 3", "No documents yet", 0 chat messages, input placeholder "Add a PDF to start asking" (disabled), Reset button hidden, "Load sample documents" offered again. |
| 2.12 | Unsupported question → insufficient evidence | PASS, with one exception (2.13) | "What is the capital of France?" → **Insufficient evidence** pill plus warning; no answer claimed. |
| 2.13 | Off-topic question sharing a common word | **FAIL → PASS after fix** | Before the fix (`9a37715`): "What are the six CSF 2.0 Functions: Govern, Identify, …?" was labelled "Answer from cited passages" and answered with irrelevant sentences ("…reviewed every six months.", "Economy class is standard for flights under six hours."). After `63e3194` and an app reboot, re-tested live: **Insufficient evidence**, "the cited passages match only 1 of the question's 9 key terms", no sources. "How many days does a ferret pregnancy last?" was also refused (1 of 5). In-scope questions were still answered with correct sources: vacation days → handbook p. 2; outage cause → postmortem p. 2. |
| 2.14 | Invalid upload error state | PASS | A non-PDF named `fake.pdf` → "fake.pdf: This file is not a PDF. Only PDF files are accepted."; no document added; no exception. |
| 2.15 | Conversation history | PASS | Earlier turns stayed visible; the header counted questions ("· 2 questions so far"). |

## 3. Explore Reliability (live)

| # | Test | Result | Evidence |
|---|---|---|---|
| 3.1 | All five sections open without errors | PASS | Overview, Strategy comparison, Configurations, Questions and Methodology each rendered; 0 `stException` elements. |
| 3.2 | Strategy comparison values match the published report | PASS | The live per-query MRR labels for the 5 answerable queries match `retrieval_eval_nist_v1.json` exactly: Dense 1, 1, 0.5, 0.5, 1; BM25 1, 1, 1, 0.5, 1; Hybrid 1, 1, 1, 0.5, 1. The live summary "Hybrid RRF higher on 1, tied on 4" matches. `q-noanswer-001` is explicitly excluded, with an explanation. |
| 3.3 | Change strategy and metric (Configurations) | PASS | Strategy → BM25 and metric → Hit rate@5; the heading updated to "Hit rate@5 by configuration · BM25". |
| 3.4 | Configuration filters | PASS | "Only configurations with comparable labels" → "Showing 2 of 54 configurations (36 of 972 rows)". Removing chunk size 250 → "36 of 54 configurations (648 of 972 rows)" (36 × 18 = 648, correct). |
| 3.5 | Compare two configurations matches the data | PASS | Dense MRR difference +0.100 on 1 query: the published data gives dim128 = 0.9 and dim384 = 0.8 for `chunk500_overlap50_fixed`. BM25 Hit rate difference 0.000, tied on 5, is consistent with the data. |
| 3.6 | 972-row dataset accessible | PASS (with limitation I-6) | The filters operate over all 972 rows (live counts above). Individual rows (configuration × strategy × query) are reachable through the per-query comparison. There is no flat 972-row table or export. |
| 3.7 | Missing, zero and unavailable not conflated | PASS | The Overview legend defines five distinct states (Measured, Zero (measured), Not applicable, Unavailable, Missing), with "This is not a zero" for Not applicable. Not-comparable ablation values are flagged as such. |
| 3.8 | Questions section | PASS | 15 cases × 2 runs; run and outcome filters; "Only cases that differ between runs (3)"; case investigation shows the fixed excerpts and cited chunk IDs. States that this is retrieved_snapshot mode, not retrieval. |
| 3.9 | Provenance and caveats | PASS | Sample sizes, single-run caveats, label-validity warning (2 of 54 comparable) and methodology tables all present. |

## 4. Usability (live)

| # | Test | Result | Evidence |
|---|---|---|---|
| 4.1 | Desktop layout | PASS | Screenshots during the session: landing hero, workspace two-column layout, Reliability sections. |
| 4.2 | Mobile (375 px): no horizontal overflow | PASS | On Home, AI Workspace (with an answer), Explore Reliability (all sections) and NIST corpus: `documentElement.scrollWidth` = 375 = viewport, and no element extends past the viewport outside scrollable tables and charts. |
| 4.3 | Mobile readability | PASS (minor I-4) | The answer, sources and input are readable in a single column. Source-chip labels truncate the page number. |
| 4.4 | Navigation | PASS | All four top-nav items and the Home buttons land on the right page. |
| 4.5 | Empty, loading and error states | PASS | Empty workspace guidance; processing status during upload; spinner while answering; invalid-upload error; insufficient-evidence warning; deselect-all warning. |
| 4.6 | No decorative or inert controls | PASS | Every control exercised (upload, samples, Search this, Remove, Preview, Reset, suggestions, chat, source popovers, all Reliability selectors, switch and filters) changed state or output. |
| 4.7 | Scripted clicks on "Search this" | n/a | A scripted label click did not toggle the checkbox; real mouse clicks did, every time. This is a test-harness artefact, not a product bug. |

## 5. Security and data integrity

| # | Test | Result | Evidence |
|---|---|---|---|
| 5.1 | Uploads are session-only (live) | PASS | A second, independent browser session opened while the first held two documents and a chat history: "0 of 3 · No documents yet", 0 messages, no sample names in the page. |
| 5.2 | No shared-server disk persistence | NOT TESTED live | The Streamlit Cloud filesystem cannot be inspected. Code-level only: `VisitorWorkspace` uses an in-memory `EphemeralIndex` that refuses save and load, and extraction runs in a subprocess on in-memory bytes. Covered by the unit tests, not verified on the server. |
| 5.3 | Visitor workspace cannot reach the NIST index | PASS | A NIST question asked in the workspace returned no NIST content (no `nist-csf` IDs, no CSF passages). Every source was a visitor document (see I-1 for the answer quality). |
| 5.4 | NIST corpus is read-only in public mode | PASS | NIST corpus page: tabs Ask the corpus, Documents, Index health; 0 uploaders; no Run Benchmark, Upload or Delete actions. The Ask tab returned a grounded answer from `nist-csf-2.0-overview` chunks. |
| 5.5 | Protected NIST files unchanged | PASS | On `origin/main`, the git blobs equal the local files: index sha256 `7193667DDF43…`, manifest `6A3BF4C2AB85…`. No commit since `842f7aa` touches `data/index` or `data/raw`. The live app loaded the index; its startup hash check fails closed otherwise. |
| 5.6 | No CISA content | PASS | "cisa" (case-insensitive) is absent from the NIST corpus and Explore Reliability pages. |
| 5.7 | No fabricated results or unsupported claims | PASS, with one caveat (I-1) | The landing figures (3 strategies, 6 queries, 972 rows / 54 configurations, 15 cases) are computed from the hash-verified published reports. The samples are labelled fictional. Caveat: the claim "says so plainly when the evidence is not there" does not hold for test 2.13. |

## 6. Issues found

| ID | Severity | Issue | Status |
|---|---|---|---|
| I-1 | **High** | The relevance gate can accept off-topic evidence that shares a common word ("six") with the question. The answer is then labelled "Answer from cited passages" with irrelevant sentences, which contradicts the product's core promise. | **Fixed in `63e3194`, verified live.** With owner approval, the AI Workspace now requires the cited passages to cover at least half of the question's key terms, and refuses otherwise. The shared answer pipeline, the NIST "Ask the corpus" tab and the published NIST evaluation are unchanged, so the published results remain valid. Regression tests were added; the full suite passed (993 passed, 2 skipped). |
| I-2 | Medium | Answers can include low-relevance extra sentences (the vacation answer also lists remote work and equipment). Chunk overlap can repeat the same sentence as two sources. | **Partly fixed in `a0d7ac1`/`86ca48c`, verified live (section 8).** Visitor answers drop unsupported, weakly related and near-duplicate sentences (at most 3 kept). Some loosely related extras remain (8.3). |
| I-3 | Low | The refusal warning shows an internal reason code, "(insufficient_relevant_evidence)". | **Fixed in `8d3f564`, verified live (8.3).** The code is logged, not shown. |
| I-4 | Low | On mobile, source-chip labels truncate the page number; it is visible after opening the chip. | **Fixed in `8d3f564`, verified live (8.6).** |
| I-5 | Low | The NIST corpus Ask tab still shows raw `[chunk_id=…]` markers and the label "Answer generated from retrieved evidence", unlike the workspace. | **Fixed in `8d3f564`, verified live (8.5).** |
| I-6 | Low | No flat view or export of the 972 ablation rows; they are reachable through filters and per-query comparison. | **Fixed in `8d3f564`, verified live (8.4).** |
| I-7 | Info | Streamlit Cloud did not redeploy automatically after pushes; a manual reboot was needed. | Operational; reboot after each push. |
| I-8 | Info | The exact deployed SHA cannot be read from the app. | See section 1. |

## 7. Ready for recruiters?

> Superseded by the final pass in section 8 and the decision in [RELEASE_REPORT.md](RELEASE_REPORT.md). The text below is the earlier verdict on `63e3194`.

**Yes, for the tested journeys.** A first-time visitor can open the URL, understand the
product, load samples or upload their own PDFs, ask questions, open the exact cited passages
with page numbers, scope questions to chosen documents, remove and reset, and explore the
real published evaluations interactively on desktop and mobile. Every control tested works.
Hash-verified NIST data and session isolation held under live testing.

The previously material caveat (I-1, off-topic questions answered with irrelevant sentences)
is fixed and re-verified live. The remaining issues (I-2 to I-6) affect answer polish and
presentation, not correctness of refusals or data integrity. The deployed code includes
`63e3194`: the refusal message it introduced appears live. The exact SHA is still not readable
from the app, and Streamlit Cloud needed a manual reboot to pick up each push.

## 8. Final pass on `86ca48c` (live)

`86ca48c` was pushed to `main` (`git ls-remote origin main` → `cfef013a98807ae843eaa7a5874d74fc6054dcdc`).
The live app shows behaviour that only `86ca48c` has (8.1), so it was serving that code during
these tests. The exact SHA is still not readable from the app (I-8). All tests below were run
in a real browser after that deployment.

### 8.1 Deployment identity

| Check | Result | Evidence |
|---|---|---|
| Live app runs `86ca48c` code | PASS | "How much money is there for setting up a home office?" now includes "A one-time home office allowance of 600 euros covers a desk, a chair or lighting. [1]". Before `86ca48c` the shared selector never chose that sentence for this question. |

### 8.2 AI Workspace journey

| # | Test | Result | Evidence |
|---|---|---|---|
| 8.2.1 | Load samples | PASS | Both samples "ready — 3 of 3 pages" (6 and 7 passages). |
| 8.2.2 | Reset | PASS | "No documents yet", 0 messages. |
| 8.2.3 | Upload two PDFs in one action | PASS | `maintenance-manual.pdf` and `ferret-notes.pdf`: two cards "Ready · 2 pages · 2 passages", header "Searching 2 of 2 documents". |
| 8.2.4 | Select only document A | PASS | Real click unticked ferret-notes → "Searching 1 of 2 documents". Ferret question → Insufficient evidence ("Searched 1 document: maintenance-manual.pdf"). "Where are spare filters stored?" → "Spare filters are stored in locker seven of the lower deck. [1]". |
| 8.2.5 | Remove a document | PASS | Removed maintenance-manual → "Document removed and deleted from memory.", "Searching 1 of 1 document". The filters question → Insufficient evidence; the ferret question → "Kits are weaned at roughly eight weeks of age. [1]". |
| 8.2.6 | Source popover | PASS | "[1] p. 2 · ferret-notes.pdf" opens "ferret-notes.pdf · page 2 · Retrieval rank 1 · cited in the answer · passage `…:p2:c0`" with the exact sentence. |
| 8.2.7 | Invalid upload | PASS | Non-PDF `fake.pdf` → "This file is not a PDF. Only PDF files are accepted."; 0 exceptions; document count unchanged. |
| 8.2.8 | Deselect all | PASS | Chat input disabled; "Select at least one document to search." |

### 8.3 Answer quality (live, samples)

| Question | Kind | Result | Live answer |
|---|---|---|---|
| How much money is there for setting up a home office? | paraphrase, previously missed | PASS | Equipment sentence and the 600-euro allowance sentence, both [1]. |
| How much holiday do staff receive each year? | synonyms | PASS, with extras | "Employees get 28 days of paid vacation per calendar year…" [2], plus the learning-budget and carry-over sentences (loosely related; see I-2). |
| Why did checkout go down? | synonym ("why" → cause) | PARTIAL | Answered with the outage window and traffic sentences and the document's title line. The cause sentence ("caused by a configuration change") is not included; "What caused the checkout outage?" returns it (tested locally). Listed as a limitation. |
| What is the policy on company cars? | off-topic, shares "policy"/"company" | PASS | Insufficient evidence, "match 1 of its 3 key terms". No reason code shown. |
| What are the six CSF 2.0 Functions…? | other corpus | PASS | Insufficient evidence, "1 of its 9 key terms". |

### 8.4 Explore Reliability

| # | Test | Result | Evidence |
|---|---|---|---|
| 8.4.1 | Five sections | PASS | Overview, Strategy comparison, Configurations, Questions, Methodology: each rendered, 0 exceptions, no "CISA". |
| 8.4.2 | All 972 rows | PASS | "All 972 ablation rows": "972 of 972 rows match. Showing rows 1–50"; null metrics are explained as not zeros. |
| 8.4.3 | Search | PASS | "q-exact-001" → "162 of 972 rows match" (54 configurations × 3 strategies), "Page (of 4)". |
| 8.4.4 | Comparable-labels filter | PASS | With the search above → "6 of 972 rows match" (2 comparable configurations × 3 strategies). |
| 8.4.5 | Pagination | PASS | Page 20 → "Showing rows 951–972". |
| 8.4.6 | CSV export | PASS (label), file NOT TESTED live | The button reads "Download the 972 matching rows (CSV)" and follows the filter ("…162 matching rows"). No file was downloaded in the live test; the CSV content is covered by unit tests. |

### 8.5 NIST corpus

| Test | Result | Evidence |
|---|---|---|
| Read-only | PASS | Tabs Ask the corpus / Documents / Index health; 0 file uploaders; buttons only "Ask" and "Clear". |
| Readable answer and sources | PASS | "What are the core functions of the NIST Cybersecurity Framework?" → three sentences marked [1]–[3]; sources "[1] NIST CSF 2.0 overview · passage 1" etc.; passage IDs listed separately for traceability; no `chunk_id=` markers, no reason codes, no "CISA". One sentence keeps a Markdown `**` from the source text (shared generator output, unchanged by design). |

### 8.6 Mobile (375 × 812) and security

| Test | Result | Evidence |
|---|---|---|
| No horizontal overflow | PASS | Home, Explore Reliability, NIST corpus and AI Workspace (with answer): `scrollWidth` = 375 = viewport; 0 elements past the viewport outside tables and charts. |
| Source chips | PASS | "[1] p. 2 · northwind-employee-handbook.pdf" wraps onto two lines inside the viewport; the page number is visible and not clipped. |
| Second-session isolation | PASS | A new browser tab opened while the first session held a document and 4 questions: "0 of 3", "No documents yet", 0 messages, none of the first session's file names. |
| Home page | PASS | Hero, the four facts (3 strategies, 6 queries, 972 rows / 54 configurations, 15 cases) and both entry buttons; 0 exceptions. |
| Server disk persistence | NOT TESTED live | As 5.2: the Streamlit Cloud filesystem cannot be inspected. Code-level and unit-test evidence only. |
