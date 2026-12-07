# Implementation Roadmap

Ordering principle: **build the foundation that can be verified without external services first** (DB, dataset, APIs). After that come the marks-heavy AI parts (retrieval at 15 marks, multi-turn at 20), then the UI at 5 marks. Level 2 starts only after the Level 1 acceptance checklist passes.

Status legend: ☐ not started · ◐ in progress · ☑ verified

## Prerequisites (owner: user)
| Item | Needed by | Status |
|---|---|---|
| Docker Desktop running (`docker info` succeeds) | M2 | ☑ running; `postgres` healthy (2026-12-07) |
| `GEMINI_API_KEY` in `backend/.env` | M4 (embeddings), M5+ | ☑ set (2026-12-07) |
| Node 22, uv, Git | M2/M7 | ☑ present (Node 22.14, uv 0.12.15, Docker CLI 29.8) |

## M1 — Assessment & architecture ☑
- Read the PDF (6/6 pages), all 50 dataset records and the UI reference.
- Verified current Gemini model IDs and the embedding API from the official docs, and the current NCERT chapters from the official PDFs.
- Renamed the resources to their canonical filenames (hashes unchanged).
- Deliverables: `ASSESSMENT_ANALYSIS.md`, `TECHNICAL_ARCHITECTURE.md`, this file.

## M2 — Backend foundation ☑
Verified 2026-12-07: migration at `0001_initial`, 34 tests pass, ruff clean.

**Files:** `docker-compose.yml`, `.gitignore`, `backend/pyproject.toml`, `backend/.env.example`, `backend/app/{main.py, core/config.py, core/logging.py, database/session.py, models/*.py}`, `backend/alembic/*`, `backend/tests/test_health.py`
**Done when:**
- `docker compose up -d` gives a healthy `postgres` service (pgvector image); the extension is created by the initial migration, not by hand.
- `uv run alembic upgrade head` creates all 6 tables + the HNSW index; `alembic downgrade base` works.
- `GET /health` returns DB status + the pgvector version; pytest passes against the real DB.
- First commit (initial structure + docs).

## M3 — Student dataset integration ☑
Verified 2026-12-07: validator reports 5 / 10 / 50 / 5 per session and exits non-zero on 12 corrupted variants; import twice gives 5+10+50 inserted, then all unchanged with identical row fingerprints; 74 tests pass (40 new); endpoints checked with a running server against the dev DB.
Deviation: the 409 for writes to imported sessions is implemented in `services/session_service.get_writable_session` and unit-tested. It's reached over HTTP once `POST /sessions/{id}/messages` lands in M6.

**Files:** `schemas/student_interaction.py`, `ingestion/student_dataset_loader.py`, `scripts/validate_student_dataset.py`, `scripts/import_student_dataset.py`, `api/students.py`, `api/sessions.py` (read side), tests
**Done when:**
- The validator prints 5 students / 10 sessions / 50 interactions / 5 per session, no duplicates, chronological order. It exits non-zero on a corrupted copy (tested with fixtures).
- The importer is idempotent: running it twice leaves the same row counts and changes no rows.
- `GET /students`, `GET /students/{id}/sessions`, `GET /sessions/{id}/messages` return the tutor → student → tutor timeline.
- `POST /sessions` creates live sessions, and the isolation test passes (a session of STU_001 never returns STU_003 data; imported sessions reject writes with 409).

## M4 — Academic ingestion ☑
Verified 2026-12-07:
- 12 sources acquired, with dates recorded as stated: 2 NCERT chapters (First Edition April 2026), 5 NASA pages and 5 ISRO pages.
- Ingestion gives 118 chunks (84 NCERT, 17 NASA, 17 ISRO). A re-run reports all 118 unchanged and makes 0 embedding calls.
- recall@5 = 1.0 (hit@1 1.0, MRR@5 1.0) on 25 probes, for chunk targets 300, 400 and 500. I kept 400; see `docs/RETRIEVAL_EVALUATION.md`.
- τ = 0.67 separates all 8 off-topic probes (max 0.612) from the answerable ones (min 0.730).
- 94 tests pass (20 new, offline with a fake Gemini client), and ruff is clean.

Deviations:
- No CBSE syllabus document was added (step 3 was optional).
- The previous edition's chapters were not added: the 2026 book is the current one, and the assessment topics map onto Ch 4 and Ch 6.
- Added `scripts/write_source_inventory.py` (the inventory is generated) and migration `0002_source_metadata`.

**Files:** `ingestion/sources_manifest.yaml`, `acquire.py`, `pdf_parser.py`, `html_parser.py`, `cleaner.py`, `chunker.py`, `embedder.py`, `db_loader.py`, `scripts/ingest.py`, `scripts/validate_retrieval.py`, `docs/SOURCE_INVENTORY.md`
**Steps:**
1. Pin the exact NCERT URLs for Ch 4 and Ch 6 of the 2026-27 Class 9 Science book and confirm the book title and edition from the prelims PDF. Decide whether the previous edition's "Motion" / "Force and Laws of Motion" PDFs are still officially available and worth adding.
2. Curate 6–10 NASA/ISRO pages (Newton's laws, rocket thrust in vacuum, PSLV/GSLV/LVM3, Chandrayaan-3 launch). Record dates exactly as published, or as "not stated".
3. Optionally add CBSE syllabus 2026-27 Class 9 Science for curriculum boundaries.
4. Run ingestion; inspect chunks by hand (equations intact, section IDs correct, page numbers right).
5. Write ~20 probe queries with expected sections (unseen wording). Measure recall@5 for chunk sizes {300, 400, 500} and pick the best; set the threshold τ from the score distribution of relevant vs off-topic probes.

**Done when:** ingestion is re-runnable without duplicates; recall@5 is reported; SOURCE_INVENTORY lists every source with edition, date, URL, access date and licence note; raw files stay out of Git.

## M5 — RAG + Gemini ☑ (closed 2026-12-07)
Verified 2026-12-07:
- 120 tests pass (26 new, with fake Gemini clients), and ruff is clean.
- Startup `models.get` against the real API confirms `gemini-3.8-flash`, `gemini-3.5-flash-lite` and `gemini-embedding-2` exist and support the actions we use. The result is at `GET /health/models`. Each answer's diagnostics record the configured ID and the model version the API reports.
- Real grounded answers through `scripts/ask.py`:
  - rocket lift-off (Learn), cited NCERT 6.6 p. 109 and NASA;
  - a false premise about constant force, corrected and cited NCERT 6.3;
  - photosynthesis gave `out_of_scope` (best score 0.582, below τ);
  - Challenge mode asked a guiding question without revealing the answer;
  - Research mode labelled facts, inferences and open questions.
- Real failure path: `gemini-3.8-flash` answered 503 "high demand" or timed out all day, and every attempt became `provider_error` with no model text.
- Reliability remediation (2026-12-07, commit `c702460`):
  - Isolated live diagnostic (`scripts/diagnose_gemini.py`; same key, SDK and endpoint): `gemini-3.5-flash-lite` passed minimal, structured, streaming and RAG. `gemini-3.8-flash` returned 503 UNAVAILABLE and then 504 DEADLINE_EXCEEDED on every request. The model ID sent matched configuration. The cause is provider capacity, not the key or the application.
  - `GEMINI_MODEL=gemini-3.5-flash-lite` is now the default. `GEMINI_CANDIDATE_MODEL=gemini-3.8-flash` is diagnostic only, never a fallback, and **unverified**.
  - Retries now use the SDK's `HttpRetryOptions` (bounded attempts, exponential backoff, jitter) for 502/503/504 and transport errors. 429 is decided from `RetryInfo`/`QuotaFailure`. Auth, unknown-model and malformed-request errors are never retried.
  - Diagnostics report the model requested vs. used (from the request URL), HTTP status, attempt log, error category, response ID and `Server-Timing`.
  - 152 mocked tests pass (real SDK, scripted HTTP transport). The opt-in live suite (`tests/live`, `RUN_LIVE_GEMINI=1`) passed on Flash-Lite, including a grounded RAG answer; the candidate test failed (504).
- Embedding reliability and request deadline (2026-12-07): the SDK sends one request per embedding call (verified), so the embedder's loop is the only retry layer. It now retries timeouts and connection errors too, never retries a daily quota or permanent errors, has a circuit breaker, and every answer runs within `TUTOR_REQUEST_DEADLINE_S` (90 s). Same model, same 118 vectors. 180 mocked tests pass (28 new).
- Multi-provider generation failover (Groq / GPT-OSS) was reviewed and **deferred** by the owner.
- Not blocking: `gemini-3.8-flash` stays unverified until a live run succeeds (`scripts.diagnose_gemini --models gemini-3.8-flash`).

Deviations:
- Every mode searches all curated categories (architecture §4, step 6 note).
- The query-rewrite and direct-baseline prompts move to M6 and M8, where they are used.

**Files:** `services/gemini_client.py`, `retrieval/retriever.py`, `services/prompt_builder.py`, `prompts/*.md`, `schemas/tutor.py`, `services/response_validator.py`, `services/citation_validator.py`, tests with fake clients
**Done when:**
- A startup check confirms the configured model IDs via `models.get`, and the actual IDs are recorded in diagnostics.
- A single-turn grounded answer returns valid citations that resolve to real chunks.
- Failure-path tests pass: timeout → `provider_error`; malformed JSON → one repair → `invalid_output`; unknown citation → stripped + warning; no evidence above τ → `insufficient_evidence`; injected instruction in evidence → ignored.

## M6 — Multi-turn engine & modes
**Files:** `services/history_service.py`, `services/query_rewriter.py`, `services/conversation_service.py`, `api/messages.py`, `GET /diagnostics`, `GET /sources/{id}`
**Done when:**
- The rocket demo chain (Newton 3 → rockets → "without air?" → "ISRO example") retrieves the right evidence at each turn. Verified by logs and by a scripted real-model run.
- The three modes show observably different behaviour on the same question (Challenge doesn't reveal the answer first).
- Isolation is tested across two live sessions of the same student and across students.
- Retry with the same `client_message_id` doesn't duplicate messages.

## M7 — React frontend
**Files:** `frontend/` (Vite React-TS), `src/types/api.ts`, `src/services/api.ts`, hooks, components per the architecture §10
**Done when:**
- STU_003 / Session 02 shows the 15-item historical timeline in the correct order.
- A new session plus live chat works end-to-end against the real backend, and diagnostics update per response and clear on session change.
- All states are demonstrable: loading, empty, error + retry (backend stopped), unsupported (off-topic question), insufficient evidence.
- The Level 2 panel shows "not enabled" without values; the layout works at a narrow width.
- An OpenAPI snapshot test guards TS/Pydantic drift.

## M8 — Testing & evaluation
**Files:** `backend/evaluation/{fixtures/level1_cases.yaml, run_eval.py, scoring.py, results/, report.md}`
**Done when:** the 9 Level 1 cases are authored *before* the first run and executed for `rag`, `direct` and `rag_no_rewrite` on the real model. The report has denominators, P50/P95, tokens, citation validity, failures and quota notes. The full pytest suite passes.

## M9 — Submission
README (architecture diagram, setup verified from a clean clone, API, model config, UI guide, decisions, limitations), `API_DOCUMENTATION.md`, GCP mapping with costs checked against current pricing pages, AI usage declaration, demo script (≤3 min, including a failure/uncertainty path).

## Level 2 (after the L1 checklist) — outline
1. Concept taxonomy + map the 10 dataset prompts to concepts.
2. Author expected outcomes for the 6 L2 benchmark cases from the dataset (documented as candidate-authored).
3. Evaluator service: grounded, append-only `answer_evaluations` for the 50 imported answers + live Challenge-mode answers.
4. Misconception aggregation across turns and sessions; learning-state snapshots with supersession.
5. Recommendations; contrast STU_003 vs STU_004 on *Force and Laws of Motion* (same topic, different trajectories).
6. Enable the Level 2 panel and the Learning Intelligence Report endpoint.

## Commit plan
One or more commits per milestone with descriptive messages (e.g. `feat(dataset): validate and idempotently import student interactions`). No `.env`, no raw textbook PDFs, no embeddings dumps.
