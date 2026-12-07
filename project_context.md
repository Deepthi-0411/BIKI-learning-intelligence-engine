# B.I.K.I. Academic AI — Project Context

Snapshot taken **2026-12-07** (updated during Milestone 6). It is a handover summary for whoever picks the work up next, human or AI. The authoritative design is in `docs/TECHNICAL_ARCHITECTURE.md`; this file is a map, not a replacement.

---

## 1. What the project is

A context-aware academic tutor for **CBSE / NCERT Class 9 Science (Physics)**, built for the BIKI AI/ML technical assessment. It covers the topics *Motion* and *Force and Laws of Motion*. It answers through **Retrieval-Augmented Generation** over the NCERT textbook and curated NASA/ISRO pages, keeps multi-turn sessions per student, and offers three learning modes (Learn, Challenge, Research). The frontend is React + TypeScript and shows AI diagnostics.

- **Level 1** is mandatory.
- **Level 2** (answer evaluation, misconceptions, adaptive recommendations) is optional and designed to extend the same app later.

---

## 2. Architecture

```
React + TS (Vite)  ──HTTP/JSON──>  FastAPI (Pydantic v2, sync SQLAlchemy 2)
                                     │
        ┌────────────────────────────┼──────────────────────────────┐
        │                            │                              │
  students/sessions API      RAG pipeline (M5/M6)             Offline CLIs
  (session_service)          history → query rewrite →        acquire → parse → clean →
                             embed → pgvector top-K →         chunk → embed → load
                             grounded prompt → Gemini →       student dataset validate/import
                             validate JSON + citations
        │                            │                              │
        └──────────────> PostgreSQL 16 + pgvector (Docker) <────────┘
                                     │
                             Gemini API (google-genai SDK)
```

| Layer | Choice |
|---|---|
| API | FastAPI + Uvicorn, Pydantic v2, error envelope `{error:{code,message,request_id}}`, `X-Request-ID` on every response |
| Database | PostgreSQL 16 + pgvector 0.8.7 in Docker (`pgvector/pgvector:pg16`, port **5433**, localhost only), SQLAlchemy 2 (sync) + psycopg 3, Alembic |
| Generation model | `gemini-3.5-flash-lite` (env `GEMINI_MODEL`). `gemini-3.8-flash` is a diagnostic candidate only (`GEMINI_CANDIDATE_MODEL`), unverified |
| Embeddings | `gemini-embedding-2`, **768 dims** (env `GEMINI_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`), HNSW cosine index |
| Parsing | PyMuPDF (PDF), BeautifulSoup + lxml (HTML) |
| Orchestration | Plain Python services, no agent framework |
| Tooling | `uv` (Python 3.14), pytest, ruff; npm/Vite for the frontend (M7) |

**Database tables:**
- `sources`, `knowledge_chunks` (vector(768)): the academic knowledge base.
- `students`, `sessions` (`origin` = imported | live), `messages`: conversations.
- `assessment_interactions`: the supplied student dataset, kept separate from the knowledge base and from live messages, and never embedded.
- Level 2 tables are designed in architecture §7 but not created yet.

Migrations: `0001_initial`, then `0002_source_metadata`, which adds `sources.metadata` JSONB.

---

## 3. Completed work

### M1 — Assessment and architecture ✅
- All three assessment resources were read: the PDF (6 pages), the JSON dataset (50 records) and the UI reference image.
- Design docs written: `docs/ASSESSMENT_ANALYSIS.md`, `docs/TECHNICAL_ARCHITECTURE.md`, `docs/IMPLEMENTATION_ROADMAP.md`.

### M2 — Backend foundation ✅ (on `master`)
- Docker Postgres + pgvector, with the extension created by the migration.
- Config with secrets held as `SecretStr`, JSON logging.
- `GET /health` (liveness) and `GET /health/ready` (database, pgvector and migration checks; returns 503 on failure).

### M3 — Student dataset integration ✅ (merged into `master` as a fast-forward, not pushed)
- **Validator:** `scripts/validate_student_dataset.py` confirms 5 students, 10 sessions, 50 interactions and 5 per session. It also checks duplicates, turn order, chronology, time zones and extra or invented fields. Tested against 12 corrupted variants.
- **Importer:** `scripts/import_student_dataset.py` is idempotent (a re-run reports every row "unchanged"). If the database holds different values it aborts and rolls back rather than overwrite. Imported sessions are `read_only`.
- **APIs:**
  - `GET /students`
  - `GET /students/{id}/sessions` (newest first, labelled "Session 01" / "Session 02")
  - `POST /sessions` (new empty live session)
  - `GET /sessions/{id}`
  - `GET /sessions/{id}/messages`: imported records expand to *tutor_prompt → student_response → tutor_followup*.
  - An optional `?student_id=` makes the API return 403 when the session belongs to someone else.
- **Tests:** 74 passing (at the end of M3), ruff clean.

### M4 — Academic ingestion ☑ verified (merged into `master`)

**Done and verified:**
- **Gemini key:** confirmed working. Both model IDs exist, and embeddings return 768-dimensional unit vectors.
- **Sources pinned and downloaded:** 12 sources in `data/raw/sources/` (git-ignored). Their SHA-256 hashes and access dates are in `data/raw/sources/acquisition.json`.
  - **NCERT (2):** *Exploration: Textbook of Science for Grade 9*, First Edition April 2026, ISBN 978-93-5729-567-3. Ch 4 "Describing Motion Around Us" (`iesc104.pdf`, pp. 48–71) and Ch 6 "How Forces Affect Motion" (`iesc106.pdf`, pp. 94–115).
  - **NASA (5):** Glenn pages "Newton's Laws of Motion", "What is Thrust?", "Rocket Thrust" and "Rocket Thrust Equation"; nasa.gov "What Is a Rocket?".
  - **ISRO (5):** PSLV, LVM3 (`GSLVmk3_CON.html`), GSLV Mk II, Chandrayaan-3 Details, and the CE20 vacuum ignition trial (dated 2025-02-08).
- **Ingestion pipeline built:** `acquire`, then `pdf_parser` / `html_parser`, then `cleaner`, `chunker`, `embedder` and `db_loader`. Run with `scripts/ingest.py`.
- **Ingested into the dev database:** **118 chunks** (NCERT 84, NASA 17, ISRO 17). Ingestion was re-run; unchanged chunks are neither re-embedded nor rewritten.
- **Basic retriever:** `app/retrieval/retriever.py` does pgvector cosine top-K, filters by category or source, and refuses to mix embedding configurations.

- **Retrieval validated:**
  - `scripts/validate_retrieval.py` runs the 33 probes in `backend/evaluation/retrieval_probes.yaml` (25 answerable, 8 off-topic).
  - recall@5 = 1.0 for 300-, 400- and 500-token chunks; 400 kept.
  - τ = 0.67 (`RETRIEVAL_MIN_SCORE`) separates off-topic probes (max 0.612) from answerable ones (min 0.730).
  - Full write-up: `docs/RETRIEVAL_EVALUATION.md`.
- **Tests:** 94 pass, including 20 offline tests in `tests/test_ingestion.py` and `tests/test_knowledge_store.py`, which use the fake Gemini client in `tests/fakes.py`. The migration round trip now covers `0002`.
- **`docs/SOURCE_INVENTORY.md`:** generated by `scripts/write_source_inventory.py`.

### M5 — RAG + Gemini ☑ closed (fast-forwarded into `master` at `ded939f`, not pushed)

- **Pipeline** (`services/tutor_service.py`): embed the question, retrieve the top 5, keep chunks scoring ≥ τ as evidence E1..En, build the prompt (`prompt_builder.py`, templates in `app/prompts/`), generate JSON (`gemini_client.py`), make one format repair if needed, then validate citations server-side (`citation_validator.py`).
- **Statuses:** `answered`, `clarification_needed`, `out_of_scope`, `insufficient_evidence` (forced by the server when nothing reaches τ), `provider_error` and `invalid_output`. The last two never show model text.
- **Startup check:** `models.get` runs in the background, with the result at `GET /health/models`. Diagnostics record the configured model ID, the model version the API reports, tokens, per-stage latency, the prompt hash, retries, repair and warnings.
- **CLI:** `scripts/ask.py` (single turn, stores nothing).
- **Verified on 2026-12-07:**
  - 120 tests pass (26 new, fake Gemini clients).
  - Real answers from `gemini-3.5-flash-lite`: rocket (Learn and Research), false premise, out-of-scope, Challenge.
  - Real `provider_error` from `gemini-3.8-flash`, which returned 503 or timed out all day.
- **Reliability remediation (2026-12-07, commit `c702460`):**
  - Root cause: `gemini-3.8-flash` returned 503 UNAVAILABLE / 504 DEADLINE_EXCEEDED on every request in an isolated diagnostic, while the same key, SDK and endpoint worked on `gemini-3.5-flash-lite`. It is provider capacity, not configuration.
  - Default switched to Flash-Lite; 3.8 kept as `GEMINI_CANDIDATE_MODEL` (diagnostics and opt-in live tests only).
  - SDK retries (D17, revised), traced HTTP attempts (`services/http_trace.py`), richer diagnostics, `scripts/diagnose_gemini.py`, opt-in live tests in `tests/live/`.
  - 152 mocked tests pass. Live: Flash-Lite generation and a grounded RAG answer passed; 3.8 failed.
- **Embedding reliability and request deadline (2026-12-07):** embedder retries timeouts/connection errors/5xx/per-minute 429s (4 attempts, 2/4/8 s), never daily quota or permanent errors; circuit breaker (3 failures, 30 s); `TUTOR_REQUEST_DEADLINE_S=90` covers embedding, generation and repair. Same model and 118 vectors. 180 tests pass.
- **Deferred by owner:** Groq / GPT-OSS generation failover. No second embedding provider, no re-embedding.
- **Not blocking:** 3.8 stays unverified until a live run succeeds.
- **Known limitation:** the server checks that a cited ID exists in the evidence, not that the evidence entails the claim. Some Flash-Lite claims were loosely supported. Measure this in M8.

### M6 — Multi-turn engine ◐ implemented, not closed (branch `m6/multi-turn`, `88f74ee`, `4544a71`, not pushed)

- **API:** `POST /sessions/{id}/messages`, `GET /sessions/{id}/diagnostics`, `GET /sources/{id}` (README "Conversation API").
- **Flow** (`services/conversation_service.py`): ownership and writability checks; student message committed first (`pending`) under a per-session `client_message_id`; row lock `FOR UPDATE NOWAIT` (409 `message_in_progress`); final replies replayed with no model call; session-scoped history (`history_service.py`); query rewrite with fallback (`query_rewriter.py`, `prompts/query_rewrite.md`); answer within one shared deadline; reply upserted (one per student message, `previous_failures` kept).
- **Retrieval:** the rewrite and the student's own words are both searched (one batched embedding), each list cut at τ, then interleaved by rank. Fixes turn 4 ("Give me an ISRO example."), whose ISRO chunks (0.66–0.70) were pushed out by the rewrite's NCERT chunks (0.77).
- **Prompt:** a "Conversation history" section (history is context, not evidence; never cite earlier turns' IDs; acknowledge topic switches; Challenge state) and a named-example rule (name a rocket/mission/organisation's example only if the evidence describes it).
- **Tests:** 205 passed, 3 skipped; 25 in `tests/test_conversation.py`.
- **Live (`scripts/chat_demo.py`):** five runs, reports `evaluation/results/m6_chat_demo_20261207T*.json`. Verified live: rewritten follow-ups, turn 3 vacuum/thrust evidence, mode differences, and with the final retrieval code turn 4 ISRO evidence cited. Not verified: a full run answered end to end with the final code. The last run got 503 on 20 of 21 generation requests plus one 429, which was provider availability (details in the roadmap, M6).

---

## 4. Pending tasks

### Close M6
- Owner review of the M6 changes, then commits on `m6/multi-turn` (not pushed).
- One more `scripts.chat_demo` run when the provider is healthy, to see all seven turns answered with the final code.
- Known limitations to decide on or record:
  - A failed reply is left out of history, so a follow-up sent after a failure (without retrying it) has no context.
  - The row lock and a pooled DB connection (pool 5 + overflow 5) are held for the whole model call (up to the 90 s deadline), which limits concurrent turns to about 10 per process.
  - The 429's quota IDs are not stored in diagnostics, so a per-minute limit vs. another quota can't be told apart afterwards; an attempt with no response is logged as `no_response`, not as timeout vs. connection error.
  - The rewrite call's attempts are recorded in `diagnostics.rewrite`, not in `diagnostics.attempts`.
  - The named-example rule is a prompt rule only; the server checks citation IDs, not whether the evidence supports each claim.
  - `session_closed` (409) has no test, and no endpoint closes a session yet.
  - `scripts.chat_demo` leaves its live sessions ("M6 demo: …") in the development database.
- Re-test `gemini-3.8-flash` later with `scripts.diagnose_gemini`.

### Later milestones
- **M7 — React + TypeScript frontend** following `docs/assessment/03_Frontend_Reference.png`. The Level 2 panel shows "not enabled".
- **M8 — Evaluation:** 9 Level 1 scenarios, direct-LLM vs RAG comparison, P50/P95 latency, token counts, failure paths.
- **M9 — Submission:** README, `docs/API_DOCUMENTATION.md`, GCP migration plan with costs, demo script, AI usage declaration.
- **Level 2** only after the Level 1 checklist passes.

---

## 5. Important decisions (and why)

| # | Decision | Reason |
|---|---|---|
| D1 | Use the **current 2026 NCERT edition**. The assessment's "Motion" maps to Ch 4 and "Force and Laws of Motion" to Ch 6. | NCERT renamed and renumbered the chapters. The mapping is recorded in the manifest and in `curriculum_topic`. |
| D2 | Raw textbook and web files are **never committed** (`data/raw/` is git-ignored). Only URLs, hashes and metadata are committed. | NCERT is "© 2026, all rights reserved". |
| D3 | **Dates are recorded only as each source states them**, with a `date_basis` field: `imprint_page`, `stated_on_page`, `page_metadata` or `not_stated`. HTTP `Last-Modified` is stored separately and never used as a publication date. | The brief forbids fabricated dates. Four ISRO pages show no date, so they are recorded as "not stated". |
| D4 | Embeddings: `gemini-embedding-2`, 768 dimensions, with text prefixes (`title: … \| text: …` for documents, `task: search result \| query: …` for queries). | This model rejects `task_type`. 768 dimensions keeps the HNSW index small. |
| D5 | **One `types.Content` per text** when batching embeddings, with a hard check that the count matches. | Verified on 2026-12-07: a list of plain strings returns **one aggregated vector**, which would silently corrupt the index. |
| D6 | On-disk embedding cache at `data/processed/embedding_cache.jsonl`, keyed by model, dimension and exact text. | Retrieval experiments and re-ingestion don't pay for the same embedding twice. |
| D7 | Chunking is section-aware: about 400 estimated tokens, about 60 tokens of sentence overlap, never crossing a section, never splitting a unit (activity, example, table, box). Sections under 100 tokens merge forward. IDs follow `{source}-s{section}-{seq:03d}`. | Exact section citations, whole definitions and examples, and idempotent re-ingestion. 400/60 confirmed by the chunk-size sweep (see D13). |
| D8 | PDF layout rules come from inspecting the actual NCERT files: fonts, sizes and header/footer bands. Side boxes become `[Note] …` units; tables come from PyMuPDF's table finder. Scrambled typeset equations are replaced by `[Equation … shown in the textbook, p. N]`. | Honest placeholders rather than garbage text. Known limitation: some worked calculations still extract as partly garbled number runs. |
| D9 | Downloads verify TLS against the **operating system's trust store** (`ssl.create_default_context()`), never with verification disabled. | httpx's default certifi bundle can't build `ncert.nic.in`'s certificate chain on Windows. Separately, this machine's curl (Schannel) fails on isro.gov.in and nasa.gov. |
| D10 | Imported dataset sessions are read-only. Live sessions are new rows (`{student}_L{timestamp}{hex}`) and inherit nothing. | Session isolation; historical tutor turns are not verified answers. |
| D11 | Self-reported confidence is never treated as correctness, and no labels are invented. | Required by the brief and by the dataset's own description. |
| D13 | Keep 400-token chunks. | In the 2026-12-07 sweep, 300/400/500 all reach recall@5 = 1.0. 400 has hit@1 = 1.0 and the widest score gap (0.118) between answerable and off-topic probes. |
| D14 | Evidence threshold τ = 0.67 on the best chunk's cosine similarity (`RETRIEVAL_MIN_SCORE`). Below it, M5 answers `insufficient_evidence`. | Midpoint between off-topic (max 0.612, Ohm's law) and answerable (min 0.730) probes. It must be re-derived if the embedding model, prefixes or chunking change. |
| D15 | Every mode searches all curated categories (NCERT, NASA, ISRO), with NCERT marked primary in the prompt. | The architecture first limited Learn/Challenge to NCERT, but the NASA/ISRO pages are on-syllabus and the rocket demo needs them in Learn mode. |
| D16 | Each chunk must score ≥ τ to become evidence (not only the best one). | In the M4 probes all 85 relevant top-5 chunks scored ≥ 0.67, and only 1 irrelevant chunk scored below. |
| D17 | (Revised 2026-12-07) Retries use the SDK's `HttpRetryOptions`: `GEMINI_MAX_ATTEMPTS` (default 3) for 502/503/504, timeouts and connection errors, with exponential backoff and jitter. A 429 is waited once only for a short `RetryInfo` delay and a non-daily quota. 400/401/403/404 are never retried. Only generation is retried, never the whole RAG pipeline. Every attempt is traced through the httpx client. `GEMINI_TIMEOUT_S` (default 20, per attempt) is at least 10. | Measured: Flash-Lite also gets transient 503s, and one SDK retry recovered a live `ask` run. Retries are bounded and visible per attempt in diagnostics. The server rejects deadlines under 10 s. |
| D20 | `GEMINI_MODEL=gemini-3.5-flash-lite` serves answers. `gemini-3.8-flash` is only a diagnostic candidate and is never used as a fallback. An optional `GEMINI_FALLBACK_MODEL` is off by default. | Only Flash-Lite has recorded successful live runs. A failing model must not be relied on silently. |
| D18 | The model's output schema uses only required plain fields; an empty string means "none". | This is the simplest structured-output subset. Pydantic converts empty strings back to `None`. |
| D19 | The server, not the model, enforces grounding: no evidence ≥ τ means `answered` becomes `insufficient_evidence`, and citations and inline `[E#]` markers in every displayed field are checked against this request's evidence map. | "Never fabricate citations". A real run showed the model citing an ID in the real-world-connection field only. |
| D21 | Embedding calls: the embedder's loop is the only retry layer (the SDK adds none, verified), classified like generation errors; a per-process circuit breaker; one `TUTOR_REQUEST_DEADLINE_S` budget (90 s) for each answer. | Removes the unbounded ~4-minute embedding worst case; a down API fails fast with a clear category. Model and vectors unchanged. |
| D22 | Multi-provider generation failover (Groq / GPT-OSS) deferred by the owner (2026-12-07). | Keep the Gemini-only architecture for now; the review is in the session record. |
| D23 | M6 idempotency: student message committed first, row locked for the turn, final replies replayed, failed replies updated in place. | A failure never loses input, a resend never duplicates, two concurrent requests never generate twice. |
| D24 | M6 retrieval searches the rewrite and the student's own words and interleaves them by rank (each cut at τ). | Measured live: a score-ranked merge let the rewrite's topic push out what the message names (ISRO). τ, model and vectors unchanged. |
| D25 | Failed replies are excluded from history. | A retry never sees its own failed attempt; the cost is lost context for a follow-up after a failure. |
| D12 | Provider errors return HTTP 200 with `status="provider_error"` and a retry option, distinct from `insufficient_evidence` (planned for M5/M6). | The brief asks for these to be distinguished. |

**Operational notes:**
- Gemini returned a transient **503 "high demand"** on generation during the key check, and **429 rate limits** on embeddings during the first ingest. The embedder retries 4 times with backoff; re-running `scripts/ingest.py` completes the missing sources. M5 must handle both cases.
- `uv add` once failed with "user-mapped section open" on `uv.lock`, probably a OneDrive sync lock. Re-running it worked.

---

## 6. File locations

```
biki Academic AI/
├── project_context.md                 ← this file
├── README.md                          setup, commands, API reference (updated through M4)
├── docker-compose.yml                 postgres + pgvector (project "biki-academic-ai", 127.0.0.1:5433)
├── .env / .env.example                POSTGRES_* (root .env is git-ignored)
├── data/
│   ├── reference/02_Student_Interactions.json   supplied dataset (never modified; sha256 9723…69d3)
│   ├── raw/sources/                   downloaded PDFs/HTML + acquisition.json   (git-ignored)
│   └── processed/                     chunks.jsonl (dry run), embedding_cache.jsonl (git-ignored)
├── docs/
│   ├── assessment/01_BIKI_AI_ML_Technical_Assessment.pdf, 03_Frontend_Reference.png
│   ├── ASSESSMENT_ANALYSIS.md, TECHNICAL_ARCHITECTURE.md, IMPLEMENTATION_ROADMAP.md
│   ├── SOURCE_INVENTORY.md            generated by scripts/write_source_inventory.py
│   ├── RETRIEVAL_EVALUATION.md        M4 probes, chunk-size sweep, τ
│   ├── API_DOCUMENTATION.md           EMPTY: M9
│   └── architect-review/              reviewer's log (MILESTONE_REVIEWS.md still says M2 "rejected"; stale)
└── backend/
    ├── .env (git-ignored: GEMINI_API_KEY), .env.example, pyproject.toml, uv.lock, alembic.ini
    ├── alembic/versions/0001_initial_schema.py, 0002_source_metadata.py
    ├── app/
    │   ├── main.py                    app factory, request-ID middleware, routers
    │   ├── api/                       health.py, students.py, sessions.py, errors.py
    │   ├── core/                      config.py, constants.py (768), errors.py, logging.py
    │   ├── database/session.py
    │   ├── models/                    assessment.py, conversation.py, knowledge.py, base.py
    │   ├── schemas/                   health.py, sessions.py, student_interaction.py
    │   ├── services/session_service.py   ownership checks, live sessions, timelines, get_writable_session
    │   ├── services/gemini_client.py, prompt_builder.py, response_validator.py, citation_validator.py, tutor_service.py
    │   ├── schemas/tutor.py           model output schema, TutorAnswer, diagnostics
    │   ├── ingestion/
    │   │   ├── sources_manifest.yaml  the 12 curated sources (committed provenance)
    │   │   ├── manifest.py, acquire.py, pdf_parser.py, html_parser.py, cleaner.py, units.py
    │   │   ├── chunker.py, embedder.py, db_loader.py, pipeline.py
    │   │   └── student_dataset_loader.py, student_dataset_importer.py
    │   ├── retrieval/retriever.py     pgvector search with citation fields (M5 applies τ and mode filters)
    │   └── prompts/                   base_system.md, mode_learn/challenge/research.md, format_repair.md
    ├── scripts/
    │   ├── check_gemini.py, validate_student_dataset.py, import_student_dataset.py
    │   └── acquire_sources.py, ingest.py, validate_retrieval.py, write_source_inventory.py
    ├── evaluation/                    retrieval_probes.yaml, results/ (JSON reports); M8 benchmark later
    └── tests/                         conftest.py (isolated <db>_test database), fakes.py (fake Gemini client),
                                       health, config, migrations, gemini check, student dataset, import,
                                       sessions API, ingestion, knowledge store
```

## 7. Commands (from `backend/`, with Docker running)

```bash
uv sync
uv run alembic upgrade head                        # -> 0002_source_metadata
uv run python -m scripts.validate_student_dataset
uv run python -m scripts.import_student_dataset
uv run python -m scripts.check_gemini              # needs GEMINI_API_KEY in backend/.env
uv run python -m scripts.acquire_sources           # downloads the 12 manifest sources
uv run python -m scripts.ingest --dry-run          # parse + chunk only -> data/processed/chunks.jsonl
uv run python -m scripts.ingest                    # embed + load (re-run if a 429 interrupts)
uv run python -m scripts.validate_retrieval        # recall@5 / tau on the probes (--sweep 300 400 500)
uv run python -m scripts.write_source_inventory    # regenerate docs/SOURCE_INVENTORY.md
uv run python -m scripts.ask "question" --mode learn   # one grounded answer (real Gemini)
uv run python -m scripts.chat_demo --pause-s 3     # M6 rocket chain + three modes (real Gemini, creates live sessions)
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000   # Swagger at /docs
uv run pytest -q && uv run ruff check .
```

## 8. Git state at this snapshot

- `master`: M1–M5, latest `ded939f` (M5 fast-forwarded). Not pushed.
- `m6/multi-turn`: current branch, M6 in `88f74ee` (code + tests), `4544a71` (demo + reports) and the following docs commit. Not merged, not pushed.
- `m3/student-dataset`, `m4/academic-ingestion`, `m5/rag-gemini`: merged; can be deleted.
- The dev database is at `0002_source_metadata` with 118 chunks (M6 adds no migration). It also holds the live sessions created by `scripts.chat_demo`.
