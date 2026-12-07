# B.I.K.I. Academic AI — Project Context

Snapshot taken **2026-12-07**, partway through Milestone 4. It is a handover summary for whoever picks the work up next, human or AI. The authoritative design is in `docs/TECHNICAL_ARCHITECTURE.md`; this file is a map, not a replacement.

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
| Generation model | `gemini-3.8-flash` (env `GEMINI_GENERATION_MODEL`) |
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

### M4 — Academic ingestion 🟡 in progress (branch `m4/academic-ingestion`, **uncommitted**)

**Done and verified:**
- **Gemini key:** confirmed working. Both model IDs exist, and embeddings return 768-dimensional unit vectors.
- **Sources pinned and downloaded:** 12 sources in `data/raw/sources/` (git-ignored). Their SHA-256 hashes and access dates are in `data/raw/sources/acquisition.json`.
  - **NCERT (2):** *Exploration: Textbook of Science for Grade 9*, First Edition April 2026, ISBN 978-93-5729-567-3. Ch 4 "Describing Motion Around Us" (`iesc104.pdf`, pp. 48–71) and Ch 6 "How Forces Affect Motion" (`iesc106.pdf`, pp. 94–115).
  - **NASA (5):** Glenn pages "Newton's Laws of Motion", "What is Thrust?", "Rocket Thrust" and "Rocket Thrust Equation"; nasa.gov "What Is a Rocket?".
  - **ISRO (5):** PSLV, LVM3 (`GSLVmk3_CON.html`), GSLV Mk II, Chandrayaan-3 Details, and the CE20 vacuum ignition trial (dated 2025-02-08).
- **Ingestion pipeline built:** `acquire`, then `pdf_parser` / `html_parser`, then `cleaner`, `chunker`, `embedder` and `db_loader`. Run with `scripts/ingest.py`.
- **Ingested into the dev database:** **118 chunks** (NCERT 84, NASA 17, ISRO 17). Ingestion was re-run; unchanged chunks are neither re-embedded nor rewritten.
- **Basic retriever:** `app/retrieval/retriever.py` does pgvector cosine top-K, filters by category or source, and refuses to mix embedding configurations.

**Not done yet:** see §4.

---

## 4. Pending tasks

### Finish M4
1. **Retrieval validation:** `scripts/validate_retrieval.py` plus about 20 probe queries in `backend/evaluation/`, with expected sections and unseen wording.
   - Measure recall@5 for chunk sizes {300, 400, 500}. The embedding cache makes re-runs cheap.
   - Choose the relevance threshold τ from the score distributions of relevant and off-topic queries.
2. **Ingestion tests** (offline, with a fake embedder):
   - the cleaner, the chunker (deterministic IDs, section boundaries, overlap), the manifest validation and the HTML noise rules;
   - the embedder's count check and retry logic;
   - the loader's idempotency and stale-chunk deletion;
   - the retriever's model-mismatch guard;
   - `0002` in the migration round-trip test.
3. **Fill `docs/SOURCE_INVENTORY.md`:** every source with edition, date (and how that date was established), URL, access date, SHA-256, licence note and curriculum link.
4. **Update docs:** README (acquire and ingest commands, the NCERT TLS note) and the roadmap.
5. **Lint, full test run, then commit** in logical commits on `m4/academic-ingestion` and merge into `master` when approved.

### Later milestones
- **M5 — RAG + Gemini:**
  - Gemini client with a timeout, bounded retries and an output cap; prompt templates in `backend/app/prompts/`.
  - Structured JSON output with one repair attempt; citation validation against the retrieved evidence.
  - `insufficient_evidence` handling and prompt-injection defences.
- **M6 — Multi-turn engine:**
  - History, query rewriting and the three modes.
  - `POST /sessions/{id}/messages` (409 for imported sessions via the existing `get_writable_session`).
  - `GET /sessions/{id}/diagnostics`, `GET /sources/{id}`, idempotent `client_message_id`.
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
| D7 | Chunking is section-aware: about 400 estimated tokens, about 60 tokens of sentence overlap, never crossing a section, never splitting a unit (activity, example, table, box). Sections under 100 tokens merge forward. IDs follow `{source}-s{section}-{seq:03d}`. | Exact section citations, whole definitions and examples, and idempotent re-ingestion. The 400/60 values are provisional until the retrieval probes run. |
| D8 | PDF layout rules come from inspecting the actual NCERT files: fonts, sizes and header/footer bands. Side boxes become `[Note] …` units; tables come from PyMuPDF's table finder. Scrambled typeset equations are replaced by `[Equation … shown in the textbook, p. N]`. | Honest placeholders rather than garbage text. Known limitation: some worked calculations still extract as partly garbled number runs. |
| D9 | Downloads verify TLS against the **operating system's trust store** (`ssl.create_default_context()`), never with verification disabled. | httpx's default certifi bundle can't build `ncert.nic.in`'s certificate chain on Windows. Separately, this machine's curl (Schannel) fails on isro.gov.in and nasa.gov. |
| D10 | Imported dataset sessions are read-only. Live sessions are new rows (`{student}_L{timestamp}{hex}`) and inherit nothing. | Session isolation; historical tutor turns are not verified answers. |
| D11 | Self-reported confidence is never treated as correctness, and no labels are invented. | Required by the brief and by the dataset's own description. |
| D12 | Provider errors return HTTP 200 with `status="provider_error"` and a retry option, distinct from `insufficient_evidence` (planned for M5/M6). | The brief asks for these to be distinguished. |

**Operational notes:**
- Gemini returned a transient **503 "high demand"** on generation during the key check, and **429 rate limits** on embeddings during the first ingest. The embedder retries 4 times with backoff; re-running `scripts/ingest.py` completes the missing sources. M5 must handle both cases.
- `uv add` once failed with "user-mapped section open" on `uv.lock`, probably a OneDrive sync lock. Re-running it worked.

---

## 6. File locations

```
biki Academic AI/
├── project_context.md                 ← this file
├── README.md                          setup, commands, API reference (updated through M3)
├── docker-compose.yml                 postgres + pgvector (project "biki-academic-ai", 127.0.0.1:5433)
├── .env / .env.example                POSTGRES_* (root .env is git-ignored)
├── data/
│   ├── reference/02_Student_Interactions.json   supplied dataset (never modified; sha256 9723…69d3)
│   ├── raw/sources/                   downloaded PDFs/HTML + acquisition.json   (git-ignored)
│   └── processed/                     chunks.jsonl (dry run), embedding_cache.jsonl (git-ignored)
├── docs/
│   ├── assessment/01_BIKI_AI_ML_Technical_Assessment.pdf, 03_Frontend_Reference.png
│   ├── ASSESSMENT_ANALYSIS.md, TECHNICAL_ARCHITECTURE.md, IMPLEMENTATION_ROADMAP.md
│   ├── SOURCE_INVENTORY.md            EMPTY: to fill in M4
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
    │   ├── ingestion/
    │   │   ├── sources_manifest.yaml  the 12 curated sources (committed provenance)
    │   │   ├── manifest.py, acquire.py, pdf_parser.py, html_parser.py, cleaner.py, units.py
    │   │   ├── chunker.py, embedder.py, db_loader.py, pipeline.py
    │   │   └── student_dataset_loader.py, student_dataset_importer.py
    │   ├── retrieval/retriever.py     pgvector search (M5 adds thresholds/mode filters)
    │   └── prompts/                   (empty; M5)
    ├── scripts/
    │   ├── check_gemini.py, validate_student_dataset.py, import_student_dataset.py
    │   └── acquire_sources.py, ingest.py
    ├── evaluation/                    (empty; M4 probes, M8 benchmark)
    └── tests/                         conftest.py (isolated <db>_test database), health, config, migrations,
                                       gemini check, student dataset, import, sessions API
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
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000   # Swagger at /docs
uv run pytest -q && uv run ruff check .
```

## 8. Git state at this snapshot

- `master`: M1, M2 and M3 (latest `3d27696`). Not pushed.
- `m3/student-dataset`: merged; can be deleted.
- `m4/academic-ingestion`: **current branch, all M4 work uncommitted.** The migration `0002` is already applied to the dev database. The test suite has not been re-run since the M4 changes (`tests/test_health.py` was updated to expect revision `0002_source_metadata`).
