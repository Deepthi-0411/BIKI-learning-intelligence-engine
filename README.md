# B.I.K.I. — Context-Aware Academic AI

An academic tutor for CBSE / NCERT Class 9 Science (Physics): *Motion* and *Force and Laws of Motion*. It uses retrieval-augmented generation over NCERT and curated NASA/ISRO sources, multi-turn sessions, and three learning modes (Learn, Challenge, Research).

> **Current status: Milestone 5 (grounded answers with Gemini).** What works: the PostgreSQL + pgvector database and migrations, health/readiness endpoints, validation and idempotent import of the supplied student dataset, the students/sessions API (historical timelines, new live sessions, ownership checks), ingestion of the 12 curated NCERT/NASA/ISRO sources into pgvector with Gemini embeddings, a measured retrieval layer (recall@5 = 1.0 on 25 probes, evidence threshold tau = 0.67), and single-turn grounded answers in three modes, with server-validated citations and explicit `provider_error` / `invalid_output` / `insufficient_evidence` states (CLI: `scripts.ask`), with tests.
> **Not implemented yet:** multi-turn conversation over HTTP (`POST /sessions/{id}/messages`, query rewriting, history), diagnostics and sources endpoints, and the React frontend. See [docs/IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md).

Design documents: [Assessment analysis](docs/ASSESSMENT_ANALYSIS.md) · [Technical architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Roadmap](docs/IMPLEMENTATION_ROADMAP.md) · [Source inventory](docs/SOURCE_INVENTORY.md) · [Retrieval evaluation](docs/RETRIEVAL_EVALUATION.md)

## Prerequisites

| Tool | Version used | Notes |
|---|---|---|
| Docker Desktop (with Compose v2) | Docker 29.8 | Runs PostgreSQL 16 + pgvector |
| [uv](https://docs.astral.sh/uv/) | 0.12 | Installs Python 3.14 automatically (pinned in `backend/.python-version`) |
| Git | any recent | |

Node.js is not needed until the frontend milestone.

## Setup

All commands run from the repository root unless a step says `cd backend`.

### 1. Configure environment

```bash
cp .env.example .env                  # POSTGRES_DB / POSTGRES_USER / POSTGRES_PASSWORD (docker compose + backend)
cp backend/.env.example backend/.env  # app settings; set GEMINI_API_KEY for step 6 (ingestion)
```

Edit `.env` and set your own `POSTGRES_PASSWORD` **before the first `docker compose up`**. PostgreSQL applies `POSTGRES_USER`/`POSTGRES_PASSWORD` only when it initialises an empty data volume. Editing them later does not change the database password, and connections then fail with `password authentication failed` (see Troubleshooting). Both `.env` files are git-ignored. Never commit them.

The backend reads the root `.env` first, then `backend/.env` (later wins). Real environment variables override both. Set either `DATABASE_URL` or the `POSTGRES_*` variables. If neither is set, the app refuses to start and names the missing variables.

### 2. Start PostgreSQL + pgvector

```bash
docker compose up -d
docker compose ps        # service "postgres" should be "Up (healthy)"
```

The Compose project is `biki-academic-ai`. The single service is **`postgres`**, image `pgvector/pgvector:pg16`, bound to `127.0.0.1:5433` only, with data in the named volume `biki-academic-ai_biki_postgres_data`.

The project name is fixed in `docker-compose.yml`. Running `docker compose` from a *second* checkout of this repository therefore manages the **same** container and volume, and `up` would recreate the container with that checkout's `.env`. With two checkouts, run Compose from one of them only, and give the other checkout's `.env` the same Postgres credentials.

### 3. Install Python dependencies

```bash
cd backend
uv sync                  # creates backend/.venv from uv.lock (runtime + dev groups)
```

### 4. Apply database migrations

```bash
cd backend
uv run alembic upgrade head      # creates the vector extension, all Level 1 tables and the HNSW index
uv run alembic current           # -> 0002_source_metadata (head)
```

The migration owns the `vector` extension, so you never need to run `CREATE EXTENSION` by hand. `uv run alembic downgrade base` removes everything, including the extension.

### 5. Validate and import the student dataset

```bash
cd backend
uv run python -m scripts.validate_student_dataset   # read-only; expects 5 students / 10 sessions / 50 interactions
uv run python -m scripts.import_student_dataset     # idempotent; a second run reports every row "unchanged"
```

The validator never touches the database or the file. Exit codes: `0` valid, `1` rule violations (counts, duplicates, turn order, chronology), `2` file missing / not JSON / schema mismatch. Both accept `--path`.

The importer validates first and writes nothing if validation fails. It fills `students`, `sessions` (`origin='imported'`, `status='read_only'`) and `assessment_interactions` (all original fields verbatim, plus dataset version and file SHA-256) in one transaction. If the database already holds *different* values for a dataset row, it aborts and rolls back rather than overwrite the original data (exit `1`). Exit `3` means the database is unreachable or not migrated. The records are never embedded into the knowledge base and never copied into `messages`.

### 6. Ingest the academic sources (needs `GEMINI_API_KEY`)

```bash
cd backend
uv run python -m scripts.acquire_sources        # downloads the 12 manifest URLs to data/raw/sources/ (git-ignored)
uv run python -m scripts.ingest --dry-run       # parse + chunk only; writes data/processed/chunks.jsonl to inspect
uv run python -m scripts.ingest                 # embed with gemini-embedding-2 (768d) and load into pgvector
uv run python -m scripts.validate_retrieval     # recall@5, hit@1, MRR@5, P@5 and tau on the probe set
uv run python -m scripts.write_source_inventory # regenerates docs/SOURCE_INVENTORY.md
```

- **Acquisition** fetches only the URLs listed in `backend/app/ingestion/sources_manifest.yaml`. It records SHA-256, size and access time in `data/raw/sources/acquisition.json`, and skips files that are already present and unchanged (`--force` re-downloads, `--only ID ...` limits). It exits `1` if any download fails. Certificates are verified against the operating-system trust store.
- **The NCERT PDFs are not redistributed:** they stay in the git-ignored `data/raw/`, and anyone setting up the project downloads them from ncert.nic.in.
- **Ingestion is idempotent.** A re-run reports every chunk `unchanged` and makes no embedding calls. Changed chunks are re-embedded and upserted, and chunks that no longer exist are deleted. Embeddings are also cached in `data/processed/embedding_cache.jsonl`. Exit codes: `0` ok, `1` a source failed (re-run to resume; HTTP 429 is retried with backoff), `2` missing key, files or acquisition.
- **`validate_retrieval --sweep 300 400 500`** re-chunks in memory and compares chunk sizes without writing to the database. `--min-recall 0.9` exits `1` below that recall. Reports go to `backend/evaluation/results/`.

### 7. Ask the tutor a question (single turn, needs `GEMINI_API_KEY` and step 6)

```bash
cd backend
uv run python -m scripts.ask "Why does a rocket move upward when it fires its engine?"
uv run python -m scripts.ask "What is inertia?" --mode challenge     # learn | challenge | research
uv run python -m scripts.ask "..." --json                            # full TutorAnswer with diagnostics
```

It prints the status, the answer, the resolved citations (source, section, page, chunk ID), the evidence kept against τ, the model version the API reports, token counts, per-stage latency and any warnings. Nothing is stored.

How an answer is produced (`backend/app/services/tutor_service.py`):
1. The question is embedded and the top 5 chunks are retrieved. Only chunks scoring at least τ become evidence `E1..E5`.
2. Gemini returns JSON that must match the schema in `app/schemas/tutor.py`. Malformed output gets exactly one repair call.
3. The server checks every `[E#]` citation against this request's evidence, and removes any it can't resolve.

Possible statuses:
- `answered`
- `clarification_needed`
- `out_of_scope`
- `insufficient_evidence`: with no evidence above τ the server never shows an `answered` reply, even if the model writes one.
- `provider_error`: the generation call failed after its bounded retries (timeout, 502/503/504), was rate limited or out of quota (429), was rejected (invalid key, unknown model, malformed request), returned an empty or blocked reply, or the embedding failed. A fixed "try again" message is shown, never model text. `diagnostics.error_category` says which.
- `invalid_output`: the output was still invalid after the repair.

**Model and retries.** Answers come from `GEMINI_MODEL` (default `gemini-3.5-flash-lite`). `GEMINI_CANDIDATE_MODEL` (default `gemini-3.8-flash`) is only exercised by the diagnostic tools below and is **unverified**: on 2026-12-07 every request to it returned 503 UNAVAILABLE or 504 DEADLINE_EXCEEDED. Retries use the SDK's `HttpRetryOptions`: 502/503/504, timeouts and connection errors get up to `GEMINI_MAX_ATTEMPTS` attempts with exponential backoff and jitter. A 429 is waited once only when the API's `RetryInfo` asks for at most `GEMINI_RATE_LIMIT_MAX_WAIT_S` seconds and the quota is not a daily one. Invalid keys, unknown model IDs and malformed requests are never retried. Only the generation call is retried; retrieval runs once. An optional `GEMINI_FALLBACK_MODEL` (off by default) is tried once after a timeout/unavailable failure. Diagnostics then show `model_requested` and `model_used` separately, with `fallback_used`.

**Embedding and the request deadline.** The query embedding still uses `gemini-embedding-2` at 768 dimensions; nothing is re-embedded. The SDK sends exactly one request per embedding call (verified), so the embedder's own loop is the only retry layer: up to `GEMINI_EMBEDDING_MAX_ATTEMPTS` attempts for timeouts, connection errors, 5xx and per-minute 429s, waiting 2, 4 and 8 s. A daily quota, an invalid key, an unknown model or a malformed request fails at once. After `EMBEDDING_BREAKER_FAILURE_THRESHOLD` consecutive failed calls, a circuit breaker refuses embedding calls without sending anything for `EMBEDDING_BREAKER_RESET_S` seconds, then lets one trial call through. One budget, `TUTOR_REQUEST_DEADLINE_S` (default 90 s), covers embedding, generation and the repair: each call cuts its attempt timeout and attempt count to fit what is left, no attempt starts with under 10 s left (the API's minimum), and the repair is skipped when there is no time for it.

Each answer's diagnostics report the model ID actually sent (read from the request URL), HTTP status, attempts and retries with a per-attempt log, error category, which stage failed (`embedding` or `generation`), the embedding's cache hit, attempts and breaker state, the deadline, response ID, token usage, the `Server-Timing` header and per-stage latency.

### 8. Run the API

```bash
cd backend
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs (OpenAPI / Swagger UI) are at http://127.0.0.1:8000/docs. Logs are JSON lines on stdout.

### 9. Run the tests

```bash
cd backend
uv run pytest -v
uv run ruff check .
```

The tests need the Docker database running. They use a separate database, `<POSTGRES_DB>_test`, which they create automatically, so the development database is never modified. The migration tests run downgrade/upgrade only against the `_test` database. A guard refuses any other database.

### 10. (Optional) Check the Gemini connection

With `GEMINI_API_KEY` in `backend/.env`, run:

```bash
cd backend
uv run python -m scripts.check_gemini
```

The script confirms the configured models exist (`models.get`), makes one embedding call at `EMBEDDING_DIMENSIONS` and prints the returned length, and makes one tiny generation call. It prints model names, supported actions, latency and token counts. It never prints the key. Exit codes: `0` all checks passed, `1` a check failed (the exact error class and message are printed), `2` key or configuration missing.

### 11. (Optional) Diagnose the generation models against the real API

```bash
cd backend
uv run python -m scripts.diagnose_gemini                                     # GEMINI_MODEL and GEMINI_CANDIDATE_MODEL, all stages
uv run python -m scripts.diagnose_gemini --models gemini-3.5-flash-lite
uv run python -m scripts.diagnose_gemini --models gemini-3.8-flash --stages minimal structured
```

One request per stage (`minimal`, `structured`, `streaming` with SDK retries off; `rag` through the application pipeline), a 2 s pause between requests, the same key, SDK and endpoint for every model. It records the model ID sent, UTC time, HTTP status, error category, sanitized provider message, latency, attempts, response ID, tokens and `Server-Timing`, and writes `backend/evaluation/results/gemini_diagnostics_<UTC>.json`. The key is never printed. Exit codes: `0` all passed, `1` a stage failed, `2` no key.

### 12. (Optional) Live Gemini tests

`uv run pytest` never calls Google: generation tests run the real SDK against a scripted HTTP transport, so they are **mocked** and do not verify a model. The live suite is opt-in:

```powershell
cd backend
$env:RUN_LIVE_GEMINI = "1"; uv run pytest tests/live -v -s
$env:RUN_LIVE_GEMINI_CANDIDATE = "1"; uv run pytest tests/live -v -s      # also calls GEMINI_CANDIDATE_MODEL
```

It makes one structured generation on `GEMINI_MODEL` and one grounded RAG answer against the development database (read only), checking that every citation resolves to a stored chunk. Unset the variables afterwards (`Remove-Item Env:RUN_LIVE_GEMINI, Env:RUN_LIVE_GEMINI_CANDIDATE`).

## Health endpoints

| Endpoint | Touches DB | Healthy response | Failure |
|---|---|---|---|
| `GET /health` | No | `200 {"status":"ok","app":"biki-academic-ai","version":"0.1.0","environment":"development"}` | — (liveness only) |
| `GET /health/ready` | Yes (`SELECT 1`, pgvector version, Alembic revision) | `200 {"status":"ready","checks":{"database":"ok","pgvector":"ok","migrations":"ok"},"pgvector_version":"0.8.7","alembic_revision":"0002_source_metadata","error":null}` | `503` with `error` = `database_unavailable`, `migrations_not_applied` or `pgvector_missing`. Connection details are never included |

`GET /health/models` returns the startup `models.get` check of the configured Gemini models (`pending`, `ok`, `failed`, or `disabled` when `GEMINI_STARTUP_CHECK=false`). It runs in the background, so a slow or failing Gemini API never delays startup.

Every response carries an `X-Request-ID` header. A caller-supplied `X-Request-ID` is echoed back.

## Students and sessions API

| Endpoint | Returns |
|---|---|
| `GET /students` | The 5 synthetic students (`display_name` is `null`: the dataset has no names) |
| `GET /students/{student_id}/sessions` | Imported and live sessions, most recent activity first. Imported ones are labelled `Session 01` / `Session 02` and have `writable: false` |
| `POST /sessions` `{"student_id": "STU_003", "topic": null}` | `201` a new empty live session, ID `{student_id}_L{yyyymmddHHMMSS}{4 hex}`. It inherits no history |
| `GET /sessions/{session_id}` | Session metadata |
| `GET /sessions/{session_id}/messages` | The timeline. Each imported record becomes three items in order: `tutor_prompt` (the dataset's `question`), `student_response` (with `self_reported_confidence`), `tutor_followup` (historical, not a verified answer). Live sessions return their stored messages |

The two `GET /sessions/...` endpoints accept `?student_id=`. When given, the session must belong to that student or the response is `403 session_student_mismatch`. Timestamps are returned in UTC. The dataset's `+05:30` offset is the same instant, so the UI can show local time.

Errors share one envelope: `{"error": {"code", "message", "request_id"}}` (plus `details` for `422 validation_error`, without echoing the input). Codes: `student_not_found` / `session_not_found` (404), `session_student_mismatch` (403), `validation_error` (422). Writes to imported sessions will return `409 session_read_only` once `POST /sessions/{id}/messages` exists (M6). The check is already implemented and tested in `app/services/session_service.py`.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | — (required unless `DATABASE_URL`) | Used by docker compose and the backend |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `127.0.0.1`, `5433` | Where the backend connects |
| `DATABASE_URL` | unset | Full URL; overrides `POSTGRES_*`. `postgresql://` is upgraded to the psycopg 3 driver |
| `DB_CONNECT_TIMEOUT_S` | `3` | Bounds the connection attempt, so readiness cannot hang |
| `APP_ENV` | `development` | `development` / `test` / `production` |
| `LOG_LEVEL` | `INFO` | |
| `GEMINI_API_KEY` | unset | Needed for ingestion and retrieval (embeddings). Stored as a secret, never logged |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Generation model that serves answers. `GEMINI_GENERATION_MODEL` is accepted as the older name. Model IDs live only in configuration |
| `GEMINI_CANDIDATE_MODEL` | `gemini-3.8-flash` | Diagnostic only (`scripts.diagnose_gemini`, live tests, startup check). Never serves answers, never a fallback. Unverified. Empty disables |
| `GEMINI_FALLBACK_MODEL` | unset | Optional; tried once after a timeout/unavailable failure of `GEMINI_MODEL`. Reported as `model_used` with `fallback_used=true` |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | |
| `EMBEDDING_DIMENSIONS` | `768` | Must equal the `vector(768)` column. Any other value is rejected at startup |
| `GEMINI_TIMEOUT_S` | `20` | Per HTTP attempt; minimum 10 (the API rejects shorter deadlines) |
| `GEMINI_MAX_OUTPUT_TOKENS` | `4096` | Output cap per call (thinking tokens count against it) |
| `GEMINI_MAX_ATTEMPTS` | `3` | SDK attempts (first request included, 1–5) for 502/503/504, timeouts and connection errors |
| `GEMINI_RETRY_INITIAL_DELAY_S`, `GEMINI_RETRY_MAX_DELAY_S`, `GEMINI_RETRY_JITTER_S` | `1.0`, `8.0`, `1.0` | Backoff: `min(max, initial * 2^n) + uniform(0, jitter)` |
| `GEMINI_RATE_LIMIT_MAX_WAIT_S` | `10` | A 429 is waited once only if `RetryInfo` asks for at most this and the quota is not daily |
| `GEMINI_EMBEDDING_TIMEOUT_S` | `30` | Per embedding attempt; minimum 10 |
| `GEMINI_EMBEDDING_MAX_ATTEMPTS` | `4` | Embedding attempts per call (first included); waits from `GEMINI_EMBEDDING_RETRY_INITIAL_DELAY_S` (`2.0`) doubling to `GEMINI_EMBEDDING_RETRY_MAX_DELAY_S` (`8.0`) |
| `EMBEDDING_BREAKER_FAILURE_THRESHOLD`, `EMBEDDING_BREAKER_RESET_S` | `3`, `30` | Circuit breaker for embedding calls (per process) |
| `TUTOR_REQUEST_DEADLINE_S` | `90` | Time budget for one answer: embedding + generation + repair |
| `GEMINI_STARTUP_CHECK` | `true` | Run `models.get` for the generation, embedding and candidate models at API startup (the candidate does not affect the overall status) |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per query |
| `RETRIEVAL_MIN_SCORE` | `0.67` | Evidence threshold tau (cosine similarity of the best chunk). Derived by `scripts.validate_retrieval`; re-derive it after changing the embedding model or chunking |

## Project layout (current)

```
backend/
  app/
    api/health.py          liveness + readiness
    api/students.py        GET /students, GET /students/{id}/sessions
    api/sessions.py        POST /sessions, GET /sessions/{id}, GET /sessions/{id}/messages
    api/errors.py          error envelope handlers
    core/config.py         Pydantic Settings (secrets as SecretStr)
    core/errors.py         ApiError raised by services
    core/logging.py        JSON structured logging
    database/session.py    engine, session factory, get_db dependency
    ingestion/student_dataset_loader.py    load + whole-dataset validation rules
    ingestion/student_dataset_importer.py  idempotent, conflict-safe import
    ingestion/sources_manifest.yaml        the 12 curated sources (bibliographic data, dates, licence notes)
    ingestion/acquire.py                   manifest-only download with provenance log
    ingestion/pdf_parser.py, html_parser.py, cleaner.py   layout-aware text extraction
    ingestion/chunker.py                   section-aware chunks with deterministic IDs
    ingestion/embedder.py                  Gemini embeddings (batching, retries, disk cache)
    ingestion/db_loader.py                 idempotent upsert of sources and chunks
    retrieval/retriever.py                 pgvector cosine search with citation fields
    prompts/                               base_system + mode_learn/challenge/research + format_repair (versioned by hash)
    schemas/tutor.py                       model output JSON schema, TutorAnswer, diagnostics
    services/gemini_client.py              JSON generation: timeout, bounded retries, error kinds, models.get check
    services/prompt_builder.py             escaped evidence blocks, E-map, prompt version
    services/response_validator.py         JSON -> TutorLLMOutput
    services/citation_validator.py         server-side citation checks
    services/tutor_service.py              retrieve -> tau gate -> generate -> repair -> validate
    models/                SQLAlchemy 2 models for the Level 1 tables
    schemas/               health, student_interaction (dataset), sessions (API) models
    services/session_service.py  ownership checks, live session creation, timelines
    main.py                app factory (create_app) + request-ID middleware
  alembic/versions/        0001_initial_schema, 0002_source_metadata
  evaluation/              retrieval_probes.yaml, results/ (retrieval reports)
  scripts/                 check_gemini, validate/import_student_dataset, acquire_sources, ingest,
                           validate_retrieval, write_source_inventory, ask
  tests/                   config, health, migration, dataset, import, sessions-API, ingestion and
                           knowledge-store and tutor tests (real Postgres, isolated _test DB; Gemini faked)
data/reference/02_Student_Interactions.json   supplied dataset (unmodified)
data/raw/, data/processed/                    downloaded sources, chunks, embedding cache (git-ignored)
docs/                      assessment resources and design docs
docker-compose.yml
```

## Migration notes

- The baseline migration (`0001_initial`) creates the `vector` extension itself (`CREATE EXTENSION IF NOT EXISTS vector`). Locally the Docker database user is a superuser, so no manual step is needed.
- **Managed PostgreSQL (e.g. Cloud SQL for PostgreSQL):** the application role may not be allowed to create extensions. An administrator may need to enable `vector` once before running `alembic upgrade head`. The exact role and flag requirements are *to verify against current Cloud SQL docs in Milestone 9*.
- Managed services may ship an older `pgvector` than the local 0.8.x. The schema uses only `vector(n)`, `vector_cosine_ops` and HNSW, so avoid relying on 0.8-only features. The version available on Cloud SQL is *to verify in Milestone 9*.
- See [docs/TECHNICAL_ARCHITECTURE.md §13](docs/TECHNICAL_ARCHITECTURE.md) for the full GCP mapping.

## Troubleshooting

- **`Database is not configured: set DATABASE_URL, or set POSTGRES_…`**: copy `.env.example` to `.env`.
- **Tests fail with "Cannot reach PostgreSQL for tests"**: run `docker compose up -d` and wait until `docker compose ps` shows `healthy`.
- **`password authentication failed for user ...`** (from Alembic, the API or the tests): the `.env` credentials differ from the ones the volume was initialised with. Either put the original values back in `.env`, or, **if the local data is disposable**, recreate the volume with the new values: `docker compose down -v && docker compose up -d`, then `uv run alembic upgrade head`. `down -v` deletes all local database data.
- **`/health/ready` returns `migrations_not_applied`**: run `uv run alembic upgrade head` in `backend/`.
- **Port 5433 already in use**: another local Postgres is bound to it. Change the host port in `docker-compose.yml` and `POSTGRES_PORT` together.
