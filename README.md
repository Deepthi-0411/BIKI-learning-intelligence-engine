# B.I.K.I. — Context-Aware Academic AI

An academic tutor for CBSE / NCERT Class 9 Science (Physics): *Motion* and *Force and Laws of Motion*. It uses retrieval-augmented generation over NCERT and curated NASA/ISRO sources, multi-turn sessions, and three learning modes (Learn, Challenge, Research).

> **Current status: Milestone 3 (student dataset integration).** What works: the PostgreSQL + pgvector database and migrations, health/readiness endpoints, validation and idempotent import of the supplied student dataset, and the students/sessions API (historical timelines, new live sessions, ownership checks), with tests.
> **Not implemented yet:** Gemini integration, RAG retrieval, academic document ingestion, sending messages (`POST /sessions/{id}/messages`), diagnostics, sources, and the React frontend. See [docs/IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md).

Design documents: [Assessment analysis](docs/ASSESSMENT_ANALYSIS.md) · [Technical architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Roadmap](docs/IMPLEMENTATION_ROADMAP.md)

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
cp backend/.env.example backend/.env  # app settings; GEMINI_API_KEY can stay empty for now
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
uv run alembic current           # -> 0001_initial (head)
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

### 6. Run the API

```bash
cd backend
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs (OpenAPI / Swagger UI) are at http://127.0.0.1:8000/docs. Logs are JSON lines on stdout.

### 7. Run the tests

```bash
cd backend
uv run pytest -v
uv run ruff check .
```

The tests need the Docker database running. They use a separate database, `<POSTGRES_DB>_test`, which they create automatically, so the development database is never modified. The migration tests run downgrade/upgrade only against the `_test` database. A guard refuses any other database.

### 8. (Optional) Check the Gemini connection

Gemini is not used by the API yet. To prepare for Milestone 4, put `GEMINI_API_KEY` in `backend/.env` and run:

```bash
cd backend
uv run python -m scripts.check_gemini
```

The script confirms both configured models exist (`models.get`), makes one embedding call at `EMBEDDING_DIMENSIONS` and prints the returned length, and makes one tiny generation call. It prints model names, supported actions, latency and token counts. It never prints the key. Exit codes: `0` all checks passed, `1` a check failed (the exact error class and message are printed), `2` key or configuration missing.

## Health endpoints

| Endpoint | Touches DB | Healthy response | Failure |
|---|---|---|---|
| `GET /health` | No | `200 {"status":"ok","app":"biki-academic-ai","version":"0.1.0","environment":"development"}` | — (liveness only) |
| `GET /health/ready` | Yes (`SELECT 1`, pgvector version, Alembic revision) | `200 {"status":"ready","checks":{"database":"ok","pgvector":"ok","migrations":"ok"},"pgvector_version":"0.8.7","alembic_revision":"0001_initial","error":null}` | `503` with `error` = `database_unavailable`, `migrations_not_applied` or `pgvector_missing`. Connection details are never included |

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
| `GEMINI_API_KEY` | unset | Not used yet (from Milestone 4). Stored as a secret, never logged |
| `GEMINI_GENERATION_MODEL` | `gemini-3.8-flash` | Model IDs live only in configuration |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | |
| `EMBEDDING_DIMENSIONS` | `768` | Must equal the `vector(768)` column. Any other value is rejected at startup |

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
    models/                SQLAlchemy 2 models for the Level 1 tables
    schemas/               health, student_interaction (dataset), sessions (API) models
    services/session_service.py  ownership checks, live session creation, timelines
    main.py                app factory (create_app) + request-ID middleware
  alembic/versions/0001_initial_schema.py
  scripts/                 check_gemini, validate_student_dataset, import_student_dataset
  tests/                   config, health, migration, dataset, import and sessions-API tests
                           (real Postgres, isolated _test DB)
data/reference/02_Student_Interactions.json   supplied dataset (unmodified)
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
