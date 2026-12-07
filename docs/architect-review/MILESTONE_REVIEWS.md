# Milestone Reviews (Architect Log)

Evidence statuses: VERIFIED · IMPLEMENTED — UNVERIFIED · PARTIAL · MISSING · BLOCKED · NOT APPLICABLE.
Reviews are based on the repository state observed on the stated date, not on claims.

## Progress record (updated 2026-12-07, end of M5)

Updated by the implementer from the repository state; M2 (re-submission) to M5 have no separate
architect review entries below. The original M2 rejection is kept as history.

| Item | State |
|---|---|
| Completed | M1; M2 (re-submitted: scaffold, migrations, health endpoints, tests, `7dde7e4`..`b0df92c`); M3 (`a165188`..`3d27696`); M4 (`166cc2e`..`8d21be7`); M5 on branch `m5/rag-gemini` |
| `master` | `8d21be7` (M4), 28 commits, not pushed |
| `m5/rag-gemini` | 4 M5 commits + reliability remediation `c702460` + embedding reliability / M5 close; not merged |
| Next milestone | M6 — multi-turn engine and modes (after the owner approves merging M5) |
| Tests | 180 passed, 3 skipped (opt-in live suite). The live suite passed on `gemini-3.5-flash-lite` (structured generation and a grounded RAG answer) |
| Open, non-blocking | `gemini-3.8-flash` unverified (503/504 live); embedding remains a single point of failure (breaker + deadline only make failures fast and explicit) |

## M5 — RAG + Gemini — CLOSED (implementer record, 2026-12-07)

| Roadmap completion condition | Status | Evidence |
|---|---|---|
| Startup `models.get` confirms model IDs; actual IDs in diagnostics | VERIFIED | `GET /health/models`; diagnostics `model_requested` / `model_used` (from the request URL) |
| Single-turn grounded answer with citations that resolve to real chunks | VERIFIED (live) | `tests/live` RAG test and `scripts.ask` on `gemini-3.5-flash-lite`; citation chunk IDs found in `knowledge_chunks` |
| Failure paths: timeout, one repair then `invalid_output`, unknown citation stripped, no evidence above tau, injected instruction ignored | VERIFIED (mocked) | `tests/test_tutor.py`, `tests/test_gemini_reliability.py` |
| Bounded retries, deadline, embedding breaker | VERIFIED (mocked) | `tests/test_embedding_reliability.py`; SDK request counts checked over a scripted transport |
| `gemini-3.8-flash` | NOT VERIFIED | 503 then 504 on every live request (`evaluation/results/gemini_diagnostics_*.json`); kept as diagnostic candidate only |

## M1 — Assessment & architecture — APPROVED WITH CAVEATS

- VERIFIED: committed `ASSESSMENT_ANALYSIS.md` (15 KB), `TECHNICAL_ARCHITECTURE.md` (21 KB), `IMPLEMENTATION_ROADMAP.md` (7.5 KB). The three assessment resources are present (JSON 28,004 B; PDF 97,300 B; PNG 139,767 B) under the paths in the project brief.
- **Finding M1-1 (documentation gap):** these files are committed but **0 bytes**: `docs/SOURCE_INVENTORY.md`, `docs/API_DOCUMENTATION.md`, and all five files in `docs/architect-review/` (until this review populated four of them). Handoff text listed them as created; they were empty placeholders. SOURCE_INVENTORY and API_DOCUMENTATION remain empty (owned by M4 and M9 respectively).
- Roadmap lists "6 tables + HNSW index" for M2; the architecture doc §7 is the authority for the schema.

## M2 — Backend foundation — REJECTED (2026-12-07)

### Evidence

| Completion condition | Status | Evidence |
|---|---|---|
| Docker PostgreSQL startup | **VERIFIED** | Container `biki-academic-ai-postgres-1`, image `pgvector/pgvector:pg16`, `Up (healthy)`, bound to `127.0.0.1:5433`. Postgres 16.16. Separate Compose project; volume `biki-academic-ai_biki_postgres_data`. |
| PostgreSQL connection | **VERIFIED** (via `docker exec psql` as `biki_user` to `biki_academic_ai`). Connection from Python/SQLAlchemy: **MISSING**. |
| pgvector extension | **PARTIAL** | `vector 0.8.7` is installed in the DB, but no migration exists, so it was created by hand and is not reproducible from the repo. |
| FastAPI startup | **MISSING** | `backend/` contains only empty folders (`alembic`, `app/{api,core,database,ingestion,models,prompts,retrieval,schemas,services}`, `evaluation`, `scripts`, `tests`) and a 0-byte `.env.example`. No `.py`, `pyproject.toml`, or lockfile. |
| `GET /health`, `GET /health/ready` | **MISSING** | No application code. |
| Alembic migrations | **MISSING** | `backend/alembic/` is empty; DB has zero tables (`\dt` → none). |
| Pydantic schemas / SQLAlchemy session | **MISSING** | — |
| Automated tests | **MISSING** | `backend/tests/` empty. |
| Secure environment configuration | **PARTIAL** | Root `.env` exists with `POSTGRES_DB/USER/PASSWORD`, is git-ignored, and is not in `git status`. `backend/.env.example` is empty, so a clean clone cannot be configured. `README.md` is empty. |
| Separate Docker project; gateway untouched | **VERIFIED** | `self-healing-llm-gateway` containers/volumes not modified by BIKI. (Observation only: `llm-gateway` is crash-looping, `Restarting (1)`; unrelated to BIKI, not touched.) |

### Compose review (`docker-compose.yml`, untracked)
- Good: pinned major image, localhost-only binding, named volume, healthcheck, `name: biki-academic-ai`.
- Issue C-1: healthcheck hardcodes `biki_user` / `biki_academic_ai` while the rest is `${...}`-driven. Use `$$POSTGRES_USER` / `$$POSTGRES_DB`.
- Issue C-2: service is named `postgres`; roadmap/commands say `db`. Pick one and align the docs.
- Issue C-3: no `.env.example` at the root nor in `backend/` documenting variables; Compose reads the root `.env`.
- Issue C-4: pgvector extension is not auto-created (no init script/migration).

### Verdict
**M2 is not complete.** Only the infrastructure half (Docker Postgres + pgvector) is verified. The entire Python backend, migrations, health endpoints and tests are absent. Do not commit `docker-compose.yml`/`README.md` as "M2 complete".

### Required to close M2
1. `backend/pyproject.toml` (uv): fastapi, uvicorn, pydantic v2, pydantic-settings, sqlalchemy 2, psycopg 3, alembic, pgvector, pytest, httpx, ruff. Note: the system Python is 3.14.4; confirm all pinned wheels support it, or pin 3.12/3.13 via uv.
2. `app/core/config.py` (Pydantic Settings; DB URL; model IDs env-configurable; no secrets logged), `core/logging.py`, `database/session.py`, `main.py`.
3. Models and an Alembic initial migration per architecture §7: `CREATE EXTENSION IF NOT EXISTS vector`, the Level 1 tables, HNSW index on the 768-dim embedding column; `downgrade base` must work. Level 2 tables are not created in Level 1.
4. `GET /health` (liveness, no DB), `GET /health/ready` (DB `SELECT 1`, pgvector version, current Alembic revision; 503 on failure).
5. Tests against the real DB: health, ready, ready-with-DB-down returns 503, migration upgrade/downgrade round-trip, config validation.
6. Fill `backend/.env.example`, `README.md` (setup, run, test), fix C-1..C-4.
7. Run and show the output: `docker compose up -d`, `alembic upgrade head`, `alembic downgrade base`, `alembic upgrade head`, `pytest`, `uvicorn` + `curl` on both endpoints.
8. Commit in logical commits; verify `git status` clean and `.env` not tracked.

### Re-review checklist (architect)
- [ ] `git status` clean, `.env` untracked, no secrets in diff
- [ ] `docker compose config` valid; gateway project untouched
- [ ] `alembic upgrade head` / `downgrade base` / `upgrade head` on a fresh volume
- [ ] `\dx` shows vector; `\dt` shows expected tables; HNSW index present
- [ ] pytest green (I run it myself), including DB-down path
- [ ] `/health` and `/health/ready` responses captured
- [ ] Model IDs read from environment, not hardcoded

## M6–M9
Not started. Dependencies in `ARCHITECTURE_REVIEW.md`; scope in `docs/IMPLEMENTATION_ROADMAP.md`.
