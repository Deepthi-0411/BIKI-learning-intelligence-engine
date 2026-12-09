# Milestone Reviews (Architect Log)

> Raw result files from the retired Groq / Cohere period and superseded early runs were removed from `backend/evaluation/results/` on 2026-12-09 (D49). File names below that no longer exist are in Git history at commit `b4a15c1`.

Evidence statuses: VERIFIED · IMPLEMENTED — UNVERIFIED · PARTIAL · MISSING · BLOCKED · NOT APPLICABLE.
Reviews are based on the repository state observed on the stated date, not on claims.

## Progress record (updated 2026-12-07, M6 implemented, not closed)

Updated by the implementer from the repository state; M2 (re-submission) to M6 have no separate
architect review entries below. The original M2 rejection is kept as history.

| Item | State |
|---|---|
| Completed | M1; M2 (re-submitted, `7dde7e4`..`b0df92c`); M3 (`a165188`..`3d27696`); M4 (`166cc2e`..`8d21be7`); M5 (`77f24a8`..`ded939f`, fast-forwarded into `master`) |
| `master` | `ded939f` (M5 closed), not pushed |
| `m6/multi-turn` | M6: `88f74ee` (code + tests), `4544a71` (demo + reports), `f402995` (docs); not merged, not pushed |
| `migrate/cohere-groq` | Provider migration (Gemini → Groq + Cohere) on top of `f402995`; uncommitted, awaiting owner review |
| Tests | 223 passed, 3 skipped (opt-in live suite), on `migrate/cohere-groq` |
| Open | Provider migration verified live; open: P28 scenario-wording recall on Cohere, Groq tier 8,000 tokens/min, intermittent Groq 400; τ provisional; M6 live chain not yet answered end-to-end with the final code. Embedding remains a single point of failure (now Cohere) |

## Provider migration (Gemini → Groq + Cohere) — VERIFIED LIVE WITH OPEN ISSUES (implementer record, 2026-12-07)

| Brief requirement | Status | Evidence |
|---|---|---|
| Cohere `embed-v5.0-fast`, 768 dims, `search_document` / `search_query` | VERIFIED (live) | `provider_check_20261207T190137Z` (model supports embed, 768-dim vectors for both input types); mocked request-body tests |
| Groq `openai/gpt-oss-120b`, structured output, tutor schema kept | VERIFIED (live, fixed evidence) | `evaluation/results/groq_live_check_20261207T184932Z.json`: three modes schema-valid, citations resolve to stored chunks, Challenge withholds; rewrite live. Mocked: `tests/test_groq_client.py`, `tests/test_tutor.py` |
| Citation validation preserved on the new model | VERIFIED (mocked), found live | GPT-OSS writes `【E1】` / `[[E1]]`; normalised before the check (`test_gpt_oss_citation_marker_variants_are_normalised_and_checked`) |
| Re-embed all 118 chunks, no chunk changed, Gemini vectors kept until validation | VERIFIED (live) | `reembed_20261207T190159Z`: 118/118, 768 dims, hashes match, 118 Gemini vectors kept; full-row digest of `knowledge_chunks` identical before and after |
| Safe, reversible schema change | VERIFIED (test DB) | `0003_chunk_embeddings` upgrade → downgrade → upgrade in `tests/test_migrations.py`; models match migrations |
| Retries, 429 / retry-after, timeouts, deadline, `provider_error` format | VERIFIED (mocked) | `tests/test_groq_client.py`, `tests/test_embedding_reliability.py`, `tests/test_tutor.py` |
| M6 behaviour (rewrite, dual query, interleave, history, idempotency) | VERIFIED (mocked model, real DB) | `tests/test_conversation.py` unchanged in substance, run on the new clients |
| τ re-evaluated; retrieval compared with Gemini | VERIFIED, with a regression | Baseline probes: recall@5 1.000 (= Gemini), hit@1 0.920 (1.000). τ = 0.30; groups not separable. P28 ("bus stops suddenly") missed on Cohere, answered on Gemini |
| Live M6 chain with retrieval, end to end | VERIFIED (live) | `m6_chat_demo_20261207T191311Z`: 4/4 chain turns answered, rewrites, NASA vacuum evidence, ISRO evidence cited. Three modes on P13 (`cohere_groq_modes_20261207T191537Z`): Challenge withholds, Research answers; Learn hit an intermittent Groq 400 (re-run answered). `tests/live`: 3 passed |
| Live 429 handling | VERIFIED (live) | 429 `tokens` with `retry-after` 19–22 s and the `x-ratelimit-*` headers recorded; failed at once as `rate_limited` (`groq_live_check_20261207T184634Z.json`) |

## M6 — Multi-turn engine & modes — IMPLEMENTED, NOT CLOSED (implementer record, 2026-12-07)

| Roadmap completion condition | Status | Evidence |
|---|---|---|
| Rocket chain retrieves the right evidence at each turn (logs + real-model run) | PARTIAL | Turn 3 NASA vacuum/thrust evidence live (`m6_chat_demo_20261207T131204Z`, `…131613Z`); turn 4 ISRO evidence retrieved and cited live with the final interleaved retrieval (`…131613Z`). No run with the final code answered all four turns: provider 503s (`…131613Z` turn 2; `…142011Z` all turns) |
| Three modes differ on the same question | VERIFIED (live, before the last prompt rule) | `…131204Z`: Challenge `awaiting_student_attempt=true` with a guiding question; Learn and Research answered. Mocked: mode instructions and Challenge carry-over in `tests/test_conversation.py` |
| Isolation across two live sessions of one student and across students | VERIFIED (mocked model, real DB) | `test_sessions_and_students_never_share_history`, `test_access_rules` |
| Retry with the same `client_message_id` does not duplicate | VERIFIED (mocked model, real DB) | replay, key conflict, retry-in-place, concurrent-request tests |
| Named-example grounding rule ("no ISRO evidence → say so") | IMPLEMENTED — UNVERIFIED | Prompt rule in `base_system.md`; not enforced by the server; no live run without ISRO evidence since it was added |
| Generation failures in the last runs | Provider availability | Structured 503 UNAVAILABLE in 0.4–1.6 s for prompts that succeeded in earlier runs; 1 × 429 `rate_limited` (RetryInfo 19 s); attempts bounded at 3 |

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

## M7–M9
Not started. Dependencies in `ARCHITECTURE_REVIEW.md`; scope in `docs/IMPLEMENTATION_ROADMAP.md`.
