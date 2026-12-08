# B.I.K.I. — Context-Aware Academic AI

An academic tutor for CBSE / NCERT Class 9 Science (Physics): *Motion* and *Force and Laws of Motion*. It uses retrieval-augmented generation over NCERT and curated NASA/ISRO sources, multi-turn sessions, and three learning modes (Learn, Challenge, Research).

> **Current prototype:** the Level 1 React + TypeScript frontend and FastAPI backend are present. The app includes student/session selection, Learn/Challenge/Research modes, configurable Gemini/Groq/OpenAI structured generation, Cohere embeddings, retrieved evidence, citation validation, and request diagnostics. The optional Level 2 learning-intelligence extension is not enabled.
> **Quota-conscious defaults:** tutor generation is capped at 2,048 completion tokens with low reasoning effort; query rewrite and concept expansion are capped at 512 tokens each. Retries honor provider cooldowns and `Retry-After`. These controls reduce avoidable usage but cannot guarantee an account's changing limits.

Design documents: [Assessment analysis](docs/ASSESSMENT_ANALYSIS.md) · [Technical architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Roadmap](docs/IMPLEMENTATION_ROADMAP.md) · [Source inventory](docs/SOURCE_INVENTORY.md) · [Retrieval evaluation](docs/RETRIEVAL_EVALUATION.md)

## Prerequisites

| Tool | Version used | Notes |
|---|---|---|
| Docker Desktop (with Compose v2) | Docker 29.8 | Runs PostgreSQL 16 + pgvector |
| [uv](https://docs.astral.sh/uv/) | 0.12 | Installs Python 3.14 automatically (pinned in `backend/.python-version`) |
| Git | any recent | |

Node.js is required to run the frontend.

## Setup

All commands run from the repository root unless a step says `cd backend`.

### 1. Configure environment

```bash
cp .env.example .env                  # POSTGRES_DB / POSTGRES_USER / POSTGRES_PASSWORD (docker compose + backend)
cp backend/.env.example backend/.env  # app settings; set the chosen generation key and COHERE_API_KEY
```

#### API keys

The tutor needs Cohere plus at least one generation provider. Set `LLM_PROVIDER` to the preferred model provider and keep keys in `backend/.env` only (git-ignored; never in frontend code, commits or logs):

| Variable | Used for | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | Gemini generation (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) | Google AI Studio → API keys |
| `GROQ_API_KEY` | Groq generation (`openai/gpt-oss-120b` by default), available as a primary or fallback | Groq console → API Keys (https://console.groq.com/keys) |
| `OPENAI_API_KEY` | OpenAI generation (`gpt-6-luna` by default), available as a primary or fallback | OpenAI dashboard → API keys (https://platform.openai.com/api-keys) |
| `COHERE_API_KEY` | Embeddings of the knowledge chunks (ingestion, re-embedding) and uncached questions (`embed-v5.0-fast`) | Cohere dashboard → API Keys (https://dashboard.cohere.com/api-keys). A free trial key works for development; trial keys are rate-limited and capped per month (see Cohere's rate-limit page), and must not be used in production |

The checked-in environment example selects Gemini as primary and Groq as fallback. Set `LLM_PROVIDER=gemini|groq|openai` and `GENERATION_FALLBACK_PROVIDER=gemini|groq|openai` (or leave the fallback blank). `GENERATION_PRIMARY_PROVIDER` remains supported for older `.env` files. Transient failures use bounded provider retries and fallback where appropriate. Cohere remains separate and required for retrieval because stored chunks and questions must use the same embedding model. Paste keys after `=` with no quotes or spaces. The provider check never prints a key. Without any generation key or the Cohere key, the conversation endpoint returns `503 model_not_configured`.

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
uv run alembic upgrade head      # creates the vector extension, all Level 1 tables and the HNSW indexes
uv run alembic current           # -> 0003_chunk_embeddings (head)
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

### 6. Ingest the academic sources (needs `COHERE_API_KEY`)

```bash
cd backend
uv run python -m scripts.acquire_sources        # downloads the 12 manifest URLs to data/raw/sources/ (git-ignored)
uv run python -m scripts.ingest --dry-run       # parse + chunk only; writes data/processed/chunks.jsonl to inspect
uv run python -m scripts.ingest                 # embed with Cohere embed-v5.0-fast (768d, search_document) and load into pgvector
uv run python -m scripts.validate_retrieval     # recall@5, hit@1, MRR@5, P@5 and tau on the probe set
uv run python -m scripts.write_source_inventory # regenerates docs/SOURCE_INVENTORY.md
```

- **Acquisition** fetches only the URLs listed in `backend/app/ingestion/sources_manifest.yaml`. It records SHA-256, size and access time in `data/raw/sources/acquisition.json`, and skips files that are already present and unchanged (`--force` re-downloads, `--only ID ...` limits). It exits `1` if any download fails. Certificates are verified against the operating-system trust store.
- **The NCERT PDFs are not redistributed:** they stay in the git-ignored `data/raw/`, and anyone setting up the project downloads them from ncert.nic.in.
- **Ingestion is idempotent.** A re-run reports every chunk `unchanged` (same text and a stored vector for the configured model) and makes no embedding calls. Changed chunks are re-embedded and upserted, and chunks that no longer exist are deleted with their vectors. Vectors go to `chunk_embeddings` (one row per chunk and embedding model). Embeddings are also cached in `data/processed/embedding_cache.jsonl`, keyed by model, dimension, input type and text. Exit codes: `0` ok, `1` a source failed (re-run to resume; HTTP 429 is retried with backoff), `2` missing key, files or acquisition.

#### Migrating an existing database to Cohere

A database ingested before the migration holds the 118 chunks with Gemini vectors only. Re-embed the stored chunks without re-parsing or changing them:

```bash
cd backend
uv run alembic upgrade head                  # 0003: adds chunk_embeddings; the Gemini vectors stay as they are
uv run python -m scripts.check_providers     # both keys and models work (5 requests)
uv run python -m scripts.reembed --dry-run   # counts only, no API call
uv run python -m scripts.reembed             # embed every stored chunk as search_document, validate, store, verify
uv run python -m scripts.validate_retrieval  # recall and tau on the Cohere vectors (tau 0.30 on 2026-12-07)
```

`reembed` reads each chunk's stored text, embeds all of them (batches of 96), checks every vector (one per chunk, 768 values, finite, non-zero) **before** writing, then writes all rows in one transaction and verifies the count, dimensions and content hashes against `knowledge_chunks`. Nothing is written if any check fails. The Gemini vectors in `knowledge_chunks.embedding` are never modified; retrieval simply stops reading them. Report: `backend/evaluation/results/reembed_<UTC>.json`. Exit codes: `0` verified, `1` failed (nothing or everything written, never part), `2` configuration error.
- **`validate_retrieval --sweep 300 400 500`** re-chunks in memory and compares chunk sizes without writing to the database. `--min-recall 0.9` exits `1` below that recall. Reports go to `backend/evaluation/results/`.

### 7. Ask the tutor a question (single turn, needs both keys and step 6)

```bash
cd backend
uv run python -m scripts.ask "Why does a rocket move upward when it fires its engine?"
uv run python -m scripts.ask "What is inertia?" --mode challenge     # learn | challenge | research
uv run python -m scripts.ask "..." --json                            # full TutorAnswer with diagnostics
```

It prints the status, the answer, the resolved citations (source, section, page, chunk ID), the evidence kept against τ, the model version the API reports, token counts, per-stage latency and any warnings. Nothing is stored.

How an answer is produced (`backend/app/services/tutor_service.py`):
1. The question is embedded and the top 5 chunks are retrieved. Only chunks scoring at least τ become evidence `E1..E5`.
2. The configured model returns JSON constrained by the schema in `app/schemas/tutor.py` (Gemini structured JSON output or strict `json_schema` mode for Groq/OpenAI), which the server validates again. Malformed or incomplete output gets exactly one repair call.
3. The server checks every `[E#]` citation against this request's evidence, and removes any it can't resolve.

Possible statuses:
- `answered`
- `clarification_needed`
- `out_of_scope`
- `insufficient_evidence`: with no evidence above τ the server never shows an `answered` reply, even if the model writes one.
- `provider_error`: the generation call failed after its bounded retries (timeout, 5xx, Groq 498 capacity), was rate limited (429), was rejected (invalid key, unknown model, malformed request), returned an empty or blocked reply, or the embedding failed. A fixed "try again" message is shown, never model text. `diagnostics.error_category` says which.
- `invalid_output`: the output was still invalid after the repair.

**Model and retries.** `LLM_PROVIDER` selects Gemini (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`), Groq (`GROQ_GENERATION_MODEL`, default `openai/gpt-oss-120b`) or OpenAI (`OPENAI_GENERATION_MODEL`, default `gpt-6-luna`). Gemini uses Google's official `google-genai` SDK with its internal retries disabled; the application applies a bounded retry policy and uses the existing router for fallback. Groq and OpenAI use strict JSON-schema chat completions over `httpx` and the shared retry layer (`app/services/provider_http.py`). Transient failures trigger fallback within the request deadline. The tutor repairs a rejected/invalid structured answer once, then can try the other provider if the repair fails. Invalid credentials, unavailable model IDs and malformed requests are not retried. Follow-up rewrite and concept expansion use the same configured router with one attempt and a 512-token cap. Diagnostics report the provider/model that actually served the answer and the fallback reason. Retrieval remains grounded in Cohere evidence and runs once, with one conditional concept-query search when the initial evidence is weak.

**Embedding and the request deadline.** Questions are embedded with `COHERE_EMBEDDING_MODEL` (`embed-v5.0-fast`) at 768 dimensions with `input_type=search_query`; stored chunks were embedded with `search_document`, the same model and dimension. `truncate=NONE` makes an over-long input an error instead of silently cutting it. Up to `COHERE_MAX_ATTEMPTS` attempts for timeouts, connection errors, 5xx and 429, waiting 2, 4 and 8 s. An invalid key, an unknown model or a malformed request fails at once. After `EMBEDDING_BREAKER_FAILURE_THRESHOLD` consecutive failed calls, a circuit breaker refuses embedding calls without sending anything for `EMBEDDING_BREAKER_RESET_S` seconds, then lets one trial call through. One budget, `TUTOR_REQUEST_DEADLINE_S` (default 90 s), covers the rewrite, embedding, generation and the repair: each attempt's timeout is cut to what is left, no attempt starts with under 10 s left, no retry wait starts that would leave less than that, and the repair is skipped when there is no time for it.

Each answer's diagnostics report the model requested and the model version reported by the provider, response ID and request ID when available, HTTP status when available, attempts and retries, error category, which stage failed (`embedding` or `generation`), the embedding cache hit, breaker state, request deadline, token usage (input, output, reasoning) and per-stage latency. No key or raw provider error body is returned.

### 7b. Real-model multi-turn run (needs both keys, step 6 and the imported students)

```bash
cd backend
uv run python -m scripts.chat_demo --pause-s 3            # student STU_003 by default; --student STU_001
```

It runs, through the same `ConversationService` the API uses, the rocket chain in one new live session (Newton's third law → how a rocket moves → "without air?" → "Give me an ISRO example.") and one question in three new sessions (Learn, Challenge, Research). For every turn it prints the rewrite, the retrieval queries, the evidence (category, score), the status, the citations and the answer, then checks the M6 conditions. Exit code 0 when every check passes, 1 when one fails (including a turn lost to a provider error), 2 on a configuration error. A JSON record goes to `backend/evaluation/results/m6_chat_demo_<UTC timestamp>.json`. **It sends live requests (up to three answer attempts, plus a one-attempt follow-up rewrite and at most one conditional concept-query request) and creates 4 new live sessions for the student in the development database, labelled "M6 demo"; nothing existing is changed or deleted.**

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

### 10. (Optional) Check the provider keys and models

With `GROQ_API_KEY` and `COHERE_API_KEY` in `backend/.env`, run:

```bash
cd backend
uv run python -m scripts.check_providers
```

Five requests (plus retries on transient errors): Groq's model list (the configured model must be listed), one tiny strict-JSON generation, Cohere's model record (the model must support `embed`), and one `search_document` and one `search_query` embedding whose lengths must equal `COHERE_EMBEDDING_DIMENSIONS`. It prints model IDs, finish reason, latency, token counts and dimensions, and writes `backend/evaluation/results/provider_check_<UTC>.json`. It never prints a key. Exit codes: `0` all checks passed, `1` a check failed (error category and HTTP status printed), `2` a key is not set.

### 11. (Optional) Live provider tests

`uv run pytest` never calls Groq or Cohere: the clients run against scripted HTTP transports, so those tests are **mocked** and do not verify a model. The live suite is opt-in:

```powershell
cd backend
$env:RUN_LIVE_PROVIDERS = "1"; uv run pytest tests/live -v -s
```

It makes one structured generation, one document and two query embeddings, and one grounded RAG answer against the development database (read only; needs the re-embedded chunks), checking that every citation resolves to a stored chunk. Unset the variable afterwards (`Remove-Item Env:RUN_LIVE_PROVIDERS`).

## Health endpoints

| Endpoint | Touches DB | Healthy response | Failure |
|---|---|---|---|
| `GET /health` | No | `200 {"status":"ok","app":"biki-academic-ai","version":"0.1.0","environment":"development"}` | — (liveness only) |
| `GET /health/ready` | Yes (`SELECT 1`, pgvector version, Alembic revision) | `200 {"status":"ready","checks":{"database":"ok","pgvector":"ok","migrations":"ok"},"pgvector_version":"0.8.7","alembic_revision":"0003_chunk_embeddings","error":null}` | `503` with `error` = `database_unavailable`, `migrations_not_applied` or `pgvector_missing`. Connection details are never included |

`GET /health/models` returns the startup check of the configured models: each configured generation provider is checked against its model catalogue and the Cohere embedding model must exist and support `embed` (`pending`, `ok`, `failed`, or `disabled` when `PROVIDER_STARTUP_CHECK=false`). It runs in the background, so a slow or failing provider never delays startup.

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

Errors share one envelope: `{"error": {"code", "message", "request_id"}}` (plus `details` for `422 validation_error`, without echoing the input). Codes: `student_not_found` / `session_not_found` (404), `session_student_mismatch` (403), `validation_error` (422), and for conversation writes the 409 / 503 codes below.

## Conversation API (M6)

| Endpoint | Returns |
|---|---|
| `POST /sessions/{session_id}/messages` `{"student_id", "content", "mode", "client_message_id"}` | `200 TutorResponse`: the tutor reply (`status`, `answer`, `citations`, `evidence`, `premise_correction`, `awaiting_student_attempt`, `hint_level`, `diagnostics`, ...) plus `message_id`, `student_message_id`, `session_id`, `client_message_id`, `created_at`, `replayed` |
| `GET /sessions/{session_id}/diagnostics?student_id=&message_id=` | Stored diagnostics of the latest tutor reply in the session, or of `message_id` |
| `GET /sources/{source_id}` | Provenance of a cited source: title, publisher, edition, publication date as stated with `date_basis`, URL, access date, category, licence note, chunk count |

Request body: `content` 1–2000 characters (trimmed, not blank), `mode` = `learn` (default) / `challenge` / `research`, `client_message_id` 1–64 characters of `A-Z a-z 0-9 . _ : -` chosen by the client (for example a UUID). Unknown fields are rejected (422).

What one call does (`app/services/conversation_service.py`):
1. Checks the session: it must belong to `student_id` (403 `session_student_mismatch`), exist (404) and be a live, active session (409 `session_read_only` for imported sessions, 409 `session_closed`).
2. Stores the student message first (`pending`), so a model failure never loses it. The `client_message_id` is unique per session: resending the same key with the same content never creates a second message; the same key with different content is 409 `client_message_id_conflict`.
3. Locks that message row for the rest of the call. A second request with the same key while the first is still running gets 409 `message_in_progress` and can be resent later. If a final reply already exists it is returned again with `replayed: true` and no model call.
4. Loads history from **this session only**: completed student messages and final tutor replies created before this message, the last `HISTORY_MAX_MESSAGES` (8), tutor turns other than the latest shortened to `HISTORY_COMPRESSED_CHARS` (300). Failed replies (`provider_error` / `invalid_output`) are not part of history. Tutor turns carry their mode, hint level and whether they were waiting for the student's attempt, so Challenge mode continues across turns.
5. Rewrites a follow-up into a standalone retrieval query with one Groq JSON call (`app/prompts/query_rewrite.md`, one attempt within `REWRITE_BUDGET_S`). No history: no call (`not_needed`). The model may say the message is already `self_contained`. Any failure (provider error, invalid or empty output, too long) falls back to the previous student message + the new one, with the reason recorded. The rewrite is used only for retrieval; the answer is generated from the student's own words.
6. Retrieves with the rewritten query **and** the student's own words (one batched embedding request), keeps each list's chunks scoring at least tau, and interleaves them by rank (first of each, then second of each, duplicates skipped) up to `RETRIEVAL_TOP_K`. The rewrite carries the conversation's topic and usually scores higher, so a plain top-5 by score would push out what the message itself names (measured: "Give me an ISRO example." lost all five ISRO chunks that way).
7. Answers as in M5 (prompt with evidence and quoted history, one format repair, server-side citation checks) within one request deadline shared with the rewrite and embedding.
8. Stores the tutor reply, linked to the student message. After a failure the reply is updated in place on the retry (one reply per student message, earlier failures kept in `diagnostics.previous_failures`), the student message becomes `complete` only with a final reply, and the session's `last_activity_at` is updated.

Model failures are **not** HTTP errors: the response is `200` with `status: "provider_error"` (or `invalid_output`), the student message is kept, and resending the same `client_message_id` retries it. Without `GROQ_API_KEY` or `COHERE_API_KEY` the endpoint returns `503 model_not_configured`.

**Verification state (2026-12-07, before the provider migration).** Automated (now run against scripted Groq/Cohere): the conversation tests in `backend/tests/test_conversation.py` (real Postgres) cover storage and timeline, replay, key conflicts, retry in place after `provider_error`, a concurrent request on the same key, read-only / foreign / unknown sessions, invalid bodies, the rewrite and its fallbacks, isolation across sessions and students, history filtering, compression and bounds, quoted injection in history, the three modes and Challenge state carry-over, the interleaved retrieval, and the diagnostics and sources endpoints. Live with the previous Gemini models (`scripts.chat_demo`, `gemini-3.5-flash-lite`): follow-ups were rewritten with context, turn 3 retrieved NASA vacuum/thrust evidence, Challenge asked instead of answering while Learn and Research answered, and after the interleaving fix turn 4 retrieved and cited ISRO evidence. Not yet seen live: all seven turns answered in one run with the final code. The last run got 503 on 20 of 21 generation requests and one 429. Details and the open limitations are in [docs/IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md) (M6). None of these live results carry over to Groq/Cohere; `scripts.chat_demo` has to be re-run after the re-embedding.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | — (required unless `DATABASE_URL`) | Used by docker compose and the backend |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `127.0.0.1`, `5433` | Where the backend connects |
| `DATABASE_URL` | unset | Full URL; overrides `POSTGRES_*`. `postgresql://` is upgraded to the psycopg 3 driver |
| `DB_CONNECT_TIMEOUT_S` | `3` | Bounds the connection attempt, so readiness cannot hang |
| `APP_ENV` | `development` | `development` / `test` / `production` |
| `LOG_LEVEL` | `INFO` | |
| `GEMINI_API_KEY` | unset | Gemini generation API key; stored as a secret, never logged |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini generation model ID verified with the configured key |
| `GROQ_API_KEY` | unset | Answer generation, follow-up rewrite, and conditional concept expansion. Stored as a secret, never logged |
| `GROQ_GENERATION_MODEL` | `openai/gpt-oss-120b` | Groq primary generation model |
| `OPENAI_API_KEY` | unset | Secondary generation provider; stored as a secret, never logged |
| `OPENAI_GENERATION_MODEL` | `gpt-6-luna` | OpenAI fallback generation model |
| `OPENAI_ENABLED` | `true` | Enables the OpenAI provider when an API key is configured |
| `LLM_PROVIDER` | unset (legacy default: `groq`) | Primary generation provider: `gemini`, `groq`, or `openai` |
| `GENERATION_PRIMARY_PROVIDER` | `groq` | Legacy primary-provider setting; `LLM_PROVIDER` takes precedence |
| `GENERATION_FALLBACK_PROVIDER` | `openai` | Fallback provider: `gemini`, `groq`, `openai`, or blank to disable fallback |
| `GEMINI_TIMEOUT_S`, `GEMINI_MAX_ATTEMPTS` | `30`, `2` | Gemini per-attempt timeout and bounded total attempts |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | Gemini response cap; rewrite and concept-expansion calls use at most 512 |
| `GROQ_TIMEOUT_S` | `30` | Per HTTP attempt (5–300), cut to the request deadline |
| `GROQ_MAX_COMPLETION_TOKENS` | `2048` | `max_completion_tokens` for tutor answers; rewrite and concept-expansion calls are capped at 512 |
| `GROQ_REASONING_EFFORT` | `low` | `low` / `medium` / `high`; empty sends none. Raise only if evaluation shows answer quality needs it |
| `GROQ_TEMPERATURE` | unset | API default when unset |
| `GROQ_MAX_ATTEMPTS` | `3` | Attempts (first request included, 1–5) for timeouts, connection errors, 5xx, 498 and 429 |
| `GROQ_RETRY_INITIAL_DELAY_S`, `GROQ_RETRY_MAX_DELAY_S`, `GROQ_RETRY_JITTER_S` | `1.0`, `8.0`, `1.0` | Backoff: `min(max, initial * 2^(n-1)) + uniform(0, jitter)` |
| `GROQ_RATE_LIMIT_MAX_WAIT_S` | `10` | A 429 whose `retry-after` is longer than this fails at once |
| `COHERE_API_KEY` | unset | Embeddings (ingestion, re-embedding, uncached questions). Stored as a secret, never logged |
| `COHERE_EMBEDDING_MODEL` | `embed-v5.0-fast` | Documents with `search_document`, questions with `search_query` |
| `COHERE_EMBEDDING_DIMENSIONS` | `768` | `output_dimension`; must equal the `vector(768)` column. Any other value is rejected at startup |
| `COHERE_TIMEOUT_S` | `30` | Per embedding attempt (5–300) |
| `COHERE_MAX_ATTEMPTS` | `4` | Embedding attempts per call (first included); waits from `COHERE_RETRY_INITIAL_DELAY_S` (`2.0`) doubling to `COHERE_RETRY_MAX_DELAY_S` (`8.0`) |
| `COHERE_RATE_LIMIT_MAX_WAIT_S` | `10` | As for Groq, if Cohere sends `retry-after` |
| `EMBEDDING_BREAKER_FAILURE_THRESHOLD`, `EMBEDDING_BREAKER_RESET_S` | `3`, `30` | Circuit breaker for embedding calls (per process) |
| `TUTOR_REQUEST_DEADLINE_S` | `90` | Time budget for one answer: query rewrite + embedding + generation + repair |
| `HISTORY_MAX_MESSAGES` | `8` | Earlier messages of the session given to the rewriter and the tutor (0–40; 0 disables history) |
| `HISTORY_COMPRESSED_CHARS` | `300` | Tutor turns other than the latest are shortened to this many characters |
| `REWRITE_BUDGET_S` | `20` | Part of the request deadline the query rewrite may use (one attempt; minimum 10) |
| `PROVIDER_STARTUP_CHECK` | `true` | Check the Groq and Cohere model IDs at API startup (`GET /health/models`) |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per query |
| `RETRIEVAL_MIN_SCORE` | `0.30` | Evidence threshold tau (cosine similarity) for `embed-v5.0-fast`, from `scripts.validate_retrieval` (2026-12-07). Answerable and off-topic probes are not separable on this model (0.307 vs 0.308); re-derive after changing the embedding model or chunking |

## Project layout (current)

```
backend/
  app/
    api/health.py          liveness + readiness
    api/students.py        GET /students, GET /students/{id}/sessions
    api/sessions.py        POST /sessions, GET /sessions/{id}, GET+POST /sessions/{id}/messages, GET /sessions/{id}/diagnostics
    api/sources.py         GET /sources/{id}
    api/deps.py            builds the conversation service once per app (503 without GROQ_API_KEY / COHERE_API_KEY)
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
    ingestion/embedder.py                  Cohere embeddings (input types, batches of 96, retries, breaker, disk cache)
    ingestion/db_loader.py                 idempotent upsert of sources, chunks and their chunk_embeddings rows
    retrieval/retriever.py                 pgvector cosine search over chunk_embeddings of the configured model
    prompts/                               base_system + mode_learn/challenge/research + format_repair + query_rewrite (versioned by hash)
    schemas/tutor.py                       model output JSON schema, TutorAnswer, diagnostics
    services/provider_http.py              the one retry layer: bounded attempts, backoff, retry-after, deadline, error kinds
    services/groq_client.py                Groq strict-JSON generation, model list
    services/model_check.py                startup / script check of both model IDs
    services/prompt_builder.py             escaped evidence blocks, E-map, prompt version
    services/response_validator.py         JSON -> TutorLLMOutput
    services/citation_validator.py         server-side citation checks
    services/tutor_service.py              retrieve (rewrite + own words, interleaved) -> tau gate -> generate -> repair -> validate
    services/conversation_service.py       POST /messages: store, lock, replay, history, rewrite, answer, persist
    services/history_service.py            session-scoped, bounded, compressed history
    services/query_rewriter.py             follow-up -> standalone retrieval query, with fallback
    services/source_service.py             source provenance
    models/                SQLAlchemy 2 models for the Level 1 tables
    schemas/               health, student_interaction (dataset), sessions (API) models
    services/session_service.py  ownership checks, live session creation, timelines
    main.py                app factory (create_app) + request-ID middleware
  alembic/versions/        0001_initial_schema, 0002_source_metadata, 0003_chunk_embeddings
  evaluation/              retrieval_probes.yaml, results/ (retrieval reports)
  scripts/                 check_providers, validate/import_student_dataset, acquire_sources, ingest, reembed,
                           validate_retrieval, write_source_inventory, ask, chat_demo
  tests/                   config, health, migration, dataset, import, sessions-API, ingestion and
                           knowledge-store, tutor, provider and conversation tests (real Postgres, isolated _test DB; Groq/Cohere mocked)
data/reference/02_Student_Interactions.json   supplied dataset (unmodified)
data/raw/, data/processed/                    downloaded sources, chunks, embedding cache (git-ignored)
docs/                      assessment resources and design docs
docker-compose.yml
```

## Migration notes

- The baseline migration (`0001_initial`) creates the `vector` extension itself (`CREATE EXTENSION IF NOT EXISTS vector`). Locally the Docker database user is a superuser, so no manual step is needed.
- **Managed PostgreSQL (e.g. Cloud SQL for PostgreSQL):** the application role may not be allowed to create extensions. An administrator may need to enable `vector` once before running `alembic upgrade head`. The exact role and flag requirements are *to verify against current Cloud SQL docs in Milestone 9*.
- Managed services may ship an older `pgvector` than the local 0.8.x. The schema uses only `vector(n)`, `vector_cosine_ops` and HNSW, so avoid relying on 0.8-only features. The version available on Cloud SQL is *to verify in Milestone 9*.
- `0003_chunk_embeddings` adds the `chunk_embeddings` table and makes the legacy Gemini columns of `knowledge_chunks` nullable; it changes no data. Its downgrade drops the Cohere vectors and restores `NOT NULL` (it fails, rather than deleting anything, if a chunk without a Gemini vector was added since).
- See [docs/TECHNICAL_ARCHITECTURE.md §13](docs/TECHNICAL_ARCHITECTURE.md) for the full GCP mapping.

## Troubleshooting

- **`Database is not configured: set DATABASE_URL, or set POSTGRES_…`**: copy `.env.example` to `.env`.
- **Tests fail with "Cannot reach PostgreSQL for tests"**: run `docker compose up -d` and wait until `docker compose ps` shows `healthy`.
- **`password authentication failed for user ...`** (from Alembic, the API or the tests): the `.env` credentials differ from the ones the volume was initialised with. Either put the original values back in `.env`, or, **if the local data is disposable**, recreate the volume with the new values: `docker compose down -v && docker compose up -d`, then `uv run alembic upgrade head`. `down -v` deletes all local database data.
- **`/health/ready` returns `migrations_not_applied`**: run `uv run alembic upgrade head` in `backend/`.
- **Port 5433 already in use**: another local Postgres is bound to it. Change the host port in `docker-compose.yml` and `POSTGRES_PORT` together.
