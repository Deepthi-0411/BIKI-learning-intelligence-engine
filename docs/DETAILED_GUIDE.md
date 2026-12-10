# BIKI — detailed guide

The full technical reference: every setup step, script, API, setting and limitation. For a short introduction, see the [README](../README.md).

An academic tutor for CBSE / NCERT Class 9 Science (Physics): *Motion* and *Force and Laws of Motion*. It uses retrieval-augmented generation over NCERT and curated NASA/ISRO sources, multi-turn sessions, and three learning modes (Learn, Challenge, Research).

> **Current prototype:** the Level 1 React + TypeScript frontend and FastAPI backend are present. The app includes student/session selection, Learn/Challenge/Research modes, Gemini structured generation (primary model plus a fallback Gemini model), Gemini embeddings, retrieved evidence, citation validation, and request diagnostics. **Level 2 (adaptive learning intelligence)** is built: each answer is evaluated against the question and the textbook, misconceptions are tracked across turns and sessions, concept states and next-activity recommendations follow documented rules, and a Learning Intelligence Report links every conclusion to its turns ([docs/LEARNING_INTELLIGENCE.md](LEARNING_INTELLIGENCE.md)).
> **Quota-conscious defaults:** tutor generation is capped at 2,048 output tokens with `low` thinking; query rewrite and concept expansion are capped at 512 tokens with `minimal` thinking. Requests are paced below `GEMINI_REQUESTS_PER_MINUTE` per model before they are sent, a 429's `retryDelay` is honoured (a long one starts a cooldown instead of more requests), a per-day quota is never retried, and a per-model circuit breaker sends turns to the fallback model during an outage. These controls reduce avoidable usage but cannot guarantee an account's changing limits.

Design documents: [Assessment analysis](ASSESSMENT_ANALYSIS.md) · [Technical architecture](TECHNICAL_ARCHITECTURE.md) · [Roadmap](IMPLEMENTATION_ROADMAP.md) · [Source inventory](SOURCE_INVENTORY.md) (every source with its edition / publication date) · [Retrieval evaluation](RETRIEVAL_EVALUATION.md) · [Level 2: learning intelligence](LEARNING_INTELLIGENCE.md) · [Decision log](architect-review/DECISION_LOG.md) · [Level 1 benchmark report](../backend/evaluation/report.md) · [AI usage declaration](AI_USAGE_DECLARATION.md) · [Demo script](DEMO_SCRIPT.md)

## Architecture

```mermaid
flowchart LR
  subgraph Browser["React + TypeScript (Vite)"]
    UI[ConversationPanel · DiagnosticsPanel · LearningIntelligencePanel]
    API[services/api.ts]
  end
  subgraph Backend["FastAPI (backend/app)"]
    R[API routers]
    ST[Students / Sessions]
    CS[ConversationService]
    HS[HistoryService]
    QR[QueryRewriter / QueryExpander]
    RS[Retriever: pgvector cosine + full-text]
    EMBQ[GeminiEmbedder + circuit breaker]
    PB[PromptBuilder + prompts/]
    GR[GenerationRouter: primary then fallback model]
    GP[GeminiProvider: pacing, retries, cooldowns]
    RV[ResponseValidator · CitationValidator · GroundingCheck]
    LS[LearningService: AnswerEvaluator + rule tracker]
  end
  subgraph Ingestion["Offline CLI (backend/app/ingestion)"]
    ACQ[acquire] --> PARSE[pdf / html parser] --> CLEAN[cleaner] --> CHUNK[chunker] --> EMB[embedder] --> LOAD[db_loader]
    DS[student dataset loader]
  end
  DB[(PostgreSQL 16 + pgvector)]
  GG[[Gemini API: gemini-3.5-flash-lite, gemini-3.5-flash, gemini-embedding-2]]

  UI --> API -->|JSON via the /api dev proxy| R
  R --> ST --> DB
  R --> CS
  CS --> HS --> DB
  CS --> QR --> GR
  CS --> RS --> EMBQ --> GG
  RS --> DB
  CS --> PB --> GR --> GP --> GG
  CS --> RV
  R --> LS --> GR
  LS --> RS
  LS -->|evaluations, misconception events, states, recommendations| DB
  CS -->|messages + diagnostics| DB
  EMB --> GG
  LOAD --> DB
  DS --> DB
```

One student message: the API checks the session, stores the message, loads this session's recent history, rewrites a follow-up into a standalone search query, embeds it and retrieves NCERT / NASA / ISRO chunks from pgvector (cosine gate τ = 0.65, plus full-text reordering), builds the prompt (mode instructions, evidence blocks as quoted data, history), asks Gemini for the structured JSON answer, validates it (schema, citations, Challenge hint count, grounding warnings) and stores the reply with its diagnostics. Details: [docs/TECHNICAL_ARCHITECTURE.md](TECHNICAL_ARCHITECTURE.md).

One evaluated answer (Level 2): the student's attempt at a Challenge question (or an imported dataset answer) is judged by one Gemini call with a strict schema, against the question, earlier turns, the concept's key ideas, a server numeric check and up to 4 retrieved passages; server rules check the quotes, citations and consistency; then the student's whole history is replayed in time order to update misconception statuses, concept states and the recommendation per topic, appended to the database. Details: [docs/LEARNING_INTELLIGENCE.md](LEARNING_INTELLIGENCE.md).

## Source inventory (summary)

Knowledge base: NCERT Class 9 Science chapters 4 and 6 (primary) and 10 NASA / ISRO pages (supplementary, contemporary examples). Each chunk keeps its source, chapter, section, pages or URL, so every citation is traceable. Full inventory with chunk counts, licence notes and how each source was obtained: [docs/SOURCE_INVENTORY.md](SOURCE_INVENTORY.md); manifest: `backend/app/ingestion/sources_manifest.yaml`. Raw files are not committed (`data/raw/` is git-ignored); step 6 downloads them.

| Source | Publisher | Edition | Date | Accessed |
|---|---|---|---|---|
| [Exploration: Textbook of Science for Grade 9 - Chapter 4: Describing Motion Around Us](https://ncert.nic.in/textbook/pdf/iesc104.pdf) | National Council of Educational Research and Training (NCERT) | First Edition, April 2026 (ISBN 978-93-5729-567-3) | published 2026-04 | 2026-12-07 |
| [Exploration: Textbook of Science for Grade 9 - Chapter 6: How Forces Affect Motion](https://ncert.nic.in/textbook/pdf/iesc106.pdf) | National Council of Educational Research and Training (NCERT) | First Edition, April 2026 (ISBN 978-93-5729-567-3) | published 2026-04 | 2026-12-07 |
| [Newton's Laws of Motion (Beginner's Guide to Aeronautics)](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/newtons-laws-of-motion/) | NASA Glenn Research Center | web page | page updated 2024-06-27 | 2026-12-07 |
| [What is Thrust? (Beginner's Guide to Aeronautics)](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/what-is-thrust/) | NASA Glenn Research Center | web page | page updated 2022-07-21 | 2026-12-07 |
| [Rocket Thrust (Beginner's Guide to Aeronautics)](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/rocket-thrust/) | NASA Glenn Research Center | web page | page updated 2024-06-24 | 2026-12-07 |
| [Rocket Thrust Equation (Beginner's Guide to Aeronautics)](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/rocket-thrust-equation/) | NASA Glenn Research Center | web page | page updated 2024-07-19 | 2026-12-07 |
| [What Is a Rocket? (for students)](https://www.nasa.gov/learning-resources/for-kids-and-students/what-is-a-rocket/) | NASA STEM Team | web page | published 2010-09-21 | 2026-12-07 |
| [PSLV (Polar Satellite Launch Vehicle)](https://www.isro.gov.in/PSLV_CON.html) | Indian Space Research Organisation (ISRO) | web page | no date stated | 2026-12-07 |
| [LVM3 (Geosynchronous Satellite Launch Vehicle Mk III)](https://www.isro.gov.in/GSLVmk3_CON.html) | Indian Space Research Organisation (ISRO) | web page | no date stated | 2026-12-07 |
| [Geosynchronous Satellite Launch Vehicle Mark II (GSLV)](https://www.isro.gov.in/GSLV_CON.html) | Indian Space Research Organisation (ISRO) | web page | no date stated | 2026-12-07 |
| [Chandrayaan-3 Details](https://www.isro.gov.in/Chandrayaan3_Details.html) | Indian Space Research Organisation (ISRO) | web page | no date stated | 2026-12-07 |
| [Preparing for inflight re-ignition - Vacuum ignition trial of Cryogenic engine with Multi-element Igniter conducted successfully](https://www.isro.gov.in/LVM3_CE20_vacuum_ignition_trial_cryogenic_engine_successful.html) | Indian Space Research Organisation (ISRO) | web page | published 2025-02-08 | 2026-12-07 |

## Model configuration (summary)

| Role | Model / setting | Where |
|---|---|---|
| Answer generation | `gemini-3.5-flash-lite` (`GEMINI_MODEL`), structured JSON output, 2,048 output tokens, `low` thinking | `backend/app/services/gemini_provider.py` |
| Fallback generation | `gemini-3.5-flash` (`GEMINI_FALLBACK_MODEL`) on transient failure or open breaker | `generation_router.py` |
| Follow-up rewrite, concept query | same router, 1 attempt, 512 tokens, `minimal` thinking | `query_rewriter.py`, `query_expander.py` |
| Embeddings | `gemini-embedding-2`, 768 dimensions | `backend/app/ingestion/embedder.py` |
| Retrieval | top-k 5, cosine gate τ 0.65, full-text reordering | `backend/app/retrieval/retriever.py` |
| Per-turn limits | 90 s deadline, at most 4 generation requests, 10 requests / minute / model | `backend/app/core/config.py` |

All settings and defaults: [Configuration reference](#configuration-reference). Model IDs are checked against Gemini `models.list` at startup (`GET /health/models`).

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
cp backend/.env.example backend/.env  # app settings; set GEMINI_API_KEY
```

#### API keys

The tutor uses one Google Gemini API key for generation and embeddings. Keep it in `backend/.env` only (git-ignored; never in frontend code, commits or logs):

| Variable | Used for | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | Answer generation (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`; fallback `GEMINI_FALLBACK_MODEL`, default `gemini-3.5-flash`), follow-up rewrite, concept query, and embeddings (`gemini-embedding-2`, 768 dimensions) | Google AI Studio → Get API key (https://aistudio.google.com/apikey). Free-tier keys have per-model requests-per-minute and per-day limits (AI Studio → quota); set `GEMINI_REQUESTS_PER_MINUTE` at or below the per-minute limit |

Paste the key after `=` with no quotes or spaces. The provider check never prints it. Without the key the conversation endpoint returns `503 model_not_configured`. Groq, OpenAI and Cohere are no longer used (`docs/architect-review/DECISION_LOG.md` D29, 2026-12-08): their variables (`GROQ_*`, `OPENAI_*`, `COHERE_*`, `LLM_PROVIDER`, `GENERATION_FALLBACK_PROVIDER`) are ignored if an older `.env` still has them.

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

### 6. Ingest the academic sources (needs `GEMINI_API_KEY`)

```bash
cd backend
uv run python -m scripts.acquire_sources        # downloads the 12 manifest URLs to data/raw/sources/ (git-ignored)
uv run python -m scripts.ingest --dry-run       # parse + chunk only; writes data/processed/chunks.jsonl to inspect
uv run python -m scripts.ingest                 # embed with gemini-embedding-2 (768d, "title: … | text: …") and load into pgvector
uv run python -m scripts.validate_retrieval     # recall@5, hit@1, MRR@5, P@5 and tau on the probe set
uv run python -m scripts.write_source_inventory # regenerates docs/SOURCE_INVENTORY.md
```

- **Acquisition** fetches only the URLs listed in `backend/app/ingestion/sources_manifest.yaml`. It records SHA-256, size and access time in `data/raw/sources/acquisition.json`, and skips files that are already present and unchanged (`--force` re-downloads, `--only ID ...` limits). It exits `1` if any download fails. Certificates are verified against the operating-system trust store.
- **The NCERT PDFs are not redistributed:** they stay in the git-ignored `data/raw/`, and anyone setting up the project downloads them from ncert.nic.in.
- **Ingestion is idempotent.** A re-run reports every chunk `unchanged` (same text and a stored vector for the configured model) and makes no embedding calls. Changed chunks are re-embedded and upserted, and chunks that no longer exist are deleted with their vectors. Vectors go to `chunk_embeddings` (one row per chunk and embedding model). Embeddings are also cached in `data/processed/embedding_cache.jsonl`, keyed by model, dimension and the exact prefixed text. Exit codes: `0` ok, `1` a source failed (re-run to resume; HTTP 429 is retried with backoff), `2` missing key, files or acquisition.

#### Filling `chunk_embeddings` from the stored Gemini vectors

A database ingested before migration `0003` holds the 118 chunks with `gemini-embedding-2` vectors in the legacy `knowledge_chunks.embedding` column only. Copy them into `chunk_embeddings` without re-embedding or changing any chunk:

```bash
cd backend
uv run alembic upgrade head                             # 0003: adds chunk_embeddings; the legacy columns stay as they are
uv run python -m scripts.check_providers                # key, both generation models and the embedding model work
uv run python -m scripts.reembed --dry-run              # counts only, no API call
uv run python -m scripts.reembed --from-legacy          # reuse the stored vectors, spot-check 3 against fresh embeddings
uv run python -m scripts.validate_retrieval             # recall and tau (tau 0.65 on 2026-12-08)
```

`--from-legacy` reuses every stored vector made by the configured model at the configured dimension (no API call for them), embeds any chunk without one, and re-embeds `--verify-sample` chunks (default 3) through the API, bypassing the cache: each must match its stored vector with cosine ≥ 0.9999 or nothing is written. Without the flag every chunk is embedded. Every vector is checked (one per chunk, 768 values, finite, non-zero) **before** writing; all rows are written in one transaction and verified against `knowledge_chunks` (count, dimensions, content hashes). Nothing is written if any check fails, and the legacy columns are never modified. Measured on 2026-12-08: 118 vectors reused, spot check cosine 1.000000 (`backend/evaluation/results/reembed_20261208T143334Z.json`). Exit codes: `0` verified, `1` failed (nothing or everything written, never part), `2` configuration error.
- **`validate_retrieval --sweep 300 400 500`** re-chunks in memory and compares chunk sizes without writing to the database. `--min-recall 0.9` exits `1` below that recall. Reports go to `backend/evaluation/results/`.

### 7. Ask the tutor a question (single turn, needs the key and step 6)

```bash
cd backend
uv run python -m scripts.ask "Why does a rocket move upward when it fires its engine?"
uv run python -m scripts.ask "What is inertia?" --mode challenge     # learn | challenge | research
uv run python -m scripts.ask "..." --json                            # full TutorAnswer with diagnostics
```

It prints the status, the answer, the resolved citations (source, section, page, chunk ID), the evidence kept against τ, the model version the API reports, token counts, per-stage latency and any warnings. Nothing is stored.

How an answer is produced (`backend/app/services/tutor_service.py`):
1. The question is embedded and the top 5 chunks are retrieved. Only chunks scoring at least τ become evidence `E1..E5`.
2. The configured model returns JSON constrained by the schema in `app/schemas/tutor.py` (Gemini structured output: `response_mime_type=application/json` with a strict JSON schema), which the server validates again. Malformed or incomplete output gets exactly one repair call.
3. The server checks every `[E#]` citation against this request's evidence, and removes any it can't resolve.

Possible statuses:
- `answered`
- `clarification_needed`
- `out_of_scope`
- `insufficient_evidence`: with no evidence above τ the server never shows an `answered` reply, even if the model writes one.
- `provider_error`: the generation call failed after its bounded retries and the fallback model (timeout, 5xx/503 overload), was rate limited (429, a per-day quota, or the local requests-per-minute budget, in which case nothing was sent), was rejected (invalid key, unknown model, malformed request), returned an empty or blocked reply, or the embedding failed. A fixed "try again" message is shown, never model text. `diagnostics.error_category` says which.
- `invalid_output`: the output was still invalid after the repair.

**Model and retries.** Generation uses Google's official `google-genai` SDK with its internal retries disabled, so `app/services/gemini_provider.py` is the only retry layer: up to `GEMINI_MAX_ATTEMPTS` (2) attempts per model for timeouts, connection errors, 5xx and per-minute 429s, with backoff `min(max, initial * 2^(n-1)) + jitter` and, for a 429, at least Google's `RetryInfo.retryDelay`. A retry delay longer than `GEMINI_RATE_LIMIT_MAX_WAIT_S` (10 s) ends the call at once and starts a cooldown on that model, so the next call fails fast (or goes to the fallback model) instead of sending a doomed request. A per-day quota (`QuotaFailure` with a per-day quota id) is `quota_exhausted` and never retried. Before every attempt a client-side limiter keeps each model under `GEMINI_REQUESTS_PER_MINUTE`: the request waits for a free slot when the wait is short, otherwise it is refused locally (`rate_limited`, `generation_not_sent: local_rpm_budget`) without reaching the API. `app/services/generation_router.py` sends each logical call to `GEMINI_MODEL` and, on a transient failure, once to `GEMINI_FALLBACK_MODEL` (a separate per-model quota) when the deadline allows; after `GEMINI_MODEL_BREAKER_FAILURE_THRESHOLD` (2) consecutive availability or rate-limit failures the primary's breaker opens and turns go straight to the fallback for `GEMINI_MODEL_BREAKER_RESET_S` (120 s). Invalid keys, unknown models and malformed requests are not retried and never switch models. A format repair goes to the model that produced the output; if it fails, the other model gets one attempt. The query rewrite and the concept query use the same router with one attempt, a 512-token cap and `GEMINI_HELPER_THINKING_LEVEL`. Diagnostics report the model that served the answer and why the fallback was used.

**Embedding and the request deadline.** Questions are embedded with `GEMINI_EMBEDDING_MODEL` (`gemini-embedding-2`) at 768 dimensions as `task: search result | query: …`; stored chunks were embedded as `title: … | text: …` with the same model and dimension (the model takes no `task_type`). Up to `GEMINI_EMBEDDING_MAX_ATTEMPTS` attempts for timeouts, connection errors, 5xx and per-minute 429s, waiting 2, 4 and 8 s. An invalid key, an unknown model, a per-day quota or a malformed request fails at once. After `EMBEDDING_BREAKER_FAILURE_THRESHOLD` consecutive failed calls, a circuit breaker refuses embedding calls without sending anything for `EMBEDDING_BREAKER_RESET_S` seconds, then lets one trial call through. One budget, `TUTOR_REQUEST_DEADLINE_S` (default 90 s), covers the rewrite, embedding, generation and the repair: each attempt's timeout is cut to what is left, no attempt starts with under 10 s left, no retry wait starts that would leave less than that, and the repair is skipped when there is no time for it. A second budget, `TUTOR_MAX_GENERATION_REQUESTS` (default 4), caps the Gemini generation requests of one turn (rewrite or concept query, answer attempts, model fallback, repair): the rewrite and the concept query run only when they leave the answer at least one request, and no retry, fallback or repair is sent once the budget is spent (`repair_skipped: request budget`, `request_budget_exhausted` in `diagnostics.warnings`; `diagnostics.request_budget` and `diagnostics.requests.generation` show the cap and what was sent). Without it, a turn with transient failures could send up to 10.

**Precise, source-only answers per mode.** The system prompt asks for precision (every sentence states a cited fact or a reasoning step that follows from one; laws, definitions, formulas and numbers cite the NCERT evidence that states them, or say "according to NASA"), and each mode prompt fixes a shape: **Learn** gives a cited NCERT answer, at most four reasoning steps, one example, the formula and a final `**Check:**` question; **Challenge** asks one guiding question with at most one hint, then opens its reply to the student's attempt with `**Correct.**`, `**Partly correct.**` or `**Not quite.**`; **Research** answers first and then links to the textbook, in four sections (Answer, with NASA / ISRO facts attributed; What you learned in your textbook, naming the NCERT concept it works on; Inference; Open question with a safe investigation). `app/services/grounding_check.py` checks each answered reply and adds warnings (never a refusal or an extra request): `primary_source_not_cited`, `law_cited_to_supplementary_only`, `uncited_number`, `named_example_not_in_evidence: X`, `connection_not_supplementary` and `mode_shape: ...`. Retrieval: the concept query also runs when no NCERT chunk of the student's own words reaches `RETRIEVAL_EXPANSION_PRIMARY_BELOW` (0.68), and after a failed follow-up rewrite, so the textbook statement of the law reaches the prompt when supplementary pages outscore it. Live before/after on the same 11 turns: see [docs/IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) (D34).

Each answer's diagnostics report the model requested and the model version reported by the provider, response ID and request ID when available, HTTP status when available, attempts and retries, error category, which stage failed (`embedding` or `generation`), the embedding cache hit, breaker state, request deadline, token usage (input, output, reasoning) and per-stage latency. No key or raw provider error body is returned.

### 7b. Real-model multi-turn run (needs the key, step 6 and the imported students)

```bash
cd backend
uv run python -m scripts.chat_demo --pause-s 3            # student STU_003 by default; --student STU_001
```

It runs, through the same `ConversationService` the API uses, the rocket chain in one new live session (Newton's third law → how a rocket moves → "without air?" → "Give me an ISRO example.") and one question in three new sessions (Learn, Challenge, Research). For every turn it prints the rewrite, the retrieval queries, the evidence (category, score), the status, the citations and the answer, then checks the M6 conditions. Exit code 0 when every check passes, 1 when one fails (including a turn lost to a provider error), 2 on a configuration error. A JSON record goes to `backend/evaluation/results/m6_chat_demo_<UTC timestamp>.json`. **It sends live requests (per turn up to two answer attempts per model, plus a one-attempt follow-up rewrite and at most one conditional concept-query request), paced by `GEMINI_REQUESTS_PER_MINUTE`, and creates 4 new live sessions for the student in the development database, labelled "M6 demo"; nothing existing is changed or deleted.**

### 7c. Level 1 benchmark (M8; needs the key, step 6 and the imported students)

```bash
cd backend
uv run python -m evaluation.run_eval                              # 9 cases x rag, rag_no_rewrite, direct
uv run python -m evaluation.run_eval --variants rag --cases MT1,AR2
uv run python -m evaluation.run_eval --resume evaluation/results/level1_eval_<UTC>.json
uv run python -m evaluation.run_eval --report evaluation/results/level1_eval_<UTC>.json   # re-score only, no API calls
```

The 9 cases (4 multi-turn, 3 academic retrieval, 2 contemporary; 24 turns) are in `backend/evaluation/fixtures/level1_cases.yaml`. They were written before the first run, and their sha256 is stored in every results file (`--resume` refuses a changed fixture). Each turn is scored automatically by `backend/evaluation/scoring.py` on two levels. **Behaviour** covers status, required and forbidden content, and mode expectations (verdict, awaiting attempt, premise correction). **Grounded** is behaviour plus retrieval hit, citation hit and citation validity, and applies only to the variants that retrieve. The three variants:
- `rag` is the production path.
- `rag_no_rewrite` is the same but embeds only the student's own words.
- `direct` is the same model with the same history and no retrieval.

Results are written after every case to `backend/evaluation/results/level1_eval_<UTC>.json`, with a markdown table next to it. Analysis: [`backend/evaluation/report.md`](../backend/evaluation/report.md). **It sends live requests (about 100 generation requests for a full run, paced by `GEMINI_REQUESTS_PER_MINUTE`) and creates live sessions for STU_002 and STU_004 labelled "M8 eval …"; nothing existing is changed or deleted.**

### 7d. Level 2: evaluate the dataset answers (needs the key, step 6 and the imported students)

```bash
cd backend
uv run python -m scripts.process_learning_history            # all 50 answers, in time order per student
uv run python -m scripts.process_learning_history --students STU_003
uv run python -m scripts.process_learning_history --rebuild-only   # re-derive history, no model calls
uv run python -m evaluation.run_level2_eval --cases           # 6 Level 2 benchmark cases (2 call the model)
uv run python -m evaluation.run_level2_eval --dataset         # agreement with my expected outcomes (no calls)
```

One Gemini call per answer. The script is idempotent and resumes where it stopped; on a daily-quota error it stops with exit code 3 and keeps what it finished. Live Challenge answers in the UI are evaluated as they happen.

### 8. Run the API

```bash
cd backend
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs (OpenAPI / Swagger UI) are at http://127.0.0.1:8000/docs. Logs are JSON lines on stdout.

### 8b. Run the frontend

In a second terminal, with the API from step 8 running:

```bash
cd frontend
cp .env.example .env.local   # optional: API base URL, reply timeout, backend URL; never any key
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server proxies `/api/*` to the backend, so the browser never sees a key and the backend needs no CORS change. The UI calls the real backend only; there are no static or mocked replies. Details: [frontend/README.md](../frontend/README.md).

### 9. Run the tests

```bash
cd backend
uv run pytest -v
uv run ruff check .
```

Frontend (from `frontend/`): `npm run lint` (oxlint), `npm run typecheck` (tsc) and `npm run build`.

The tests need the Docker database running. They use a separate database, `<POSTGRES_DB>_test`, which they create automatically, so the development database is never modified. The migration tests run downgrade/upgrade only against the `_test` database. A guard refuses any other database.

### 10. (Optional) Check the provider keys and models

With `GEMINI_API_KEY` in `backend/.env`, run:

```bash
cd backend
uv run python -m scripts.check_providers
```

Four requests: `models.list` (`GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` and `GEMINI_EMBEDDING_MODEL` must be listed for this key and support `generateContent` / `embedContent`), one tiny structured-JSON generation per generation model (each model checked on its own, without routing), and one uncached embedding request with a document and a query whose lengths must equal `EMBEDDING_DIMENSIONS`. A failing fallback model is reported as `WARN` and does not fail the run. It prints model IDs, latency, attempts, token counts and dimensions, and writes `backend/evaluation/results/provider_check_<UTC>.json`. It never prints a key. Exit codes: `0` all required checks passed, `1` a required check failed (error kind printed), `2` the key is not set.

### 11. (Optional) Live provider tests

`uv run pytest` never calls Gemini: the real clients run against a scripted SDK client (`tests/fakes.py`), so those tests are **mocked** and do not verify a model. The live suite is opt-in:

```powershell
cd backend
$env:RUN_LIVE_PROVIDERS = "1"; uv run pytest tests/live -v -s
```

It makes one routed structured generation, one generation on the primary model alone (a 503 there is reported, not hidden), one document and two query embeddings, and one grounded RAG answer against the development database (read only; needs the re-embedded chunks), checking that every citation resolves to a stored chunk. Unset the variable afterwards (`Remove-Item Env:RUN_LIVE_PROVIDERS`).

## Using the app (UI guide)

1. **Student and session.** Pick one of the five synthetic students. The Session list shows their live conversations (named after the topic) and the two imported dataset sessions (read-only history). Pick one to resume it, or press **New session**.
2. **Mode.** Each session has three chat boxes: **Learn**, **Challenge** and **Research**. Clicking a mode shows that mode's conversation in the selected session, and switching back shows it again, unchanged; BIKI's context for a reply is that mode's earlier turns only. The chats are cleared only by **New session**. Reopening a session restores the mode last used (after a page reload, the mode you had chosen).
   - *Learn:* a short answer in plain words with one example; ask "why?" for the reasoning, and keep asking follow-ups.
   - *Challenge:* BIKI asks a question and judges each attempt (**Correct / Partly correct / Not quite right**). A wrong attempt is taught: what was misunderstood, a different way to think about it, then another try. **Give me a hint** is always available. BIKI never gives the answer away: asking for it ("show me the answer", "I give up") gets encouragement and a smaller step instead, and after `CHALLENGE_MAX_HINTS` hints (default 5) it points to the textbook section and asks the smallest step. It explains why an answer is right only after the student gets it right. A student can also bring their own textbook or exam question: BIKI turns it into small steps with hints, judges a question with several parts one part at a time, and treats a new problem ("what if the mass doubles?") as a new question to work through.
   - *Research:* separate sections for the textbook, NASA / ISRO, BIKI's own inference (marked as a hypothesis) and a safe investigation.
3. **Sources.** Each reply ends with one source line (for example "NCERT Class 9 Science (Physics) · NASA (published 21 Sep 2010)"). **Show diagnostics** on a reply opens the AI diagnostics panel: model used, latency per stage, tokens, the retrieved evidence with ids and scores, and the full references (chapter, section, page or URL).
4. **States.** While BIKI is answering you see a progress state; an off-topic question is labelled *Outside BIKI's topics*, missing evidence *Not enough in BIKI's sources*, an ambiguous one gets a clarifying question. If the backend or Gemini fails, the question is kept and **Retry** resends it with the same key, so it is never answered twice. The badge at the top (*Tutor available 24/7*) means the backend, database and knowledge base answered the health check; it does not call Gemini.
5. **Student answer evaluation (Level 2).** The panel under the diagnostics lists the evaluated answers of the session open in the conversation, newest first, with a filter by verdict (Correct / Partially correct / Incorrect / Correct, flawed reasoning / Not enough evidence) and the count of each. Opening an answer shows the question, the student's words, the verdict in one sentence, the evidence from the answer (✓ / ✗ quotes and missing ideas), the academic source (NCERT section and page, linked), an explicit *Not certain* note when the judge is unsure, and the follow-up question. *How answers are evaluated* explains the method and its limits. In Challenge mode your answer to BIKI's question is evaluated after BIKI replies, and the panel updates in place; **Refresh** evaluates any of this session's Challenge answers that have no evaluation yet (one given before a page reload, or whose evaluation failed) and shows when it last updated.
6. **Learning progress (Level 2).** The panel below it uses all of the student's sessions. It shows the recommended next step for each topic (*Why this?* gives the reason; **Start this activity** opens a new Challenge conversation with it), the misconceptions with their status (*Show the evidence* quotes the student's answers), the concept history, and **Full report**.

## Health endpoints

| Endpoint | Touches DB | Healthy response | Failure |
|---|---|---|---|
| `GET /health` | No | `200 {"status":"ok","app":"biki-academic-ai","version":"0.1.0","environment":"development"}` | — (liveness only) |
| `GET /health/ready` | Yes (`SELECT 1`, pgvector version, Alembic revision) | `200 {"status":"ready","checks":{"database":"ok","pgvector":"ok","migrations":"ok"},"pgvector_version":"0.8.7","alembic_revision":"0003_chunk_embeddings","error":null}` | `503` with `error` = `database_unavailable`, `migrations_not_applied` or `pgvector_missing`. Connection details are never included |

`GET /health/models` returns the startup check of the configured models: `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` and `GEMINI_EMBEDDING_MODEL` must be listed by Gemini `models.list` for this key and support `generateContent` / `embedContent` (`pending`, `ok`, `failed`, or `disabled` when `PROVIDER_STARTUP_CHECK=false`). It runs in the background, so a slow or failing provider never delays startup.

Every response carries an `X-Request-ID` header. A caller-supplied `X-Request-ID` is echoed back.

## Students and sessions API

| Endpoint | Returns |
|---|---|
| `GET /students` | The 5 synthetic students (`display_name` is `null`: the dataset has no names) |
| `GET /students/{student_id}/sessions` | Imported and live sessions, most recent activity first. Imported ones are labelled `Session 01` / `Session 02` and have `writable: false` |
| `POST /sessions` `{"student_id": "STU_003", "topic": null}` | `201` a new empty live session, ID `{student_id}_L{yyyymmddHHMMSS}{4 hex}`. It inherits no history |
| `GET /sessions/{session_id}` | Session metadata |
| `GET /sessions/{session_id}/messages` | The timeline. Each imported record becomes three items in order: `tutor_prompt` (the dataset's `question`), `student_response` (with `self_reported_confidence`), `tutor_followup` (historical, not a verified answer). Live sessions return their stored messages; live tutor items also carry `mode`, `status`, `citations` and the Challenge state `awaiting_student_attempt` / `hint_level`, so a reloaded page restores the mode |

The two `GET /sessions/...` endpoints accept `?student_id=`. When given, the session must belong to that student or the response is `403 session_student_mismatch`. Timestamps are returned in UTC. The dataset's `+05:30` offset is the same instant, so the UI can show local time.

Errors share one envelope: `{"error": {"code", "message", "request_id"}}` (plus `details` for `422 validation_error`, without echoing the input). Codes: `student_not_found` / `session_not_found` (404), `session_student_mismatch` (403), `validation_error` (422), and for conversation writes the 409 / 503 codes below.

## Learning intelligence API (Level 2)

| Method | Path | Notes |
|---|---|---|
| GET | `/students/{student_id}/learning-state` | Evaluations, concept states and misconceptions with their history, one recommendation per topic. No key needed |
| GET | `/students/{student_id}/learning-report` | Learning Intelligence Report; every statement lists its turns |
| POST | `/sessions/{session_id}/messages/{message_id}/evaluation` | Body `{"student_id": "STU_003"}`. Evaluates a live student message as the answer to the tutor's previous message; idempotent. 403 other student's session · 422 `not_a_student_answer` / `not_an_attempt` (a hint or answer request) / `no_question` · 503 `evaluation_<kind>` (nothing stored) |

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
5. Rewrites a follow-up into a standalone retrieval query with one Gemini JSON call (`app/prompts/query_rewrite.md`, one attempt within `REWRITE_BUDGET_S`). No history: no call (`not_needed`). The model may say the message is already `self_contained`. Any failure (provider error, invalid or empty output, too long) falls back to the previous student message + the new one, with the reason recorded. The rewrite is used only for retrieval; the answer is generated from the student's own words.
6. Retrieves with the rewritten query **and** the student's own words (one batched embedding request), keeps each list's chunks scoring at least tau, and interleaves them by rank (first of each, then second of each, duplicates skipped) up to `RETRIEVAL_TOP_K`. The rewrite carries the conversation's topic and usually scores higher, so a plain top-5 by score would push out what the message itself names (measured: "Give me an ISRO example." lost all five ISRO chunks that way).
7. Answers as in M5 (prompt with evidence and quoted history, one format repair, server-side citation checks) within one request deadline shared with the rewrite and embedding.
8. Stores the tutor reply, linked to the student message. After a failure the reply is updated in place on the retry (one reply per student message, earlier failures kept in `diagnostics.previous_failures`), the student message becomes `complete` only with a final reply, and the session's `last_activity_at` is updated.

Model failures are **not** HTTP errors: the response is `200` with `status: "provider_error"` (or `invalid_output`), the student message is kept, and resending the same `client_message_id` retries it. Without `GEMINI_API_KEY` the endpoint returns `503 model_not_configured`.

**Verification state (2026-12-07; see the Gemini-only update in [docs/IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md)).** Automated (run against the scripted Gemini SDK client): the conversation tests in `backend/tests/test_conversation.py` (real Postgres) cover storage and timeline, replay, key conflicts, retry in place after `provider_error`, a concurrent request on the same key, read-only / foreign / unknown sessions, invalid bodies, the rewrite and its fallbacks, isolation across sessions and students, history filtering, compression and bounds, quoted injection in history, the three modes and Challenge state carry-over, the interleaved retrieval, and the diagnostics and sources endpoints. Live with the previous Gemini models (`scripts.chat_demo`, `gemini-3.5-flash-lite`): follow-ups were rewritten with context, turn 3 retrieved NASA vacuum/thrust evidence, Challenge asked instead of answering while Learn and Research answered, and after the interleaving fix turn 4 retrieved and cited ISRO evidence. That 2026-12-07 run got 503 on 20 of 21 generation requests and one 429. On 2026-12-08, with the Gemini-only router (fallback model, pacing, cooldowns), `m6_chat_demo_20261208T150614Z` answered all seven turns and passed all 9 checks. Details and the open limitations are in [docs/IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) (M6). The Groq/Cohere interlude (2026-12-07/08) has been reverted; the current Gemini-only live results are in the roadmap.

## Structured AI output (model ↔ server interface)

The model never writes free text to the student directly. Every answer is one JSON object, defined in `backend/app/schemas/tutor.py` (`LLM_OUTPUT_JSON_SCHEMA` sent to Gemini as `response_json_schema`, `TutorLLMOutput` validating it):

| Field | Type | Meaning |
|---|---|---|
| `status` | `answered` / `clarification_needed` / `insufficient_evidence` / `out_of_scope` | Whether the evidence supports an answer |
| `answer_markdown` | string | The reply (Markdown, LaTeX between `$`), with inline evidence markers such as `[E2]` |
| `citations` | list of `{evidence_id, claim}` | Every evidence id the answer uses, with the claim it supports |
| `premise_correction` | string | Correction of a false premise in the question, or empty |
| `clarification_question` | string | One question back when the request is ambiguous, or empty |
| `hint_level` | int 0–10 | Challenge mode: hints given so far on the current question |
| `awaiting_student_attempt` | bool | Challenge mode: BIKI is waiting for the student's try |
| `contemporary_connection` | string | "Beyond the textbook": a cited NASA / ISRO or everyday application, or empty |

How the server validates it before anything is stored or shown:

1. Gemini structured output (`response_mime_type=application/json` plus the schema), then Pydantic validation. A single-backslash LaTeX command that JSON would read as a control character (`\text`, `\frac`) is repaired first. Malformed or incomplete output gets exactly one repair call (`format_repair.md`), within the per-turn request budget; if that fails the reply is `invalid_output` and the student's message is kept for a retry.
2. Citations: every id must be an evidence block of this request. Unknown ids are removed from the text and the list (`unknown_citation_removed`), markers used in the text but missing from the list are added (`citation_added_from_text`), and each kept id is resolved to its stored chunk (`ResolvedCitation`: source, chapter, section, pages, URL, publication date as stated).
3. Challenge: `hint_level` is kept honest by the server (at most one more than the previous open question, at most `CHALLENGE_MAX_HINTS`).
4. Grounding and mode checks add warnings (never refusals) to `diagnostics.warnings`: NCERT not cited, a law cited only to NASA / ISRO, an uncited number, a named rocket or mission absent from the evidence, an uncited connection, the mode's shape or word budget.

What the API returns (`TutorResponse`, `POST /sessions/{id}/messages`): `status` (the four above plus `provider_error` / `invalid_output`, which are retryable with the same `client_message_id`), `answer`, the resolved `citations`, the retrieved `evidence` (ids, chunk ids, categories, cosine scores, whether cited), the Challenge fields, and `diagnostics`: requested and used model, latency per stage, input / output / reasoning tokens, retrieval configuration and scores (`top_k`, `threshold`, best score, kept / candidates, query rewrite and expansion), every attempt with its error category, fallback, retry delay, request budget and warnings. The same diagnostics are stored with the message (`GET /sessions/{id}/diagnostics`) and shown in the UI's diagnostics panel.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | — (required unless `DATABASE_URL`) | Used by docker compose and the backend |
| `POSTGRES_HOST`, `POSTGRES_PORT` | `127.0.0.1`, `5433` | Where the backend connects |
| `DATABASE_URL` | unset | Full URL; overrides `POSTGRES_*`. `postgresql://` is upgraded to the psycopg 3 driver |
| `DB_CONNECT_TIMEOUT_S` | `3` | Bounds the connection attempt, so readiness cannot hang |
| `APP_ENV` | `development` | `development` / `test` / `production` |
| `LOG_LEVEL` | `INFO` | |
| `GEMINI_API_KEY` | unset | Generation and embeddings. Stored as a secret, never logged |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary generation model (confirmed against `models.list` at startup) |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash` | Second Gemini model for transient primary failures and while the primary's breaker is open; blank disables model fallback; must differ from `GEMINI_MODEL` |
| `GEMINI_TIMEOUT_S` | `30` | Per HTTP attempt (5–300), cut to the request deadline |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | Output cap for tutor answers (thinking counts towards it); rewrite and concept query use at most 512 |
| `GEMINI_THINKING_LEVEL`, `GEMINI_HELPER_THINKING_LEVEL` | `low`, `minimal` | Thinking cap for answers / for the rewrite and concept query (`minimal`/`low`/`medium`/`high`; blank: model default) |
| `GEMINI_MAX_ATTEMPTS` | `2` | Attempts per model (first included, 1–5) for timeouts, connection errors, 5xx and per-minute 429 |
| `GEMINI_RETRY_INITIAL_DELAY_S`, `GEMINI_RETRY_MAX_DELAY_S`, `GEMINI_RETRY_JITTER_S` | `1.0`, `4.0`, `0.5` | Backoff: `min(max, initial * 2^(n-1)) + uniform(0, jitter)`; a 429 waits at least its `retryDelay` |
| `GEMINI_RATE_LIMIT_MAX_WAIT_S` | `10` | A longer `retryDelay` fails the call at once and starts a cooldown on that model |
| `GEMINI_REQUESTS_PER_MINUTE` | `10` | Client-side pacing per model (sliding 60 s); `0` disables. Keep at or below the key's per-model RPM |
| `GEMINI_MODEL_BREAKER_FAILURE_THRESHOLD`, `GEMINI_MODEL_BREAKER_RESET_S` | `2`, `120` | Per-model breaker in the router: skip a failing model for this long |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Documents as `title: … \| text: …`, questions as `task: search result \| query: …` |
| `EMBEDDING_DIMENSIONS` | `768` | `output_dimensionality`; must equal the `vector(768)` column. Any other value is rejected at startup |
| `GEMINI_EMBEDDING_TIMEOUT_S` | `20` | Per embedding attempt (5–300) |
| `GEMINI_EMBEDDING_MAX_ATTEMPTS` | `4` | Embedding attempts per call (first included); waits from `GEMINI_EMBEDDING_RETRY_INITIAL_DELAY_S` (`2.0`) doubling to `GEMINI_EMBEDDING_RETRY_MAX_DELAY_S` (`8.0`) |
| `EMBEDDING_BREAKER_FAILURE_THRESHOLD`, `EMBEDDING_BREAKER_RESET_S` | `3`, `30` | Circuit breaker for embedding calls (per process) |
| `TUTOR_REQUEST_DEADLINE_S` | `90` | Time budget for one answer: query rewrite + embedding + generation + repair |
| `TUTOR_MAX_GENERATION_REQUESTS` | `4` | Most Gemini generation requests one turn may send (helper + answer + retries, fallback, repair) |
| `CHALLENGE_MAX_HINTS` | `5` | Challenge mode: hints on one question; after that BIKI points to the textbook section and asks the smallest step. BIKI never gives the answer away. The count shown is kept honest by the server (at most +1 per turn) |
| `HISTORY_MAX_MESSAGES` | `8` | Earlier messages of the session given to the rewriter and the tutor (0–40; 0 disables history) |
| `HISTORY_COMPRESSED_CHARS` | `300` | Tutor turns other than the latest are shortened to this many characters |
| `REWRITE_BUDGET_S` | `20` | Part of the request deadline the query rewrite may use (one attempt; minimum 10) |
| `PROVIDER_STARTUP_CHECK` | `true` | Check the Gemini model IDs at API startup (`GET /health/models`) |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per query |
| `RETRIEVAL_MIN_SCORE` | `0.65` | Evidence threshold tau (cosine similarity) for `gemini-embedding-2`, from `scripts.validate_retrieval` (2026-12-08, 36 probes): midpoint of the off-topic maximum (0.612) and the answerable minimum (0.691). Re-derive after changing the embedding model or chunking |
| `RETRIEVAL_EXPANSION_BELOW` | `0.68` | One concept-query call when the student's own words score below this (and no rewrite formed the query) |
| `RETRIEVAL_EXPANSION_PRIMARY_BELOW` | `0.68` | Also one concept-query call when no NCERT chunk of the student's own words reaches this cosine (`-1` disables) |

## Project layout (current)

```
backend/
  app/
    api/health.py          liveness + readiness
    api/students.py        GET /students, GET /students/{id}/sessions
    api/sessions.py        POST /sessions, GET /sessions/{id}, GET+POST /sessions/{id}/messages, GET /sessions/{id}/diagnostics
    api/sources.py         GET /sources/{id}
    api/deps.py            builds the conversation service once per app (503 without GEMINI_API_KEY)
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
    ingestion/embedder.py                  Gemini embeddings (text prefixes, batches of 16, retries, breaker, disk cache)
    ingestion/db_loader.py                 idempotent upsert of sources, chunks and their chunk_embeddings rows
    retrieval/retriever.py                 pgvector cosine search over chunk_embeddings of the configured model
    prompts/                               base_system + mode_learn/challenge/research + format_repair + query_rewrite (versioned by hash)
    schemas/tutor.py                       model output JSON schema, TutorAnswer, diagnostics
    services/provider_http.py              the one retry layer: bounded attempts, backoff, retry-after, deadline, error kinds
    services/gemini_provider.py            Gemini structured generation: retries, 429 retryDelay/quota, cooldown, pacing, model list
    services/generation_router.py          primary -> fallback Gemini model, per-model circuit breakers
    services/rate_limiter.py               client-side requests-per-minute limiter (per model)
    services/gemini_factory.py             builds the router and embedder from one SDK client
    services/model_check.py                startup / script check of the configured model IDs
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
  evaluation/              retrieval_probes.yaml, fixtures/level1_cases.yaml, run_eval.py + scoring.py (M8 benchmark), report.md, results/;
                           level2_cases.yaml + run_level2_eval.py, fixtures/level2_dataset_expected.yaml (Level 2)
  scripts/                 check_providers, validate/import_student_dataset, acquire_sources, ingest, reembed,
                           validate_retrieval, write_source_inventory, ask, chat_demo
  tests/                   config, health, migration, dataset, import, sessions-API, ingestion and
                           knowledge-store, tutor, provider and conversation tests (real Postgres, isolated _test DB; Gemini mocked)
data/reference/02_Student_Interactions.json   supplied dataset (unmodified)
data/raw/, data/processed/                    downloaded sources, chunks, embedding cache (git-ignored)
docs/                      assessment resources and design docs
docker-compose.yml
```

## GCP mapping and approximate cost

| Local | On GCP |
|---|---|
| FastAPI (`uvicorn`) | Cloud Run service from a backend container image |
| React build (`npm run build` → `dist/`) | Cloud Storage bucket + Cloud CDN, or served by the same Cloud Run service |
| PostgreSQL 16 + pgvector (Docker) | Cloud SQL for PostgreSQL with the `vector` extension (same Alembic migrations; an admin may have to enable the extension once) |
| Gemini Developer API with `GEMINI_API_KEY` | The key in Secret Manager, mounted into Cloud Run; or the same models on Vertex AI through `google-genai` with `vertexai=True` and the service account (a change in `services/gemini_factory.py`, not implemented) |
| `backend/.env` | Cloud Run environment variables + Secret Manager; IAM service account instead of personal credentials |
| `data/raw`, ingestion CLI | Cloud Storage bucket; ingestion as a one-off Cloud Run job |

**Approximate cost** (list prices checked on 2026-12-09; verify on the pricing pages before deploying). Measured usage from the Level 1 benchmark (`rag`, 24 answered turns): about 4,000 input and 775 output + thinking tokens per turn.

| Item | Price used | Demo scale (1,000 turns / month) | 100,000 turns / month |
|---|---|---|---|
| Gemini `gemini-3.5-flash-lite` (paid tier) | $0.30 / 1M input, $2.50 / 1M output incl. thinking | ≈ $3 | ≈ $310 |
| Gemini `gemini-embedding-2` | $0.20 / 1M text tokens | < $0.01 (one short query per turn; re-embedding the corpus is a few cents) | ≈ $1 |
| Cloud Run (request-based) | free tier 180,000 vCPU-s, 360,000 GiB-s, 2M requests / month | $0 (≈ 5,000 vCPU-s) | ≈ $10–15 |
| Cloud SQL `db-f1-micro` (shared core, no SLA) | $0.0105 / hour + storage | ≈ $8 + storage | a dedicated-core tier instead, from ≈ $50 |
| Cloud Storage, Secret Manager | | < $1 | < $1 |
| **Total** | | **≈ $12–15 / month** | **≈ $370+ / month** |

The free Gemini tier used for development has per-minute and per-day limits (see the benchmark report); a paid key removes most of the provider errors seen there. Sources: [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing), [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [Cloud Run pricing](https://cloud.google.com/run/pricing), [Cloud SQL pricing](https://cloud.google.com/sql/pricing). Not deployed: the solution runs locally only.

## Deploy to Vercel (optional)

Free hosting: two Vercel projects from this repository (the FastAPI backend as a Python function, the React frontend as a static site) and a free [Neon](https://neon.com) Postgres database, which includes pgvector. The frontend forwards `/api/*` to the backend with a Vercel rewrite, just as the Vite dev proxy does locally, so the backend needs no CORS change. No secret is committed: the Gemini key and the database URL are set only in the Vercel dashboard.

1. **Database (Neon).** Create a project with Postgres 16 or newer, region **AWS US East (N. Virginia)** to match Vercel's default function region (`iad1`): every tutor turn makes several database round trips. Copy the connection string (Dashboard → Connect; the direct one, not "pooled").
2. **Load the schema and data from your machine.** Put the connection string in `backend/.env.neon` as `DATABASE_URL=postgresql://…?sslmode=require` (the file is git-ignored), then:

   ```bash
   cd backend
   set -a; . ./.env.neon; set +a          # PowerShell: $env:DATABASE_URL = "<the string>"
   uv run alembic upgrade head            # creates the vector extension and the tables
   uv run python -m scripts.import_student_dataset
   uv run python -m scripts.acquire_sources
   uv run python -m scripts.ingest        # reuses data/processed/embedding_cache.jsonl: no new embedding calls for unchanged chunks
   ```

3. **Backend project.** Vercel → Add New → Project → import this repository. **Root Directory: `backend`** (Framework preset: FastAPI or Other). Environment variables: `GEMINI_API_KEY`, `DATABASE_URL` (the Neon string), `APP_ENV=production`. Vercel reads `pyproject.toml` / `uv.lock`, Python 3.14 from `.python-version`, and the entry point `vercel_app:app` from `[tool.vercel]`. Check `https://<backend>.vercel.app/health/ready` (database, pgvector and migrations).
4. **Frontend project.** Import the same repository again. **Root Directory: `frontend`** (preset Vite). In `frontend/vercel.json`, replace `REPLACE-WITH-YOUR-BACKEND.vercel.app` in the rewrite destination with the backend's host from step 3 (keep the trailing `/:path*`: the `/api` prefix is removed, as the dev proxy does). No environment variables are needed (`VITE_API_BASE_URL` defaults to `/api`).
5. **Check:** open the frontend URL, pick a student, ask a question in Learn mode.

**Limits.** Vercel Hobby functions run for up to 300 s; a tutor turn is capped at 90 s by `TUTOR_REQUEST_DEADLINE_S`. Neon's free plan has a small storage cap (the knowledge base uses a few MB) and scales to zero when idle, so the first request after a pause is about a second slower. A public deployment spends the Gemini key's quota for anyone who uses it; with a free-tier key, the limit is the daily quota, not money.

## Decisions and limitations

The decisions, with the reason and the evidence for each, are in [docs/architect-review/DECISION_LOG.md](architect-review/DECISION_LOG.md) (D1–D49). The main ones: PostgreSQL + pgvector as the single store (maps to Cloud SQL); Gemini only, with a fallback model and a per-turn request budget; retrieval with the rewritten follow-up **and** the student's own words, interleaved by rank; evidence quoted as data in the prompt; server-side citation and grounding checks; the model is steered by prompts, not fine-tuned.

Known limitations:
- **Free-tier provider limits.** `gemini-3.5-flash-lite` returned 503s and the fallback hit its daily quota during the first benchmark pass; failed turns were rerun and disclosed. Answers are `provider_error` (retryable), never invented.
- **Retrieval gaps.** The first-law passage is sometimes outranked (benchmark CK2), and a vague first message can pass τ (MT4 t1). Two chapters and 10 supplementary pages only.
- **Checks are heuristics.** The grounding check and the benchmark's keyword rubric flag likely problems; a missing warning does not prove an answer correct, and a correct answer can fail a narrow rubric (documented in the report).
- **Dates.** NASA Glenn pages state only a "last updated" date, which is not stored, so their source line shows no date.
- **Frontend tests.** No browser test suite: lint, type check, build, an API-contract test (`tests/test_api_contract.py`) and documented manual checks.
- **No authentication.** Synthetic students only; not for real student data.
- **Level 2.** A verdict is one model judgement with server checks, not a grade; concepts with one or two questions give little evidence; the numeric check does not parse units; the 8 misconception codes cover the two chapters only; the expected outcomes used for the agreement check are mine. Only answers to BIKI's Challenge questions are evaluated live. All 50 dataset answers are evaluated (2026-12-09): agreement with my expected outcomes is 46/50 on verdict, 47/50 on reasoning and 49/50 on misconception code; in 4 of the 5 disagreements the evaluator was stricter than I was about the "explain" part of the question. The 6 Level 2 benchmark cases all pass. See [docs/LEARNING_INTELLIGENCE.md](LEARNING_INTELLIGENCE.md#limitations).

## Migration notes

- The baseline migration (`0001_initial`) creates the `vector` extension itself (`CREATE EXTENSION IF NOT EXISTS vector`). Locally the Docker database user is a superuser, so no manual step is needed.
- **Managed PostgreSQL (e.g. Cloud SQL for PostgreSQL):** the application role may not be allowed to create extensions. An administrator may need to enable `vector` once before running `alembic upgrade head`. The exact role and flag requirements are *to verify against current Cloud SQL docs in Milestone 9*.
- Managed services may ship an older `pgvector` than the local 0.8.x. The schema uses only `vector(n)`, `vector_cosine_ops` and HNSW, so avoid relying on 0.8-only features. The version available on Cloud SQL is *to verify in Milestone 9*.
- `0003_chunk_embeddings` adds the `chunk_embeddings` table and makes the legacy Gemini columns of `knowledge_chunks` nullable; it changes no data. Its downgrade drops `chunk_embeddings` and restores `NOT NULL` on the legacy columns (it fails, rather than deleting anything, if a chunk without a legacy vector was added since). The legacy columns still hold the original `gemini-embedding-2` vectors.
- See [docs/TECHNICAL_ARCHITECTURE.md §13](TECHNICAL_ARCHITECTURE.md) for the full GCP mapping.

## Troubleshooting

- **`Database is not configured: set DATABASE_URL, or set POSTGRES_…`**: copy `.env.example` to `.env`.
- **Tests fail with "Cannot reach PostgreSQL for tests"**: run `docker compose up -d` and wait until `docker compose ps` shows `healthy`.
- **`password authentication failed for user ...`** (from Alembic, the API or the tests): the `.env` credentials differ from the ones the volume was initialised with. Either put the original values back in `.env`, or, **if the local data is disposable**, recreate the volume with the new values: `docker compose down -v && docker compose up -d`, then `uv run alembic upgrade head`. `down -v` deletes all local database data.
- **`/health/ready` returns `migrations_not_applied`**: run `uv run alembic upgrade head` in `backend/`.
- **Port 5433 already in use**: another local Postgres is bound to it. Change the host port in `docker-compose.yml` and `POSTGRES_PORT` together.
- **`uv sync` fails with "failed to hardlink file … incompatible hardlinks"** (Windows, project inside OneDrive or another synced folder): run `$env:UV_LINK_MODE = "copy"; uv sync --frozen` (PowerShell) or `UV_LINK_MODE=copy uv sync --frozen` (bash).
- **Ingestion stops with `429 rate_limited` / "circuit breaker open"** (free-tier embedding limit per minute): wait a minute and run `uv run python -m scripts.ingest` again; finished chunks are kept and only the rest is embedded.
