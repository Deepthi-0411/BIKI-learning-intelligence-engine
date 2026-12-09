# B.I.K.I. Academic AI — Project Context

> Raw result files from the retired Groq / Cohere period and superseded early runs were removed from `backend/evaluation/results/` on 2026-12-09 (D49). File names below that no longer exist are in Git history at commit `b4a15c1`.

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
             grounded prompt → GenerationRouter → student dataset validate/import
                             validate JSON + citations
        │                            │                              │
        └──────────────> PostgreSQL 16 + pgvector (Docker) <────────┘
                                     │
             Gemini API: generation (primary + fallback model) · embeddings
```

| Layer | Choice |
|---|---|
| API | FastAPI + Uvicorn, Pydantic v2, error envelope `{error:{code,message,request_id}}`, `X-Request-ID` on every response |
| Database | PostgreSQL 16 + pgvector 0.8.7 in Docker (`pgvector/pgvector:pg16`, port **5433**, localhost only), SQLAlchemy 2 (sync) + psycopg 3, Alembic |
| Generation model | `GenerationRouter` over Gemini models (`google-genai` SDK, SDK retries off): `GEMINI_MODEL` (`gemini-3.5-flash-lite`) first, `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash`) on transient failure or while the primary's breaker is open; client-side RPM pacing, 429 `retryDelay`/daily-quota cooldowns. Groq/OpenAI/Cohere removed 2026-12-08 (D30 below) |
| Embeddings | `gemini-embedding-2`, **768 dims** (`GEMINI_EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`), prefixes `title: … \| text: …` / `task: search result \| query: …`, in `chunk_embeddings` (HNSW cosine). The 118 vectors were reused from the legacy `knowledge_chunks` column (verified identical, no re-embedding); rows of the earlier Cohere model remain in `chunk_embeddings`, unused |
| Parsing | PyMuPDF (PDF), BeautifulSoup + lxml (HTML) |
| Orchestration | Plain Python services, no agent framework |
| Tooling | `uv` (Python 3.14), pytest, ruff; npm/Vite for the frontend (M7) |

**Database tables:**
- `sources`, `knowledge_chunks` (text and citation fields; legacy Gemini vector(768), nullable), `chunk_embeddings` (one vector(768) per chunk and embedding model): the academic knowledge base.
- `students`, `sessions` (`origin` = imported | live), `messages`: conversations.
- `assessment_interactions`: the supplied student dataset, kept separate from the knowledge base and from live messages, and never embedded.
- Level 2 tables are designed in architecture §7 but not created yet.

Migrations: `0001_initial`, then `0002_source_metadata`, which adds `sources.metadata` JSONB, then `0003_chunk_embeddings` (provider migration; applied to the development DB on 2026-12-07).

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
- **Basic retriever:** `app/retrieval/retriever.py` does pgvector cosine top-K (hybrid with full-text search since 2026-12-08), filters by category or source, and refuses to mix embedding configurations.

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
- **Live (`scripts/chat_demo.py`, Gemini):** five runs, reports `evaluation/results/m6_chat_demo_20261207T*.json`. Verified live: rewritten follow-ups, turn 3 vacuum/thrust evidence, mode differences, and with the final retrieval code turn 4 ISRO evidence cited. Not verified: a full run answered end to end with the final code. The last run got 503 on 20 of 21 generation requests plus one 429, which was provider availability (details in the roadmap, M6).

### Gemini-only consolidation (2026-12-08) ◐ (branch `claude/biki-engine-handover-68dafa`, uncommitted; awaiting owner approval)

- **Why:** owner instruction: fix the generation rate-limit failures and return to the initial plan (Gemini for multi-turn generation, Gemini embeddings; no Groq, OpenAI or Cohere). Log D29–D32.
- **What:** `gemini_provider.py` (bounded retries, `RetryInfo.retryDelay`, per-day `QuotaFailure` → `quota_exhausted` + ≥ 15 min cooldown, long retryDelay → cooldown, client-side RPM limiter), `generation_router.py` (primary → fallback Gemini model, per-model breaker 2 failures / 120 s; local refusals never trip it), thinking caps (answers `low`, helpers `minimal`), `GeminiEmbedder` with the M4 prefixes, `reembed --from-legacy` (reuse + spot check), τ 0.65, concept-query trigger 0.68.
- **Tests:** 280 passed, 4 skipped; ruff clean. `tests/conftest.py` pins model/retrieval settings via environment variables (no `.env` leakage).
- **Live:** `provider_check_20261208T150425Z` pass (fallback model 503 at that moment, WARN); `m6_chat_demo_20261208T150614Z` all 7 turns answered, 9/9 checks (first complete Gemini run).
- **Per-turn request budget (D33, uncommitted):** `TUTOR_MAX_GENERATION_REQUESTS=4` caps generation requests per turn (was up to 10 with transient failures); helpers only when the answer keeps a request; no retry/fallback/repair past it. 296 passed, 4 skipped.
- **Precise, mode-adapted answers (D34, uncommitted):** precision rules and a fixed shape per mode in the prompts; `grounding_check.py` warnings; concept query also on a weak NCERT match and after a failed rewrite. Live 11 turns: answered 9 → 10, mode-shape warnings 7 → 0, Challenge verdict line added; a law cited to NASA beside NCERT remains (Q4). 314 passed.
- **Open:** τ needs a held-out probe set; FTS weight re-check on Gemini; concept query not exercised live; knowledge-base scope (momentum chapters, separate supplementary collection). Details: `docs/IMPLEMENTATION_ROADMAP.md`.

### Provider migration (Gemini → Groq + Cohere; OpenAI fallback added 2026-12-08) — superseded by the Gemini-only consolidation above; kept as history

- **Why:** owner's migration brief, 2026-12-07 (decisions D16–D20 in `docs/architect-review/DECISION_LOG.md`).
- **Generation:** `services/generation_router.py` routes Groq `openai/gpt-oss-120b` to OpenAI `gpt-6-luna` after transient failure; each uses `httpx`, strict `json_schema`, bounded provider-specific retries and cooldowns. One repair is attempted before switching providers. Prompts, modes, the τ gate and citation checks are unchanged.
- **Embeddings:** `ingestion/embedder.py`, Cohere `embed-v5.0-fast`, 768 dims, `search_document` for chunks (same `title: … | text: …` text as before), `search_query` for questions (the Gemini query prefix is gone), `truncate=NONE`, batches of 96, L2-normalised, cache keyed by model, dimension, input type and text.
- **Retries:** `services/provider_http.py` is the one retry layer for both providers (httpx; `google-genai` removed): bounded attempts, backoff with jitter, 429 waits for `retry-after` up to 10 s, deadline-aware; auth / 404 / 400 never retried. Breaker and request deadline as before.
- **Storage:** migration `0003_chunk_embeddings`; `scripts/reembed.py` re-embeds the stored chunks (no re-parsing), validates every vector before one transaction, and verifies count, dimension and content hashes. Retrieval reads only the configured model's rows and refuses when they are missing, of the wrong dimension or incomplete.
- **Tests:** provider routing and OpenAI client tests are mocked (`tests/fakes.py`: MockGroq, MockOpenAI, MockCohere). The live OpenAI smoke check currently returns `401 expired_secret_key`; replace the key in `backend/.env` to verify the real fallback.
- **Live:** Groq live check (`groq_live_check_20261207T184932Z.json`; evidence = 3 stored chunks chosen by fixed text match, because retrieval needs Cohere): model listed; Learn, Challenge and Research each returned schema-valid strict JSON (`answered`, 2.3–2.5 s, one attempt), Challenge withheld the answer (`awaiting_student_attempt=true`, hint 1), every citation resolved to a stored chunk; the rewriter turned "How can it work without air?" into "rocket propulsion without air". The key's tier allows **8,000 tokens per minute**; one answer uses about 3,300–3,700 tokens, so a second answer within a minute got 429 with `retry-after` 19–22 s, above `GROQ_RATE_LIMIT_MAX_WAIT_S` (10 s), and failed at once as `rate_limited` (`groq_live_check_20261207T184634Z.json`). GPT-OSS's `【E1】` / `[[E1]]` citation markers are now normalised before the citation check.
- **Full live verification (both keys, 2026-12-07):** migration 0003 applied; 118/118 chunks re-embedded and verified, `knowledge_chunks` unchanged (row digest); baseline recall@5 1.0 (hit@1 0.92 vs Gemini 1.0); τ re-derived as **0.30** (Cohere scores are lower and answerable/off-topic overlap by 0.001); full M6 rocket chain answered with ISRO evidence cited at turn 4; Challenge withholds, Research answers. Open: the "bus stops suddenly" inertia question finds no inertia chunk (probe P28, recall over 28 probes 0.964); one intermittent Groq 400 in Learn mode; Groq 8,000 tokens/min. Details in the roadmap.
- **Note:** the 118 chunks are the whole curated corpus (NCERT + NASA + ISRO), not NCERT only.
- **Post-migration fixes (2026-12-08; decisions D22–D26 in `DECISION_LOG.md`):**
  - *Hybrid retrieval* (`retrieval/retriever.py`): per query, cosine top-20 + PostgreSQL full-text top-20 (tsvector computed per query, no index, no migration), weighted RRF (k 60, vector 1.0, FTS 0.3); τ = 0.30 still gates on cosine; original and rewritten queries interleaved and de-duplicated as before. All `RETRIEVAL_*` settings in `.env.example`.
  - *Concept query* (`services/query_expander.py`, `prompts/query_expand.md`): when the student's own words score below 0.45 and no conversation rewrite formed the query, one Groq call names the textbook concepts (`{in_scope, query}`); out-of-scope questions add nothing. Fixes P28 (bus inertia) without lowering τ.
  - *Groq 400*: confirmed live as `invalid_request_error` / `json_validate_failed` (strict-schema validation of the model's output). Gets exactly one repair (from `failed_generation`, or a regeneration when it is empty), deadline-checked; every other 400 is still never retried. Safe error bodies (code, type, param, redacted message) are recorded per attempt; key formats and the organisation ID are redacted.
  - *429*: a retry-after above 10 s starts a cooldown on the shared Groq client; later calls wait only if the rest fits 10 s and the deadline, otherwise fail `rate_limited` without sending a request. Rate-limit headers and waits recorded per attempt.
  - *`[claim: …]` leaks*: removed from every student-facing field with a warning; the prompt says the claim belongs only in `citations`. Spaced markers `[ E1 ]` normalised.
  - *Retrieval (28 answerable + 5 off-topic probes, evidence as served):* cosine only recall@5 0.964 / MRR 0.929 / P@5 0.629; hybrid + concept query recall@5 **1.000** / hit@1 0.964 / MRR 0.982 / P@5 0.621 (`retrieval_evidence_20261208T020306Z`). All off-topic probes `out_of_scope`; O05 (Ohm's law) still passes τ at 0.308.
  - *Live 2026-12-08:* P28 bus inertia, a bus-start variant (400 `json_validate_failed` → repaired), Newton 3, rocket in vacuum, ISRO (Research) and distance answered with resolving citations; the P02, Ohm's-law, bus Challenge/Research answers and the M6 chain were not run (Groq daily token limit). Details in the roadmap.
  - *Groq limit found:* besides 8,000 tokens/min, the on_demand tier has **200,000 tokens/day** (not in the response headers); a day of live testing hit it (429, retry-after up to ~30 min).

---

## 4. Pending tasks

### Finish the Gemini-only consolidation
- Owner review of D29–D32 (Gemini-only, rate-limit hardening, thinking caps, τ 0.65), then commits (not pushed).
- Owner review of D33 (per-turn generation request budget, default 4) and D34 (precise, mode-adapted answers), then commit. The D34 live runs used the budget: no turn was cut short.
- Held-out probe set for τ; re-evaluate `RETRIEVAL_FTS_WEIGHT` on Gemini (0 / 0.1 / 0.3).
- Knowledge-base scope decision: add the previous NCERT edition's chapters for momentum / conservation of momentum? Separate supplementary collection field?
- Removing the legacy vector columns (and the unused Cohere rows in `chunk_embeddings`) needs its own migration and owner approval.

### Close M6
- Owner review of the M6 changes, then commits on `m6/multi-turn` (not pushed).
- Done 2026-12-08 on Gemini: `m6_chat_demo_20261208T150614Z` answered all seven turns (9/9 checks).
- Known limitations to decide on or record:
  - A failed reply is left out of history, so a follow-up sent after a failure (without retrying it) has no context.
  - The row lock and a pooled DB connection (pool 5 + overflow 5) are held for the whole model call (up to the 90 s deadline), which limits concurrent turns to about 10 per process.
  - The 429's quota IDs are not stored in diagnostics, so a per-minute limit vs. another quota can't be told apart afterwards; an attempt with no response is logged as `no_response`, not as timeout vs. connection error.
  - The rewrite call's attempts are recorded in `diagnostics.rewrite`, not in `diagnostics.attempts`.
  - The named-example rule is a prompt rule only; the server checks citation IDs, not whether the evidence supports each claim.
  - `session_closed` (409) has no test, and no endpoint closes a session yet.
  - `scripts.chat_demo` leaves its live sessions ("M6 demo: …") in the development database.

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
| D22 | Multi-provider generation failover was deferred by the owner (2026-12-07). | Reopened by D29 to add OpenAI as the secondary provider. |
| D23 | M6 idempotency: student message committed first, row locked for the turn, final replies replayed, failed replies updated in place. | A failure never loses input, a resend never duplicates, two concurrent requests never generate twice. |
| D24 | M6 retrieval searches the rewrite and the student's own words and interleaves them by rank (each cut at τ). | Measured live: a score-ranked merge let the rewrite's topic push out what the message names (ISRO). τ, model and vectors unchanged. |
| D25 | Failed replies are excluded from history. | A retry never sees its own failed attempt; the cost is lost context for a follow-up after a failure. |
| D26 | (2026-12-07, owner's migration brief) Generation on Groq `openai/gpt-oss-120b`, embeddings on Cohere `embed-v5.0-fast` (768 dims). Cohere vectors in a new `chunk_embeddings` table, Gemini vectors kept untouched until the Cohere retrieval is validated. One own httpx retry layer. Supersedes D4, D5, D17, D20, D21's SDK details. | Owner decision. Reversible: the old vectors stay, the migration has a tested downgrade. τ = 0.67 is provisional until re-derived on the new vectors. |
| D27 | (2026-12-08) Hybrid retrieval (cosine + full-text, weighted RRF) plus a concept query for weak first-turn questions; τ unchanged. Log D22–D23. | Fixes everyday-wording recall (P28) without lowering τ or re-embedding; P@5 trade-off measured. |
| D28 | (2026-12-08) Groq `json_validate_failed` 400 gets one repair; other 400s never retried. 429 cooldown on the shared client. `[claim: …]` stripped. Log D24–D26. | Cause confirmed live; bounded calls; no doomed requests during a long rate limit. |
| D29 | (2026-12-08) Groq remains primary; OpenAI `gpt-6-luna` is configurable secondary. Transient failover, provider-specific cooldowns, one repair then one alternate-provider attempt. | Uses existing `httpx` infrastructure and preserves Cohere embeddings, retrieval, prompts, modes and citations. |
| D30 | (2026-12-08) Gemini-only: Gemini models for generation (primary + fallback model) and `gemini-embedding-2`; Groq/OpenAI/Cohere removed; stored vectors reused; RPM pacing, 429/quota cooldowns, per-model breakers; τ 0.65. Log D29–D32. | Owner instruction; the free-tier failures were 503 overload and 429s, which a second Gemini model with its own quota plus pacing addresses without a second provider. Live demo 7/7 answered. |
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
    ├── alembic/versions/0001_initial_schema.py, 0002_source_metadata.py, 0003_chunk_embeddings.py
    ├── app/
    │   ├── main.py                    app factory, request-ID middleware, routers
    │   ├── api/                       health.py, students.py, sessions.py, errors.py
    │   ├── core/                      config.py, constants.py (768), errors.py, logging.py
    │   ├── database/session.py
    │   ├── models/                    assessment.py, conversation.py, knowledge.py, base.py
    │   ├── schemas/                   health.py, sessions.py, student_interaction.py
    │   ├── services/session_service.py   ownership checks, live sessions, timelines, get_writable_session
    │   ├── services/gemini_provider.py, generation_router.py, rate_limiter.py, gemini_factory.py, generation_types.py, provider_http.py, model_check.py, prompt_builder.py, response_validator.py, citation_validator.py, tutor_service.py, query_expander.py (concept query)
    │   ├── schemas/tutor.py           model output schema, TutorAnswer, diagnostics
    │   ├── ingestion/
    │   │   ├── sources_manifest.yaml  the 12 curated sources (committed provenance)
    │   │   ├── manifest.py, acquire.py, pdf_parser.py, html_parser.py, cleaner.py, units.py
    │   │   ├── chunker.py, embedder.py, db_loader.py, pipeline.py
    │   │   └── student_dataset_loader.py, student_dataset_importer.py
    │   ├── retrieval/retriever.py     cosine + full-text search fused by RRF, τ gate, interleaving (select_evidence)
    │   └── prompts/                   base_system.md, mode_learn/challenge/research.md, format_repair.md, query_rewrite.md, query_expand.md
    ├── scripts/
    │   ├── check_providers.py, validate_student_dataset.py, import_student_dataset.py
    │   └── acquire_sources.py, ingest.py, reembed.py, validate_retrieval.py, write_source_inventory.py, ask.py, chat_demo.py
    ├── evaluation/                    retrieval_probes.yaml, results/ (JSON reports); M8 benchmark later
    └── tests/                         conftest.py (isolated <db>_test database), fakes.py (MockGemini: scripted SDK client),
                                       health, config, migrations, provider scripts, student dataset, import,
                                       sessions API, ingestion, knowledge store, tutor, gemini client, router, rate limiter,
                                       embedding reliability, conversation, hybrid retrieval; live/ (opt-in)
```

## 7. Commands (from `backend/`, with Docker running)

```bash
uv sync
uv run alembic upgrade head                        # -> 0003_chunk_embeddings
uv run python -m scripts.validate_student_dataset
uv run python -m scripts.import_student_dataset
uv run python -m scripts.check_providers           # needs GEMINI_API_KEY in backend/.env
uv run python -m scripts.acquire_sources           # downloads the 12 manifest sources
uv run python -m scripts.ingest --dry-run          # parse + chunk only -> data/processed/chunks.jsonl
uv run python -m scripts.ingest                    # embed (gemini-embedding-2) + load (re-run if a 429 interrupts)
uv run python -m scripts.reembed --from-legacy     # existing DB: reuse stored Gemini vectors + spot check (--dry-run first)
uv run python -m scripts.validate_retrieval        # recall@5 / tau on the probes (--sweep 300 400 500)
uv run python -m scripts.write_source_inventory    # regenerate docs/SOURCE_INVENTORY.md
uv run python -m scripts.ask "question" --mode learn   # one grounded answer (real Gemini)
uv run python -m scripts.chat_demo --pause-s 3     # M6 rocket chain + three modes (real models, creates live sessions)
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000   # Swagger at /docs
uv run pytest -q && uv run ruff check .
```

## 8. Git state at this snapshot

- `master`: M1–M5, latest `ded939f` (M5 fast-forwarded). Not pushed.
- `m6/multi-turn`: M6 in `88f74ee` (code + tests), `4544a71` (demo + reports), `f402995` (docs). Not merged, not pushed.
- `migrate/cohere-groq`: provider migration committed (`b04d2f6`, `23becd7`, `74b03dc`, `31c3e29`). Not pushed.
- `claude/biki-engine-handover-68dafa` (worktree): from `31c3e29`; the Gemini-only consolidation is uncommitted (awaiting owner approval). Not pushed.
- `m3/student-dataset`, `m4/academic-ingestion`, `m5/rag-gemini`: merged; can be deleted.
- The dev database is at `0003_chunk_embeddings`: 118 chunks; `chunk_embeddings` holds 118 `gemini-embedding-2` vectors (searched) and the 118 earlier Cohere vectors (unused); the original Gemini vectors are still in `knowledge_chunks`. It also holds the live sessions created by `scripts.chat_demo` (M6, migration and Gemini-only runs).
