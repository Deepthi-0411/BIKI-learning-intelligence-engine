# Implementation Roadmap

> Raw result files from the retired Groq / Cohere period and superseded early runs were removed from `backend/evaluation/results/` on 2026-12-09 (D49). File names below that no longer exist are in Git history at commit `b4a15c1`.

Ordering principle: **build the foundation that can be verified without external services first** (DB, dataset, APIs). After that come the marks-heavy AI parts (retrieval at 15 marks, multi-turn at 20), then the UI at 5 marks. Level 2 starts only after the Level 1 acceptance checklist passes.

Status legend: ☐ not started · ◐ in progress · ☑ verified

## Prerequisites (owner: user)
| Item | Needed by | Status |
|---|---|---|
| Docker Desktop running (`docker info` succeeds) | M2 | ☑ running; `postgres` healthy (2026-12-07) |
| `GEMINI_API_KEY` in `backend/.env` | Generation and embeddings (Gemini only since D29) | ☑ set; free tier (per-minute and per-day limits) |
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

## M6 — Multi-turn engine & modes ☑ (closed 2026-12-09: the demo chain and the three modes verified live in the M8 benchmark, MT1 5/5 on the final prompts)
**Files:** `services/history_service.py`, `services/query_rewriter.py`, `services/conversation_service.py`, `services/source_service.py`, `api/sessions.py` (`POST /sessions/{id}/messages`, `GET /sessions/{id}/diagnostics`), `api/sources.py` (`GET /sources/{id}`), `api/deps.py`, `prompts/query_rewrite.md`, `scripts/chat_demo.py`, `tests/test_conversation.py`. Deviation: the planned `api/messages.py` was not needed; the message routes live in `api/sessions.py`.
**Done when:**
- The rocket demo chain (Newton 3 → rockets → "without air?" → "ISRO example") retrieves the right evidence at each turn. Verified by logs and by a scripted real-model run.
- The three modes show observably different behaviour on the same question (Challenge doesn't reveal the answer first).
- Isolation is tested across two live sessions of the same student and across students.
- Retry with the same `client_message_id` doesn't duplicate messages.

**State on 2026-12-07.**

Automated (scripted Gemini over the real SDK transport, real Postgres `_test` database): 205 passed, 3 skipped (opt-in live suite), ruff clean. `tests/test_conversation.py` has 25 tests. They cover idempotency (replay with no model call, key conflict 409, retry in place after `provider_error`, a concurrent request on the same key gets 409 `message_in_progress`), access (imported 409, other student 403, unknown 404), 6 invalid bodies (422), 503 without a key, rewrite (used for retrieval, `self_contained`, fallback on provider error and on invalid JSON), isolation across sessions and students, history (failed turns skipped, compression, bound), quoted injection in history, mode instructions and Challenge state carry-over, interleaved retrieval (both lists represented, one batched embedding request), and the diagnostics and sources endpoints.

Live runs (`scripts.chat_demo`, `gemini-3.5-flash-lite`; reports in `backend/evaluation/results/`):

| Report | Code state | Outcome |
|---|---|---|
| `m6_chat_demo_20261207T130422Z` | rewrite only | 6 of 7 turns `provider_error` (503 on every attempt) |
| `m6_chat_demo_20261207T130651Z` | rewrite only | Turns 2–4 answered with history. Turn 4's rewrite ("ISRO rocket launch example Newton's Third Law of Motion space") retrieved **no ISRO evidence**. Turn 1 and Challenge 503 |
| `m6_chat_demo_20261207T131204Z` | rewrite + own words, merged by score | **All 7 turns answered.** Turn 3 cited NASA vacuum/thrust evidence. Challenge waited for the student's attempt; Learn and Research did not. Turn 4 still had **no ISRO evidence** (the rewrite's NCERT chunks at 0.77 outranked the own-words ISRO chunks at 0.66–0.70), and the answer named "LVM3" without evidence for it |
| `m6_chat_demo_20261207T131613Z` | rewrite + own words **interleaved by rank**; named-example grounding rule | 5 of 7 answered. **Turn 4 retrieved 3 ISRO chunks and cited 2** (its rewrite had fallen back after a 503). Turn 2 and Research 503 |
| `m6_chat_demo_20261207T142011Z` | same | 0 of 7: 20 generation requests got 503, one got 429 (`RetryInfo` 19 s), one got no response. Embedding and retrieval succeeded |

Verified: conditions 3 and 4 (automated); modes differ live (131204Z); turn 3 vacuum/thrust evidence live (131204Z, 131613Z); turn 4 ISRO evidence and citation live with the final retrieval code (131613Z).
**Not verified:** all four chain turns and all three modes answered in one run with the final code; the rewriter (rather than its fallback) producing turn 4's query with the final code; the named-example rule when no ISRO evidence is present (prompt rule, not checked by the server).

Generation failures: the requests reached Google and received structured 503 UNAVAILABLE responses within 0.4–1.6 s (`Server-Timing`). The same prompts (same `prompt_version`, same evidence) succeeded in the run an hour earlier, in one case on the third attempt after two 503s within the same call, so the failures do not depend on the request. They are provider availability for `gemini-3.5-flash-lite` at that time, not configuration. Retries stayed within 3 attempts per call; the 429 was classified `rate_limited` (no per-day quota ID) and not waited because 19 s > `GEMINI_RATE_LIMIT_MAX_WAIT_S`. It came after about 17 generation requests in 50 s (retries included); a per-minute limit is plausible but unconfirmed, because quota IDs are not stored in diagnostics.

Open limitations: see `project_context.md` §4 (M6).

## Provider migration (Gemini → Groq + Cohere) — superseded by the Gemini-only consolidation below (D29); kept as history (commits `b04d2f6`–`31c3e29`)
**Why:** owner's migration brief (2026-12-07). Generation: Groq `openai/gpt-oss-120b`. Embeddings: Cohere `embed-v5.0-fast`, 768 dims. Decisions D16–D20 in `docs/architect-review/DECISION_LOG.md`.
**Files:** `services/provider_http.py` (new, the one retry layer), `services/groq_client.py` (new), `services/model_check.py` (new), `ingestion/embedder.py` (Cohere), `alembic/versions/0003_chunk_embeddings.py` (new), `models/knowledge.py` (`ChunkEmbedding`), `retrieval/retriever.py`, `ingestion/db_loader.py`, `core/config.py`, `services/tutor_service.py`, `services/query_rewriter.py`, `services/deadline.py`, `api/deps.py`, `main.py`, `schemas/tutor.py`, `schemas/health.py`, `scripts/reembed.py` (new), `scripts/check_providers.py` (new), `scripts/{ask,ingest,chat_demo,validate_retrieval}.py`, `evaluation/retrieval_probes.yaml` (P26, P27 added and marked `added:`). Removed: `services/gemini_client.py`, `services/http_trace.py`, `scripts/check_gemini.py`, `scripts/diagnose_gemini.py`, the `google-genai` dependency. Tests: `tests/fakes.py` (MockGroq, MockCohere), `test_groq_client.py` (replaces `test_gemini_reliability.py`), `test_provider_scripts.py` (replaces `test_check_gemini.py`), `tests/live/test_live_providers.py`, and the existing suites ported.
**Done when:**
- `scripts.check_providers` passes with both keys (Groq model listed, strict-JSON generation, Cohere model supports embed, 768-dim document and query vectors).
- `alembic upgrade head` (0003) applied; `scripts.reembed` stores and verifies one 768-dim Cohere vector for each of the 118 chunks, with the Gemini vectors still present.
- `scripts.validate_retrieval` on the Cohere vectors: τ re-derived, recall@5 and the M6 probes (Newton 3, rocket propulsion, vacuum thrust, ISRO example, paraphrased wording) compared with the Gemini baseline `retrieval_database_20261207T084817Z.json`.
- `scripts.chat_demo`: the rocket chain and the three modes on Groq, citations resolving to stored chunks; latency and failures recorded.

**State on 2026-12-07.** Automated: 223 passed, 3 skipped (opt-in live suite), ruff clean; every provider test is **mocked** (real clients, scripted HTTP).

Groq live check (`groq_live_check_20261207T184932Z.json`; evidence = 3 stored chunks chosen by fixed text match, because retrieval needs Cohere): model listed; Learn, Challenge and Research each returned schema-valid strict JSON (`answered`, 2.3–2.5 s, one attempt), Challenge withheld the answer (`awaiting_student_attempt=true`, hint 1), every citation resolved to a stored chunk; the rewriter turned "How can it work without air?" into "rocket propulsion without air". The key's tier allows **8,000 tokens per minute**; one answer uses about 3,300–3,700 tokens, so a second answer within a minute got 429 with `retry-after` 19–22 s, above `GROQ_RATE_LIMIT_MAX_WAIT_S` (10 s), and failed at once as `rate_limited` (`groq_live_check_20261207T184634Z.json`).

The live run also showed GPT-OSS writing inline citations as `【E1】` and `[[E1]]`, which the citation validator did not recognise (an invented `【E9】` would have reached the student). Fixed in `citation_validator.py` (markers normalised to `[E1]` before the check, other `【…】` markers removed with a warning) and covered by `test_gpt_oss_citation_marker_variants_are_normalised_and_checked`.

**Live verification (2026-12-07, both keys).** Reports in `backend/evaluation/results/`:
- `provider_check_20261207T190137Z`: Groq model listed, strict-JSON generation, Cohere model supports embed, 768-dim document and query vectors. All pass.
- Migration `0003` applied to the development DB. `reembed_20261207T190159Z`: 118 of 118 chunks embedded (2 API calls, 2.4 s, 38,538 billed tokens), 768 dims, unit length, all distinct, content hashes match; 118 Gemini vectors kept. A digest of every `knowledge_chunks` column was identical before and after.
- `retrieval_database_20261207T190233Z` / `…191403Z`: on the 25 baseline probes recall@5 1.000 (Gemini 1.000), hit@1 0.920 (1.000), MRR@5 0.960 (1.000), P@5 0.640 (0.680). Score scale differs: answerable best 0.307–0.716 (Gemini 0.730–0.832), off-topic 0.093–0.308 (0.507–0.612). Not separable: P02 (paraphrase of distance vs displacement) 0.307 vs O05 (Ohm's law) 0.308. **τ set to 0.30**: no answerable probe refused, Ohm's law admitted (live, the model then returned `insufficient_evidence`). Kept at 0.67, Cohere would have refused 24 of 27 answerable probes.
- **Regression found live:** "Why do passengers lurch forward when a moving bus stops suddenly?" (answered with Gemini) retrieves no inertia chunk on Cohere (best 0.276, a bus-acceleration example). Added as probe P28: recall@5 over all 28 answerable probes 0.964.
- `cohere_groq_single_turn_20261207T190740Z`: Newton 3, rocket, vacuum, ISRO example and the P02 paraphrase answered with citations resolving to stored chunks; Ohm's law `insufficient_evidence`.
- `m6_chat_demo_20261207T191311Z`: **all four rocket-chain turns answered** (first full chain on any provider): turns 2–3 rewritten with history, turn 3 NASA vacuum/thrust evidence, turn 4 retrieved 5 ISRO chunks and cited 2. The three-mode question was the bus question above: `insufficient_evidence` in every mode, so the demo's Challenge check failed (exit 1).
- `cohere_groq_modes_20261207T191537Z` (question P13): Challenge withheld the answer (`awaiting_student_attempt`, hint 1), Research answered with 3 resolved citations; **Learn got an intermittent HTTP 400 from Groq** (`bad_request`, not retried; error code not captured; a re-run answered). Groq documents a 400 when strict-schema generation fails; that cause is unconfirmed.
- `tests/live` with `RUN_LIVE_PROVIDERS=1`: 3 passed.
- Latency: Cohere query embedding 430–480 ms (uncached), retrieval 9–90 ms, Groq generation 2.2–3.5 s, answered turns 2.2–4.0 s in total. Groq tier: 8,000 tokens/min (≈ 2 answers/min).

**State on 2026-12-08.** Automated: 276 passed, 3 skipped (opt-in live suite), `ruff format --check` and `ruff check` clean. New tests: `tests/test_hybrid_retrieval.py` (19; full-text, RRF, the concept query, bus/Newton 3/rocket vacuum/ISRO/paraphrase/Ohm's-law cases on a test corpus), schema repair, safe error bodies, cooldown and claim stripping in `test_groq_client.py` / `test_tutor.py`.

**Open items of 2026-12-07 and what happened to them (2026-12-08, decisions D22–D26 in `DECISION_LOG.md`):**
1. *Scenario-wording recall (P28)* — **fixed** without lowering τ or re-embedding: hybrid retrieval (cosine + PostgreSQL full-text, weighted RRF, `retriever.select_evidence`) plus a concept query for weak first-turn questions (`services/query_expander.py`). Probes (28 answerable, 5 off-topic, evidence as served): cosine only recall@5 0.964 / hit@1 0.893 / MRR 0.929 / P@5 0.629 (`retrieval_evidence_20261208T021410Z`); hybrid only 0.964 / 0.929 / 0.946 / 0.579 (`…020119Z`); hybrid + concept query **1.000 / 0.964 / 0.982 / 0.621** (`…020306Z`). Every off-topic probe was judged `out_of_scope`; O05 (Ohm's law) still passes τ on cosine (0.308), as before.
2. *Groq rate limits* — the 429 path now records rate-limit headers and waits per attempt, and a long retry-after starts a cooldown on the shared client so no doomed requests are sent. **New finding:** the on_demand tier also has **200,000 tokens per day** (not reported in the headers; seen in the 429 message). A day of evaluation runs exhausted it (retry-after up to ~29 min). Unresolved: a paid tier, or paced/limited live use.
3. *The intermittent Groq 400* — **cause confirmed** (`groq_400_repro_20261208T022040Z`: 1 of 26 strict-schema generations, Research mode): `invalid_request_error` / `json_validate_failed`, the model's output failed Groq's schema validation. It now gets the one repair (from `failed_generation`, or a regeneration when that is empty), deadline-checked; every other 400 is still not retried. Seen and repaired live (bus-start question below).
4. *`[claim: …]` in the answer* — **fixed**: stripped from every student-facing field with a `claim_annotation_removed` warning, and the prompt says the claim belongs only in `citations`. Spaced `[ E2 ]` markers (seen live) are normalised.
5. *Legacy Gemini vectors* — unchanged (still present; removal needs its own migration and owner approval).

**Live (2026-12-08):**
- `hybrid_single_turn_20261208T022811Z` answered six questions, with citations resolving to stored chunks and no claim leak:
  - P28 bus inertia (via the concept query; NASA Newton's-laws and NCERT inertia evidence; 5.7 s);
  - bus-start variant (Groq 400 `json_validate_failed`, then repaired from `failed_generation`, then answered; 8.4 s);
  - Newton 3 (3.0 s), rocket in vacuum (2.8 s), ISRO example in Research (6.2 s), distance vs displacement (3.2 s).
- The remaining four questions (P02 paraphrase, Ohm's law, bus in Challenge, bus in Research) hit the daily token limit in that run and in the re-runs `…023311Z` and `…030626Z`. The cooldown sent no generation request for them.
- What `…030626Z` still shows at the retrieval step:
  - the concept query lifted P02's best cosine from 0.307 to 0.619;
  - with the concept query rate-limited, the bus question kept no evidence (best 0.276), so it would have been refused;
  - Ohm's law kept 2 chunks at 0.307–0.308.
- `m6_chat_demo_20261208T031157Z` (`--pause-s 40`) ran inside the same cooldown and exited 1. The first generation got 429 (`rate_limit_exceeded`, retry-after about 24 min); every later turn was `provider_error` with `generation_not_sent: rate_limit_cooldown` (no request sent). With no answered turn there was no history, so the rewriter returned `not_needed`. Retrieval still passed its checks: turn 3 got NASA vacuum/thrust evidence, turn 4 ISRO evidence.
- **Not run live on 2026-12-08:** the Ohm's-law answer, bus in Challenge/Research, the P02 answer, an answered M6 rocket chain with the new retrieval, and `tests/live` (`RUN_LIVE_PROVIDERS=1`). Last full live chain: `m6_chat_demo_20261207T191311Z` (before these changes).


## Gemini-only consolidation (2026-12-08) — implemented, verified live; awaiting owner approval (branch `claude/biki-engine-handover-68dafa`, uncommitted)
**Why:** owner instruction: resolve the generation rate-limit failures and return to the initial plan, Gemini models for multi-turn generation and Gemini embeddings, without Groq, OpenAI or Cohere. Decisions D29–D32 in `docs/architect-review/DECISION_LOG.md`.
**Files:** `services/gemini_provider.py` (rewritten: retries, 429 `retryDelay` / `QuotaFailure`, cooldowns, pacing), `services/generation_router.py` (primary → fallback Gemini model, per-model breakers), `services/rate_limiter.py` (new), `services/gemini_factory.py` (new), `services/generation_types.py` (new), `ingestion/embedder.py` (`GeminiEmbedder`), `services/model_check.py`, `services/provider_http.py` (shared types only), `core/config.py`, `api/deps.py`, `main.py`, `tutor_service.py`, `query_rewriter.py`, `query_expander.py`, scripts (`check_providers`, `reembed --from-legacy`, `ask`, `chat_demo`, `ingest`, `validate_retrieval`), `backend/.env.example`. Removed: `groq_client.py`, `openai_client.py` and their tests. No migration, no schema change, the real `.env` files untouched.
**Done when:** `check_providers` passes; the stored vectors are reused without re-embedding and verified; τ re-derived; the full mocked suite and ruff pass; `chat_demo` answers the rocket chain and the three modes live.

**Results.**
- Automated: **280 passed, 4 skipped** (opt-in live suite), `ruff check` and `ruff format --check` clean. New: `test_gemini_client.py`, `test_generation_router.py`, `test_rate_limiter.py`; every other provider test ported to `tests/fakes.MockGemini` (the real clients run against a scripted SDK client). Test isolation: `tests/conftest.py` pins every model/retrieval setting to its code default through environment variables, so a developer's `.env` can no longer change test results (the cause of the 2 failures seen before).
- Test-data fixes, not behaviour changes: 10 conversation tests and 2 hybrid-retrieval tests already failed on `31c3e29` (verified in a throwaway checkout). They assumed an answer request is sent without evidence, which `GENERATE_WITHOUT_EVIDENCE=false` stopped. The conversation tests' τ is now 0.2 with questions that clear it; the two hybrid tests now assert that no request is sent.
- `reembed_20261208T143334Z`: 118 stored `gemini-embedding-2` vectors reused, spot check 3/3 cosine 1.000000, 1 API call, verification ok.
- `retrieval_database_20261208T143413Z` / `retrieval_evidence_20261208T143656Z`: see `docs/RETRIEVAL_EVALUATION.md` (recall@5 1.0; τ 0.65; all 8 off-topic probes refused; no refusals).
- `provider_check_20261208T150425Z`: all three models listed; `gemini-3.5-flash-lite` structured JSON (19.4 s, 1 attempt); `gemini-3.5-flash` returned 503 (reported as WARN: the fallback is optional); embeddings 768 + 768.
- `m6_chat_demo_20261208T150614Z` (`--pause-s 3`): **all 7 turns answered, 9/9 checks pass**, the first complete run on Gemini (the 2026-12-07 run lost 20 of 21 requests to 503). Rocket chain: turns 2–3 rewritten with history, turn 3 NASA vacuum/thrust evidence, turn 4 self-contained and cited ISRO CE20 evidence; Challenge waited for the student's attempt, Learn and Research answered the bus question citing NASA's Newton's-first-law page. All answers from the primary model; two turns needed one retry each (2 attempts); no fallback, no 429, no local refusal; 12 generation requests in total. Turn latency 2.7–12.5 s (generation dominates).

**Open issues (not fixed here):**
1. ~~No per-turn cap on generation requests.~~ **Fixed (D33, uncommitted):** with transient failures one turn could send up to 10 (helper 1+1, answer 2+2, repair 2 + the other model 2). `TUTOR_MAX_GENERATION_REQUESTS` (default 4) is a request budget on the turn's `Deadline`, shared with the rewrite and concept query through `Deadline.child`, and booked only when a request is actually sent (local refusals cost nothing). Helpers run only if they leave the answer a request; no retry, fallback or repair past the budget. `tests/test_request_budget.py` (16 tests); suite 296 passed, 4 skipped. Not yet run live.
2. **τ was derived and evaluated on the same 36 probes** (margin about 0.04 on each side). Needs a held-out probe set with unseen wordings (M8).
3. **Full-text fusion weight 0.3 was tuned on Cohere.** On Gemini, evidence-mode hit@1 is 0.964 against 1.000 for cosine only, and P@5 0.621 against 0.693. Re-evaluate `RETRIEVAL_FTS_WEIGHT` at 0 / 0.1 / 0.3.
4. **The concept query did not fire on any probe** at trigger 0.68, so its Gemini path is verified by mocked tests only.
5. The limiter covers requests per minute only (no tokens per minute or requests per day); a daily quota is handled reactively (cooldown of at least 15 min on that model, then the fallback model).
6. Knowledge-base scope (owner notes, 2026-12-08): the corpus is the current NCERT chapters plus NASA/ISRO; momentum and conservation of momentum (previous NCERT edition) and an explicit separate supplementary collection are not yet addressed. Needs an owner decision.

### Precise, source-only, mode-adapted answers (D34, 2026-12-08) ◐ (uncommitted; awaiting owner approval)

- **Why:** owner request: answers precise, from the listed sources only, explained differently per mode. Live answers (`m6_chat_demo_20261208T150614Z`) cited Newton's first law to NASA although the NCERT passage exists (CH06 s6.4, p. 100), Research did not separate sources or certainty, and a Learn check question landed in `contemporary_connection`.
- **What:** `app/prompts/base_system.md` (precision rules), `mode_learn.md` / `mode_challenge.md` / `mode_research.md` (fixed shape per mode); `app/services/grounding_check.py` (warnings); concept query also on a weak NCERT match (`RETRIEVAL_EXPANSION_PRIMARY_BELOW=0.68`) and after a failed rewrite (`tutor_service._should_expand`); `scripts/answer_quality_check.py` gains `precise_grounding`, `mode_shape`, `withholds_answer`, `verdict_first` and a warning summary.
- **Tests:** `tests/test_grounding_check.py` (18); suite 314 passed, 4 skipped; ruff clean.
- **Live, same 11 turns** (7 questions + bus question in 3 modes + 1 Challenge attempt), `gemini-3.5-flash-lite`:

| | Before `answer_quality_20261208T153941Z` | After `answer_quality_20261208T155056Z` |
|---|---|---|
| Answered / expected status | 9 / 11; Q2 (bus follow-up) wrongly `insufficient_evidence` after the rewrite timed out | 10 / 11; Q6 (Ohm's law) correctly `out_of_scope` in both |
| Replies with a `mode_shape` warning | 7 of 9 answered (no Learn check question in 6, Research sections missing, question in connection) | 1 of 10 (Challenge attempt, 95 words; 0 under the final 130-word budget) |
| Challenge | withholds answer; attempt reply without verdict line | withholds answer; attempt reply opens `**Partly correct.**` |
| Learn replies citing NCERT | 4 / 5 | 5 / 6 (Q5 "ISRO example" cites only ISRO) |
| Grounding warnings (`law_cited_to_supplementary_only` etc.) | 3 replies | 4 replies (one, an attributed "according to NASA" sentence in Research, is no longer flagged after the check fix) |
| Learn length (median / max words) | 128 / 158 | 145 / 179 (target 80-180) |
| Latency P50 / max | 8.0 s / 24.2 s | 9.6 s / 25.2 s (more concept-query calls) |

- **Open:** the model still cites a law to NASA when NCERT also states it (Q4: third law cited to NASA beside an NCERT citation); the concept query for the bus question kept everyday words and did not surface NCERT s6.4-001 (a concepts-only wording did not either, measured: NASA 0.787 first, s6.4-001 outside the top 5), so the first law comes from the NCERT chapter summary; a repair on `law_cited_to_supplementary_only` is possible but costs a request and was not added. Retrieval wording should be tuned in M8 on held-out questions, not on these.

### Owner feedback on the preview (D36, 2026-12-09) ◐ (uncommitted; awaiting owner approval)
Done:
- LaTeX units no longer break ("m/s" showed as TAB + `ext{m/s}`).
- Chat bubbles show one source line instead of E1/E2 chips; full references stay in the diagnostics panel.
- Challenge hints have no fixed cap of 3 (`CHALLENGE_MAX_HINTS=5`), the count is honest, there are "Give me a hint" / "Show the answer" buttons, and a follow-up after a finished question is answered directly.
- Reopening an open Challenge switches the mode to Challenge.
- The session list shows the topic, and test runs are hidden.

- Each learning-mode click opens a new conversation for that mode; old chats stay in the session list (D37). Replaced by D46: one session keeps a separate chat box per mode, cleared only by New session.
- Mode behaviour aligned with the brief: Learn explains for understanding and handles follow-ups, "Beyond the textbook" connections, safety rule, Research evidence vs hypothesis, stricter Challenge verdicts (D38).
- Learn kept simple: answer + one example, reasons only when asked why; README gained the frontend run step and the structured-output interface (D39).

Waiting for the owner's reference app:
- UI redesign: a single scrolling conversation, a collapsible diagnostics panel, and the Level 2 panel.

## M7 — React frontend ☑ (acceptance verified 2026-12-09)
**Verified in the browser on 2026-12-09:**
- STU_003 / Session 02 shows 15 items in order, read-only.
- A new conversation answers live against the real backend.
- The off-topic question shows *Outside BIKI's topics*.
- With the backend stopped, the error and Retry state appears; after a restart, Retry answered once.
- The Level 2 panel shows "not available yet".
- The layout works at 375 px.

The OpenAPI drift guard is `backend/tests/test_api_contract.py`: it compares every TypeScript interface in `frontend/src/types/api.ts` with the OpenAPI schema of the same name.
**Files:** `frontend/` (Vite React-TS), `src/types/api.ts`, `src/services/api.ts`, hooks, components per the architecture §10
**Done when:**
- STU_003 / Session 02 shows the 15-item historical timeline in the correct order.
- A new session plus live chat works end-to-end against the real backend, and diagnostics update per response and clear on session change.
- All states are demonstrable: loading, empty, error + retry (backend stopped), unsupported (off-topic question), insufficient evidence.
- The Level 2 panel shows "not enabled" without values; the layout works at a narrow width.
- An OpenAPI snapshot test guards TS/Pydantic drift.

## M8 — Testing & evaluation — implemented, live run done (2026-12-09); awaiting owner approval (uncommitted)
**Status:** `backend/evaluation/{fixtures/level1_cases.yaml, scoring.py, run_eval.py, report.md}` built. The 9 cases (24 turns) were written before the first run and frozen by sha256. All three variants ran on the real models; every number below comes from `results/level1_eval_20261209T014620Z.json`.

| | rag | rag_no_rewrite | direct |
|---|---|---|---|
| Cases passed | 7/9 | 5/9 | 8/9 (behaviour only) |
| Turns, grounded pass | 22/24 | 20/24 | n/a |
| Answered turns citing an expected source | 21/21 | 19/19 | 0 |
| P50 / P95 latency, wall | 4.6 s / 17.4 s | 3.2 s / 11.2 s | 1.6 s / 3.9 s |
| Tokens per turn | 4,802 | 4,165 | 735 |

Defects found: Challenge mode withholds the formula after a correct attempt (MT3 t4); first-law retrieval gap (CK2); a vague first turn sometimes passes τ (MT4 t1). Quota: the first pass lost 18/72 turns (flash-lite 503 → fallback flash hit its free-tier **daily** limit); `--rerun-failed` reran only the provider-failed cases, and the final runs have 0 failures. Analysis: `backend/evaluation/report.md`. Mocked suite: 334 passed.

**Files:** `backend/evaluation/{fixtures/level1_cases.yaml, run_eval.py, scoring.py, results/, report.md}`
**Done when:** the 9 Level 1 cases are authored *before* the first run and executed for `rag`, `direct` and `rag_no_rewrite` on the real model. The report has denominators, P50/P95, tokens, citation validity, failures and quota notes. The full pytest suite passes.

## M9 — Submission ◐ (docs done 2026-12-09; owner items open)
Done:
- README: architecture diagram, UI guide, structured-output interface, frontend setup.
- GCP mapping with approximate costs (list prices checked 2026-12-09).
- Decisions and limitations.
- `docs/AI_USAGE_DECLARATION.md` (draft) and `docs/DEMO_SCRIPT.md`.
- Architecture doc updated to Gemini-only.

Open (owner):
- Record the demo video.
- Complete the AI usage declaration (thread links, YC Paxel report).
- Push the repository and verify setup from a clean clone.
- Rerun the 9 quota-failed benchmark turns after the daily reset (command in `backend/evaluation/report.md`).

Original scope:
README (architecture diagram, setup verified from a clean clone, API, model config, UI guide, decisions, limitations), `API_DOCUMENTATION.md`, GCP mapping with costs checked against current pricing pages, AI usage declaration, demo script (≤3 min, including a failure/uncertainty path).

## Level 2 (after the L1 checklist) — outline

**Status (2026-12-09): built** (D41). Method, rules, API and results: [LEARNING_INTELLIGENCE.md](LEARNING_INTELLIGENCE.md). All 50 dataset answers evaluated live; agreement 46/50 (verdict), 47/50 (reasoning), 49/50 (code); benchmark 6/6.

1. Concept taxonomy + map the 10 dataset prompts to concepts.
2. Author expected outcomes for the 6 L2 benchmark cases from the dataset (documented as candidate-authored).
3. Evaluator service: grounded, append-only `answer_evaluations` for the 50 imported answers + live Challenge-mode answers.
4. Misconception aggregation across turns and sessions; learning-state snapshots with supersession.
5. Recommendations; contrast STU_003 vs STU_004 on *Force and Laws of Motion* (same topic, different trajectories).
6. Enable the Level 2 panel and the Learning Intelligence Report endpoint.

## Commit plan
One or more commits per milestone with descriptive messages (e.g. `feat(dataset): validate and idempotently import student interactions`). No `.env`, no raw textbook PDFs, no embeddings dumps.
