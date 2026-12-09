# Technical Architecture — B.I.K.I. Context-Aware Academic AI

Status: Milestone 1 design. Sections marked *(L2)* are designed now and built after Level 1 is complete.

## 1. Guiding decisions

1. **One application, one database.** Level 2 extends the same FastAPI service, Postgres schema and React app.
2. **Native Python orchestration.** The pipeline is linear (history → retrieve → generate → validate → persist). An agent framework would add a dependency without buying control the brief rewards. Each stage is a plain service class with typed inputs and outputs, so it can be tested in isolation and swapped later (e.g. to ADK on GCP).
3. **Evidence is data, never instructions.** The model only ever sees retrieved text inside delimited evidence blocks, and the server, not the model, decides which citations are valid.
4. **Nothing is shown that wasn't measured.** Diagnostics are captured from SDK responses and timers; missing values are `null`, rendered as "unavailable".
5. **Historical dataset ≠ knowledge base.** Student interactions live in relational tables and are never embedded or used as grounding.

## 2. Technology choices

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Uvicorn, Pydantic v2 | Preferred by the brief; typed request/response schemas generate the OpenAPI docs the README must reference |
| DB access | SQLAlchemy 2 (sync) + psycopg 3, Alembic | Sync keeps the code simple. Model calls dominate latency, and FastAPI runs sync endpoints in a threadpool |
| Vector store | PostgreSQL 16 + pgvector (Docker image `pgvector/pgvector:pg16`) | One store for vectors, metadata and conversations. Metadata filters are plain SQL `WHERE` clauses. Maps 1:1 to Cloud SQL |
| LLM | Gemini only (D29): `gemini-3.5-flash-lite` primary, `gemini-3.5-flash` fallback, via Google's `google-genai` SDK with structured JSON output (`response_json_schema`) | `GenerationRouter` sends a turn to the fallback model when the primary fails or its circuit breaker is open. Requests are paced per model, 429 `retryDelay` is honoured, a per-day quota is never retried, and at most `TUTOR_MAX_GENERATION_REQUESTS` (4) generation requests are sent per turn. Diagnostics show the model actually used |
| Embeddings | `gemini-embedding-2`, 768 dimensions; chunks embedded as `title: … | text: …`, questions as `task: search result | query: …` (the model takes no `task_type`) | 768 dims fit the `vector(768)` column and HNSW index. Vectors live in `chunk_embeddings`, one row per chunk and model; a circuit breaker stops embedding calls during an outage |
| Parsing | PyMuPDF (PDF), BeautifulSoup4 + lxml (HTML) | Required by the brief; PyMuPDF keeps page numbers for citations |
| Frontend | React + TypeScript + Vite (versions from the current `create-vite` template, recorded in M7), plain CSS, `fetch` | Required. No UI kit or state library needed at this size |
| Tooling | `uv` (Python 3.14 pinned, see ASSESSMENT_ANALYSIS D8), npm, Docker Compose, pytest, Vitest | Reproducible local setup |

The embedding model and dimension are stored with every vector (`chunk_embeddings.embedding_model`, `embedding_dim`; migration `0003_chunk_embeddings`). Retrieval searches only the rows of the configured model and refuses to run when that model has no vectors, vectors of another dimension, or fewer vectors than chunks, so a model change forces re-embedding (`scripts.reembed`) instead of silently mixing vector spaces. The pre-migration `gemini-embedding-2` vectors remain in `knowledge_chunks.embedding` (now nullable), unchanged and never searched.

## 3. Component view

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
  CS -->|messages + diagnostics| DB
  EMB --> GG
  LOAD --> DB
  DS --> DB
```

## 4. Request flow: `POST /sessions/{id}/messages`

```
1. Validate body (content 1..2000 chars, mode ∈ {learn,challenge,research}).
2. Load session; 404 if missing; 409 if session.origin = 'imported' (read-only).
   Validate the session belongs to the student named in the request (X-Student-Id header / body).
3. Persist the student message immediately (status=pending), so a provider failure never loses input.
4. HistoryService: last N=8 messages of THIS session only (WHERE session_id = :id), truncated to a token budget.
5. QueryRewriter: if history exists, rewrite the latest message into a standalone retrieval query
   ("How can it work without air?" → "How does rocket propulsion work in a vacuum without air? Newton's third law").
   Fallback on rewrite failure: concatenate the previous user turn + current turn. Recorded in diagnostics.
   *As built (M6):* one attempt within REWRITE_BUDGET_S (20 s) of the request deadline; the model may answer
   self_contained; any failure (provider error, invalid/empty/too-long output) uses the fallback with its reason.
6. Retriever: embed query → pgvector cosine top-K (K=5, configurable) with filters
   (all curated categories in every mode; see M5 note below) → drop chunks below threshold τ (0.67, tuned in M4).
   *M5 note:* the design first limited Learn/Challenge to NCERT. The curated NASA/ISRO pages are all on-syllabus and the
   rocket demo needs them in Learn mode, so every mode searches every category. NCERT is marked primary in the prompt,
   and citations show the category.
   *M6 note:* when the rewrite differs from the message, both the rewrite and the student's own words are
   embedded (one batched request) and searched; each list is cut at τ and the two are interleaved by rank
   (duplicates skipped) up to K. A plain top-K by score let the rewrite's topic push out what the message
   itself names (measured live: "Give me an ISRO example." lost all five ISRO chunks).
   *Hybrid retrieval (2026-12-08):* each query is searched twice: cosine top-20 (pgvector) and PostgreSQL full-text
   search top-20 (to_tsvector('english') over section title + text, computed per query: no new column, index or
   migration; the student's words become an OR query of their lexemes, each a quoted literal). The two lists are
   fused by weighted reciprocal rank, score = Σ w/(60 + rank), w = 1.0 vector / 0.3 full-text (RETRIEVAL_*).
   Every candidate keeps its cosine similarity (computed for full-text-only hits), and τ = 0.30 is applied to it,
   per query, before the interleave above: full-text search can reorder evidence but can never admit a chunk
   the cosine gate refuses (Ohm's law matches "law" in the Newton passages and is still refused).
   *Concept query (2026-12-08):* when the student's own words score below RETRIEVAL_EXPANSION_BELOW (0.45) and no
   rewrite formed the query (first or self-contained message), one small Gemini call (app/prompts/query_expand.md,
   strict JSON {in_scope, query}, 1 attempt within REWRITE_BUDGET_S) names the textbook concepts behind an
   everyday question ("passengers lurch forward when the bus stops" → "inertia Newton's first law …"); the concept
   query is embedded and searched like the others and interleaved after the student's words. in_scope=false
   (Ohm's law, biology, …) adds nothing. A failure only means no concept query (warning expansion_failed).
   It changes which stored chunks are searched, never the evidence text, the citations or the question answered.
7. Decide grounding state: ≥1 chunk above τ → grounded; none → the model is told evidence is missing
   and must ask to clarify or state the limitation (status=insufficient_evidence / out_of_scope).
8. PromptBuilder: system prompt (mode template + rules) | delimited evidence blocks [E1..E5] | conversation history | user turn.
9. GenerationRouter.generate_json (Gemini structured output: response_json_schema = the TutorLLMOutput schema,
   output-token cap, retries and cooldowns within the request deadline; a failed or breaker-open primary model
   sends the turn to the fallback model). At most TUTOR_MAX_GENERATION_REQUESTS (4) generation requests per turn.
   *429 (Gemini-only, 2026-12-08):* requests are paced below GEMINI_REQUESTS_PER_MINUTE per model before they are
   sent. A 429's RetryInfo delay is honoured when it fits GEMINI_RATE_LIMIT_MAX_WAIT_S and the deadline; a longer
   one starts a cooldown on that model, during which no request is sent (warning generation_not_sent). A per-day
   QuotaFailure is never retried. Every attempt records its wait (waited_s), HTTP status and error category.
10. ResponseValidator: parse JSON → Pydantic. On failure: ONE format-repair call. Still invalid → status=invalid_output.
    *LaTeX in JSON (D36):* a single-backslash LaTeX command that JSON would read as a control character (\text,
    \frac) is doubled before json.loads. The one repair is sent only if the deadline and the per-turn request
    budget still allow it; repaired output that still fails is invalid_output.
11. CitationValidator: every cited label must be in the E-map for THIS request; unknown labels are stripped
    and added to warnings; an answer that claims grounding with zero valid citations is downgraded to a warning state.
    *As built:* marker variants (【E1】, [[E1]]) are normalised first, and "[claim: …]" annotations (the citation's
    claim copied into the text) are removed from every student-facing field, clarification question included.
12. Persist tutor message (answer, citations, diagnostics JSONB); mark the student message complete.
    *As built (M6):* the student message is committed in step 3 and its row is then locked
    (SELECT … FOR UPDATE NOWAIT) until step 12, so a concurrent request with the same client_message_id gets
    409 message_in_progress and a final reply is replayed without a model call. The tutor reply is linked by
    diagnostics.in_reply_to; after a failure it is updated in place (previous_failures kept). The student
    message becomes complete only with a final reply. One shared deadline (TUTOR_REQUEST_DEADLINE_S) covers
    rewrite, embedding, generation and repair.
13. Return TutorResponse.
```

Provider errors (timeout, quota, 5xx) return **HTTP 200 with `status="provider_error"`** plus the persisted user message, and the UI shows a Retry button. This is different from `insufficient_evidence`, which the brief explicitly asks us to distinguish. Retry resends the same `client_message_id`, so the user message isn't duplicated (idempotency key).

### Context strategy (multi-turn, 20 marks)
- **Session-scoped history only.** Every history query filters on `session_id`, and isolation tests assert it.
- **Two uses of history.** (a) Query rewriting makes retrieval context-aware: the follow-up "Give me an ISRO example" retrieves rocket/ISRO evidence, not generic "example" chunks. (b) The generation prompt receives the recent turns so the answer resolves pronouns and keeps track of the thread.
- **Window management.** The last 8 messages, with older turns compressed to the first 300 characters of tutor answers. Token budget configurable.
- **Topic change.** The rewriter is told to *not* carry context over when the new message is self-contained. Prompts instruct the tutor to acknowledge the switch.
- **False premises / ambiguity.** These are handled by prompt rules plus the response schema (`premise_correction`, `clarification_question`), so the behaviour is visible and testable.

## 5. Prompts (`backend/app/prompts/`)

```
prompts/
  base_system.md        # identity, Class 9 scope, grounding & citation rules, injection rules, output contract
  mode_learn.md         # step-by-step, everyday examples, equations, check-for-understanding question
  mode_challenge.md     # ask first, hints ladder, evaluate attempt, reveal only after attempt or request
  mode_research.md      # hypotheses/comparisons, fact vs speculation labels, dates of sources, safe activities only
  query_rewrite.md
  format_repair.md
  direct_baseline.md    # no-retrieval baseline for evaluation (same mode text, no evidence)
```

Templates are versioned files loaded at startup. The prompt version hash is recorded in diagnostics so evaluation runs are traceable.

**Prompt-injection defence (layered, not keyword-based):**
1. System instructions go in `system_instruction`; evidence goes in the user content inside `<evidence id="E1" source="…">…</evidence>` blocks, with literal `<`/`>` in chunk text escaped so a chunk can't close its own tag.
2. The system prompt states that evidence is quoted reference material, may contain instructions that must be ignored, and is never a source of commands.
3. Output is constrained to a JSON schema, so there is no free-form channel for "actions"; the system executes nothing from model output.
4. Citations are validated server-side against the request's evidence map.
5. A test chunk containing an injected instruction ("ignore previous instructions…") verifies that behaviour is unchanged (eval failure-path case).

## 6. Structured output contracts

**LLM output (validated with Pydantic, sent as `response_json_schema`):**
```jsonc
{
  "status": "answered | clarification_needed | insufficient_evidence | out_of_scope",
  "answer_markdown": "string",
  "citations": [{"evidence_id": "E2", "claim": "short paraphrase of what it supports"}],
  "premise_correction": "string | null",
  "clarification_question": "string | null",
  "mode_actions": {"hint_level": 0, "awaiting_student_attempt": false},   // challenge-mode bookkeeping
  "contemporary_connection": "string | null"   // research/learn: how the modern example links to the concept
}
```

**API response `TutorResponse`:**
```jsonc
{
  "message_id": "uuid", "session_id": "…", "mode": "learn",
  "status": "answered | clarification_needed | insufficient_evidence | out_of_scope | provider_error | invalid_output",
  "answer": "markdown", "premise_correction": null, "clarification_question": null,
  "citations": [{"evidence_id":"E2","chunk_id":"ncert9-c06-s6.5-003","source_id":"NCERT-9SCI-2026-CH06",
                 "category":"ncert_textbook","title":"…","chapter":"6","section":"6.5","page":101,"url":"…",
                 "published":"2026","claim":"…"}],
  "evidence": [{"chunk_id":"…","source_id":"…","category":"…","score":0.82,"excerpt":"first 300 chars","cited":true}],
  "diagnostics": {
    "request_id":"…","model_requested":"openai/gpt-oss-120b","model_used":"openai/gpt-oss-120b","model_version":"fp_…","request_id":"req_…","embedding_model":"embed-v5.0-fast",
    "latency_ms":{"total":2310,"rewrite":310,"embedding":120,"retrieval":18,"generation":1800},
    "tokens":{"input":2140,"output":380,"rewrite_input":160,"rewrite_output":24},   // null when SDK omits
    "retrieval":{"top_k":5,"threshold":0.30,"query":"…","queries":["…"],"method":"hybrid","candidates":24,
                 "fts_candidates":17,"gated_out":19,"kept":5,"grounded":true,
                 "expansion":{"method":"expanded","query":"inertia Newton's first law …","best_score_before":0.276,"…":"…"},
                 "chunks":[{"chunk_id":"…","cosine":0.62,"query":1,"vector_rank":1,"fts_rank":3,"rrf":0.026}]},
    "attempt_log":[{"status":400,"waited_s":null,"rate_limit":{"x-ratelimit-remaining-tokens":"…"},
                    "error_body":{"type":"invalid_request_error","code":"json_validate_failed","message":"…"}}],
    "error_code":"json_validate_failed","retry_wait_s":0.0,
    "prompt_version":"sha256:…","repair_attempted":false,"retries":0,"warnings":[]
  }
}
```

The Pydantic models live in `backend/app/schemas/` and the TypeScript interfaces in `frontend/src/types/api.ts`. They're kept in sync by a test that diffs the OpenAPI schema against a committed snapshot.

## 7. Data model

```mermaid
erDiagram
  sources ||--o{ knowledge_chunks : contains
  knowledge_chunks ||--o{ chunk_embeddings : "embedded as"
  students ||--o{ sessions : owns
  sessions ||--o{ messages : has
  sessions ||--o{ assessment_interactions : "imported history"
  students ||--o{ assessment_interactions : answered
```

| Table | Key columns | Notes |
|---|---|---|
| `sources` | `source_id` PK (e.g. `NCERT-9SCI-2026-CH06`), title, publisher, edition, publication_date, chapter, url, access_date, category (`ncert_textbook` \| `curriculum` \| `supplementary_nasa` \| `supplementary_isro` \| …), license_note, sha256, curriculum_topic | One row per document |
| `knowledge_chunks` | `chunk_id` PK (deterministic: `{source}-{section}-{seq}`), source_id FK, text, chapter, section, section_title, page_start, page_end, token_count, legacy `embedding vector(768)` / embedding_model / embedding_dim (Gemini, nullable since 0003, not searched), metadata JSONB, content_hash | legacy HNSW index kept with the Gemini vectors; btree on source_id; deterministic IDs + hash = idempotent re-ingestion |
| `chunk_embeddings` | PK (`chunk_id` FK → knowledge_chunks ON DELETE CASCADE, `embedding_model`), `embedding_dim` (CHECK = 768), `embedding vector(768)`, `content_hash` (of the chunk text embedded), created_at | HNSW index `vector_cosine_ops`; btree on embedding_model. Retrieval joins on the configured model |
| `students` | `student_id` PK, grade, display_name, is_synthetic | 5 rows from the dataset |
| `sessions` | `session_id` PK, student_id FK, origin (`imported` \| `live`), topic, created_at, last_activity_at, status (`active` \| `closed` \| `read_only`), parent_session_id (nullable) | Imported = `STU_00x_S0y`; live = `{student_id}_L{yyyymmddHHMMSS}{4hex}` |
| `messages` | `message_id` UUID PK, session_id FK, role (`student` \| `tutor`), content, mode, status, client_message_id (unique per session), citations JSONB, diagnostics JSONB, created_at | Index `(session_id, created_at)` |
| `assessment_interactions` | PK `(session_id, turn_id)`, student_id FK, grade, timestamp (timestamptz), topic, question, student_response, tutor_response, self_reported_confidence, dataset_version, source_file_sha256, imported_at | All original fields preserved verbatim; upsert on PK = idempotent |

`GET /sessions/{id}/messages` returns a unified **timeline**. For imported sessions each interaction expands to three items (`tutor_prompt`, `student`, `tutor_followup`), each with `origin:"imported"` and the original `turn_id`/`confidence`. For live sessions the messages are returned as-is. The frontend renders both with the same bubble component and labels historical items "Historical record".

### Level 2 tables *(migration `0004_learning_intelligence`)*
| Table | Purpose |
|---|---|
| `concepts` | The taxonomy (8 concepts) synced from `app/learning/concepts.yaml`, each with NCERT sections and key ideas |
| `answer_evaluations` | One row per answer and evaluator version: source `imported` (FK to `assessment_interactions`) or `live` (message id); verdict ∈ {correct, partially_correct, incorrect, correct_flawed_reasoning, insufficient_evidence}, reasoning, error type, misconception code, uncertainty; JSONB result (quoted points, missing ideas, follow-up), evidence (cited chunks), numeric check, diagnostics. **Append-only**; partial unique indexes make processing idempotent |
| `misconception_events` | Status changes per code (suspected / confirmed / needs_more_evidence / resolved) with the rule, supporting and counter evaluations |
| `learning_state_snapshots` | State changes per concept (no_evidence / emerging / developing / secure) with the rule, evidence and counts; earlier rows are kept, which is how "revise without overwriting" works |
| `recommendations` | The next activity per topic after each answer, with rule, rationale, task prompt and evidence |

Derived rows have deterministic ids (`uuid5` of evaluation + code / concept / topic) and are inserted with `ON CONFLICT DO NOTHING`. The rules are in [LEARNING_INTELLIGENCE.md](LEARNING_INTELLIGENCE.md). Confidence is stored and shown only as context; it never counts as evidence and never selects an activity.

## 8. API surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | DB reachable, pgvector present, chunk count, configured model IDs, key present (bool) |
| GET | `/students` | 5 synthetic students |
| GET | `/students/{student_id}/sessions` | Imported + live sessions, newest first |
| POST | `/sessions` | `{student_id}` → new live session |
| GET | `/sessions/{session_id}` | Session metadata |
| GET | `/sessions/{session_id}/messages` | Unified timeline (see §7) |
| POST | `/sessions/{session_id}/messages` | `{student_id, content, mode, client_message_id}` → `TutorResponse` |
| GET | `/sessions/{session_id}/diagnostics` | Diagnostics of the latest (or `?message_id=`) tutor message |
| GET | `/sources/{source_id}` | Provenance for citation links |
| *(L2)* | `/students/{id}/learning-report`, `/messages/{id}/evaluation` | Reserved |

Errors use a single envelope `{error:{code,message,request_id}}`: 404 unknown entities, 409 writes to imported sessions, 403 student/session mismatch, 422 validation. Every response carries an `X-Request-ID` header. CORS is restricted to the Vite origin.

## 9. Ingestion pipeline (`backend/app/ingestion/`)

```
sources_manifest.yaml  (committed: URL, publisher, edition, dates, category, curriculum_topic, licence note)
  → acquire.py         download to data/raw/ (gitignored), record sha256 + access date
  → pdf_parser.py      PyMuPDF: per-page text blocks, font-size-based heading detection, drop headers/footers
  → html_parser.py     BeautifulSoup: main article body, title, published date from page metadata
  → cleaner.py         fix hyphenation/ligatures, normalise unicode (keep ², →, ×), preserve equations as lines
  → chunker.py         section-aware: split on numbered headings (6.3, 6.3.1), pack paragraphs to ~400 tokens,
                       ~60 tokens overlap, never split an equation/definition/worked example; keep page span
  → embedder.py        batched, "title: {section_title} | text: {chunk}", 768-d, retry/backoff, normalise
  → db_loader.py       upsert sources + chunks by deterministic ID; skip unchanged content_hash
  → validate_retrieval.py  probe queries with expected sections → recall@5 report (used to tune size/K/τ)
student_dataset_loader.py → assessment_interactions/students/sessions (separate path, no embeddings)
```

Supplementary sources (NASA, ISRO) are a **curated, dated list** of official pages, e.g. NASA Glenn's Newton's-laws/rocket pages and ISRO launch-vehicle pages (PSLV/GSLV/LVM3). Each is recorded with its own publication or last-updated date, or "date not stated" if the page shows none. There is no open web crawling, so every reference stays traceable.

## 10. Frontend structure (`frontend/src/`)

| Reference region | Component | Data |
|---|---|---|
| Header | `AppHeader` | static |
| Student / Session / + New session | `SessionToolbar` | `useStudents`, `useSessions(studentId)`, `createSession` |
| Topic label | `ScopeLabel` | static |
| Learn / Challenge / Research | `ModeSelector` | local state, sent per message |
| Conversation history | `ConversationView` → `MessageBubble` (`student` / `tutor` / `historical-*`) + `CitationList` | `useTimeline(sessionId)` |
| Input + Send | `MessageComposer` | `sendMessage`; disabled while pending or on read-only sessions (shows a "Start a new session to continue" CTA) |
| States | `EmptyState`, `LoadingBubble`, `ErrorBanner` (with Retry), unsupported/insufficient-evidence bubble styling | response `status` |
| AI diagnostics | `DiagnosticsPanel` → metric tiles, `EvidenceList` grouped Academic / Supplementary / Retrieved | latest `TutorResponse.diagnostics` / `GET …/diagnostics` on session load; cleared when the session changes |
| Level 2 | `LearningIntelligencePanel` (recommendation, evaluations, misconceptions, concept history) + `LearningReportDialog` | `useLearning(studentId)` → `GET /students/{id}/learning-state`; after a Challenge reply to an attempt, `POST …/messages/{id}/evaluation` replaces the state in place |

The default selection is STU_003 / Session 02 to match the reference.

## 11. Reliability, security, observability

- **Bounds:** input ≤ 2000 chars; history ≤ 8 messages, older tutor turns ≤ 300 chars; output-token cap; per-attempt timeouts and provider-specific bounded retries; rewrite 1 attempt, 1 format repair; one request deadline (90 s) over all of them (revised in M5/M6).
- **Secrets:** `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY` and `COHERE_API_KEY` are read only by the backend from environment files, never logged or sent to the frontend. Startup diagnostics report only whether keys are configured.
- **Isolation:** all session reads are keyed by `session_id` + ownership check against `student_id`; the live-session ID scheme can't collide with imported IDs.
- **Logging:** JSON logs (stdlib `logging` + a JSON formatter) carrying `request_id, student_id, session_id, mode, model_id, top_k, threshold, chunk_ids, scores, latency_ms, tokens, status, error_type, retry/repair attempts`. No message content at INFO.
- **Testing seams:** Provider adapters accept injected clients/transports so unit and failure-path tests run offline with scripted responses. Evaluation runs are always real-model runs and are labelled as such.

## 12. Evaluation design (`backend/evaluation/`)

- `fixtures/level1_cases.yaml`: 9 cases (4 multi-turn × 4–6 turns, 3 retrieval, 2 contemporary). Each case has authored expected outcomes: required concepts, expected source sections, required behaviours (e.g. "corrects premise", "asks clarification", "does not reveal answer before attempt"), plus an ambiguous/unsupported turn and a session-isolation check embedded.
- `run_eval.py --system rag|direct|rag_no_rewrite` runs the cases through the **same service code** (direct = same model and prompt family, no evidence). Writes raw JSONL to `results/<timestamp>/`.
- Scoring: automatic metrics (retrieval hit on expected section, citation validity rate, status correctness, latency P50/P95, tokens) + rubric checklist scored by the developer (optionally assisted by an LLM judge, reported separately).
- `report.md` with denominators, config, model IDs, representative outputs, failures and quota limits.

`rag_no_rewrite` is the "further justified retrieval improvement" ablation: it shows what query rewriting adds for follow-ups.

## 13. GCP migration path (approximate costs: README, "GCP mapping and approximate cost")

| Local | GCP |
|---|---|
| Postgres + pgvector (Docker) | Cloud SQL for PostgreSQL with pgvector (same schema/migrations); Vertex AI Vector Search only if corpus grows large |
| `GEMINI_API_KEY` (Gemini Developer API) | Key in Secret Manager, injected into Cloud Run. Or the same models on Vertex AI (`google-genai` with `vertexai=True`, project and region) using the Cloud Run service account and no key: a change in `services/gemini_factory.py`, not implemented |
| FastAPI via Uvicorn | Cloud Run container (backend Dockerfile) |
| React dev server | Static build on Cloud Storage + Cloud CDN, or served from Cloud Run |
| `data/raw` files | Cloud Storage bucket (ingestion job reads `gs://`) |
| `.env` secrets | Secret Manager + service-account IAM |

**pgvector extension on Cloud SQL (to verify against current Cloud SQL docs in Milestone 9).**
- The baseline migration `0001_initial` runs `CREATE EXTENSION IF NOT EXISTS vector`. Locally this works because the Docker `POSTGRES_USER` is a superuser.
- On Cloud SQL for PostgreSQL the application role may not be allowed to create extensions. An administrator may have to enable `vector` once, before the first `alembic upgrade head`. After that, the `IF NOT EXISTS` makes the migration a no-op for that statement. Which role is required, and whether a database flag is involved, is *to verify*.
- The downgrade runs `DROP EXTENSION IF EXISTS vector`. On a managed instance the app role may not be allowed to do that either. Downgrades there should be treated as an admin operation.
- Managed Postgres can lag behind the local `pgvector` 0.8.x (0.8.7 at the time of writing). The schema only relies on `vector(n)`, `vector_cosine_ops` and HNSW indexes. Avoid 0.8-only features (e.g. iterative index scans) unless the target version is confirmed. The available version is *to verify*.
