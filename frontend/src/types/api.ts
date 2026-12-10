/**
 * TypeScript mirrors of the FastAPI response/request models. Keep in step with:
 *   backend/app/schemas/sessions.py      StudentOut, SessionOut, CreateSessionRequest, TimelineItem,
 *                                        SessionTimeline, ErrorDetail, ErrorResponse
 *   backend/app/schemas/conversation.py  PostMessageRequest, TutorResponse, MessageDiagnostics, SourceOut
 *   backend/app/schemas/tutor.py         TutorAnswer, ResolvedCitation, EvidenceItem, TutorDiagnostics, ...
 *   backend/app/schemas/health.py        LivenessResponse, ReadinessResponse, ModelsResponse
 *
 * Python `X | None` becomes `X | null`. Datetimes arrive as ISO-8601 strings.
 */

// ---------------------------------------------------------------- sessions.py

export type SessionOrigin = "imported" | "live";
export type SessionStatus = "active" | "closed" | "read_only";
export type LearningMode = "learn" | "challenge" | "research";
export type Role = "student" | "tutor";
export type SelfReportedConfidence = "low" | "medium" | "high";

export interface StudentOut {
  student_id: string;
  grade: number;
  display_name: string | null;
  is_synthetic: boolean;
  session_count: number;
}

export interface SessionOut {
  session_id: string;
  student_id: string;
  origin: SessionOrigin;
  status: SessionStatus;
  topic: string | null;
  label: string;
  created_at: string;
  last_activity_at: string;
  item_count: number;
  writable: boolean;
}

export interface CreateSessionRequest {
  student_id: string;
  topic?: string | null;
}

export interface TimelineItem {
  item_id: string;
  origin: SessionOrigin;
  kind: "tutor_prompt" | "student_response" | "tutor_followup" | "message";
  role: Role;
  content: string;
  timestamp: string;
  turn_id: number | null;
  self_reported_confidence: SelfReportedConfidence | null;
  mode: LearningMode | null;
  status: string | null;
  /** Stored ResolvedCitation dicts for live tutor messages. */
  citations: ResolvedCitation[] | null;
  /** Live tutor messages: Challenge state of the stored reply. */
  awaiting_student_attempt?: boolean | null;
  hint_level?: number | null;
}

export interface SessionTimeline {
  session: SessionOut;
  items: TimelineItem[];
}

export interface ErrorDetail {
  code: string;
  message: string;
  request_id?: string | null;
  details?: Record<string, unknown>[] | null;
}

export interface ErrorResponse {
  error: ErrorDetail;
}

// ---------------------------------------------------------------- tutor.py

export type TutorStatus =
  | "answered"
  | "clarification_needed"
  | "insufficient_evidence"
  | "out_of_scope"
  | "provider_error"
  | "invalid_output";

export interface ResolvedCitation {
  evidence_id: string;
  chunk_id: string;
  source_id: string;
  category: string;
  title: string;
  publisher: string;
  chapter: string | null;
  section: string | null;
  section_title: string | null;
  page_start: number | null;
  page_end: number | null;
  url: string;
  published: string | null;
  claim: string;
}

export interface EvidenceItem {
  evidence_id: string;
  chunk_id: string;
  source_id: string;
  category: string;
  score: number;
  excerpt: string;
  cited: boolean;
}

export interface TokenCounts {
  input: number | null;
  output: number | null;
  thoughts: number | null;
}

export interface ExpansionDiagnostics {
  method: "expanded" | "out_of_scope" | "failed";
  query: string | null;
  reason: string | null;
  trigger_below: number;
  best_score_before: number | null;
  model_used: string | null;
  attempts: number;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  attempt_log: Record<string, unknown>[];
}

/**
 * One kept chunk in `RetrievalDiagnostics.chunks` (a free-form dict on the backend).
 * Hybrid search writes chunk_id, cosine, query, vector_rank, fts_rank, rrf
 * (retriever.FusedChunk.as_diagnostics); vector-only results write chunk_id and score.
 */
export interface RetrievalChunkDiagnostics {
  chunk_id: string;
  cosine?: number;
  score?: number;
  query?: number;
  vector_rank?: number | null;
  fts_rank?: number | null;
  rrf?: number;
  [key: string]: unknown;
}

export interface RetrievalDiagnostics {
  query: string;
  queries: string[];
  top_k: number;
  threshold: number;
  best_score: number | null;
  candidates: number;
  kept: number;
  grounded: boolean;
  method: "vector" | "hybrid";
  fts_candidates: number;
  gated_out: number;
  expansion: ExpansionDiagnostics | null;
  chunks: RetrievalChunkDiagnostics[];
}

export interface EmbeddingDiagnostics {
  model: string;
  cache_hit: boolean;
  attempts: number;
  error_category: string | null;
  status_code: number | null;
  breaker_state: string;
}

export interface RewriteDiagnostics {
  method: "not_needed" | "self_contained" | "rewritten" | "fallback" | "open_question";
  original: string;
  query: string;
  fallback_reason: string | null;
  model_used: string | null;
  attempts: number;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
}

export interface TutorDiagnostics {
  provider: string;
  provider_fallback: "not_configured" | "not_used" | "used";
  provider_fallback_reason: string | null;
  model_requested: string;
  model_used: string | null;
  model_version: string | null;
  response_id: string | null;
  request_id: string | null;
  http_status: number | null;
  attempts: number;
  attempt_log: Record<string, unknown>[];
  server_timing: string | null;
  error_category: string | null;
  failed_stage: "embedding" | "generation" | null;
  retry_after_s: number | null;
  embedding_model: string;
  embedding: EmbeddingDiagnostics | null;
  rewrite: RewriteDiagnostics | null;
  history_turns: number;
  deadline_s: number | null;
  /** TUTOR_MAX_GENERATION_REQUESTS for this turn; requests.generation is how many were sent. */
  request_budget?: number | null;
  /** Keys written by TutorService: embedding, retrieval, expansion, generation, repair, total. */
  latency_ms: Record<string, number | null>;
  tokens: TokenCounts;
  retrieval: RetrievalDiagnostics;
  prompt_version: string;
  repair_attempted: boolean;
  retries: number;
  retry_wait_s: number;
  provider_error: string | null;
  error_code: string | null;
  finish_reason: string | null;
  warnings: string[];
}

export interface TutorAnswer {
  mode: LearningMode;
  status: TutorStatus;
  answer: string;
  premise_correction: string | null;
  clarification_question: string | null;
  contemporary_connection: string | null;
  hint_level: number;
  awaiting_student_attempt: boolean;
  citations: ResolvedCitation[];
  evidence: EvidenceItem[];
  diagnostics: TutorDiagnostics;
}

// ---------------------------------------------------------------- conversation.py

export interface PostMessageRequest {
  student_id: string;
  content: string;
  mode: LearningMode;
  client_message_id: string;
}

export interface TutorResponse extends TutorAnswer {
  message_id: string;
  student_message_id: string;
  session_id: string;
  client_message_id: string;
  created_at: string;
  replayed: boolean;
}

export interface MessageDiagnostics {
  message_id: string;
  session_id: string;
  mode: LearningMode;
  status: string;
  created_at: string;
  diagnostics: TutorDiagnostics;
}

export interface SourceOut {
  source_id: string;
  title: string;
  publisher: string;
  edition: string | null;
  publication_date: string | null;
  date_basis: string | null;
  chapter: string | null;
  url: string;
  access_date: string;
  category: string;
  license_note: string | null;
  curriculum_topic: string | null;
  chunk_count: number;
}

// ---------------------------------------------------------------- health.py

export interface LivenessResponse {
  status: "ok";
  app: string;
  version: string;
  environment: string;
}

export interface ReadinessResponse {
  status: "ready" | "not_ready";
  checks: {
    database: "ok" | "unreachable";
    pgvector: "ok" | "missing" | "unknown";
    migrations: "ok" | "not_applied" | "unknown";
  };
  pgvector_version: string | null;
  alembic_revision: string | null;
  error: string | null;
}

export interface ModelCheckResult {
  provider: string;
  model_id: string;
  role: "generation" | "embedding";
  ok: boolean;
  resolved_name: string | null;
  supported_actions: string[];
  error: string | null;
}

export interface ModelsResponse {
  status: "ok" | "failed" | "pending" | "disabled";
  checked_at: string | null;
  models: ModelCheckResult[];
}

// ---------------------------------------------------------------------------- Level 2
// Mirrors backend/app/schemas/learning.py (checked by backend/tests/test_api_contract.py).

export type Verdict =
  "correct" | "partially_correct" | "incorrect" | "correct_flawed_reasoning" | "insufficient_evidence";
export type MisconceptionStatus = "suspected" | "confirmed" | "needs_more_evidence" | "resolved";
export type ConceptState = "no_evidence" | "emerging" | "developing" | "secure";
export type Activity =
  | "revisit_concept"
  | "clarifying_question"
  | "simpler_question"
  | "conceptual_question"
  | "numerical_problem"
  | "challenge_question";

export interface TurnRef {
  evaluation_id: string;
  turn_label: string;
  session_id: string;
  turn_id: number | null;
  message_id: string | null;
  verdict: Verdict;
  occurred_at: string;
}

export interface QuotedPointOut {
  quote: string;
  explanation: string;
  error_type?: string | null;
}

export interface EvidenceRef {
  chunk_id: string;
  source_id: string;
  title: string;
  category: string;
  section: string | null;
  section_title: string | null;
  page_start: number | null;
  page_end: number | null;
  url: string;
  publication_date: string | null;
  score?: number | null;
}

export interface EvaluationOut {
  evaluation_id: string;
  source: SessionOrigin;
  session_id: string;
  turn_id: number | null;
  message_id: string | null;
  turn_label: string;
  occurred_at: string;
  concept_id: string;
  concept_name: string;
  concept_source: "taxonomy_item" | "model";
  question: string;
  student_answer: string;
  self_reported_confidence: string | null;
  verdict: Verdict;
  reasoning: "sound" | "flawed" | "absent";
  error_type: string;
  misconception_code: string | null;
  uncertainty: "low" | "medium" | "high";
  uncertainty_reason: string;
  correct_points: QuotedPointOut[];
  incorrect_points: QuotedPointOut[];
  missing_ideas: string[];
  follow_up_question: string;
  feedback: string;
  evidence: EvidenceRef[];
  numeric_check: Record<string, unknown>;
  model: string | null;
  warnings: string[];
  evaluator_version: string;
  created_at: string;
}

export interface StateHistoryItem {
  state: ConceptState;
  previous_state: ConceptState | null;
  rule: string;
  evaluation_id: string;
  turn_label: string;
  occurred_at: string;
}

export interface ConceptStateOut {
  concept_id: string;
  name: string;
  topic: string;
  ncert_sections: string[];
  state: ConceptState;
  rule: string;
  counts: Record<string, number>;
  evidence: TurnRef[];
  history: StateHistoryItem[];
}

export interface MisconceptionHistoryItem {
  status: MisconceptionStatus;
  previous_status: MisconceptionStatus | null;
  rule: string;
  evaluation_id: string;
  turn_label: string;
  occurred_at: string;
  supporting: TurnRef[];
  counter: TurnRef[];
}

export interface MisconceptionOut {
  code: string;
  description: string;
  concepts: string[];
  status: MisconceptionStatus;
  changed: boolean;
  supporting: TurnRef[];
  counter: TurnRef[];
  history: MisconceptionHistoryItem[];
}

export interface TextbookRef {
  chunk_id: string;
  source_id: string;
  section: string | null;
  section_title: string | null;
  page_start: number | null;
  page_end: number | null;
  url: string;
}

export interface PreviousRecommendation {
  activity: Activity;
  concept_id: string;
  rule: string;
  turn_label: string;
  occurred_at: string;
}

export interface RecommendationOut {
  topic: string;
  concept_id: string;
  concept_name: string;
  activity: Activity;
  rule: string;
  rationale: string;
  task_prompt: string;
  evidence: TurnRef[];
  textbook_refs: TextbookRef[];
  based_on: string;
  occurred_at: string;
  previous: PreviousRecommendation[];
}

export interface LearningStateResponse {
  student_id: string;
  evaluator_version: string;
  taxonomy_version: number;
  evaluated_answers: number;
  unevaluated_imported_answers: number;
  current_topic: string | null;
  evaluations: EvaluationOut[];
  concepts: ConceptStateOut[];
  misconceptions: MisconceptionOut[];
  recommendations: RecommendationOut[];
}

export interface EvaluateMessageRequest {
  student_id: string;
}

export interface EvaluateMessageResponse {
  created: boolean;
  evaluation: EvaluationOut;
  learning_state: LearningStateResponse;
}

export interface PatternOut {
  label: string;
  count: number;
  evidence: TurnRef[];
}

export interface SessionProgress {
  session_id: string;
  label: string;
  topic: string | null;
  answers: number;
  verdicts: Record<string, number>;
  concept_states: Record<string, ConceptState>;
}

export interface ReportStatement {
  text: string;
  evidence: TurnRef[];
}

export interface LearningReport {
  student_id: string;
  generated_at: string;
  evaluator_version: string;
  answers_evaluated: number;
  verdicts: Record<string, number>;
  progression: SessionProgress[];
  changes: ReportStatement[];
  patterns: PatternOut[];
  concepts: ConceptStateOut[];
  open_misconceptions: MisconceptionOut[];
  resolved_misconceptions: MisconceptionOut[];
  recommendations: RecommendationOut[];
  limitations: string[];
}
