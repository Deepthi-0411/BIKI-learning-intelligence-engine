import type { ApiFailure } from "@/services/api";
import type {
  EvidenceItem,
  LearningMode,
  ResolvedCitation,
  SelfReportedConfidence,
  SessionOrigin,
  TimelineItem,
  TutorDiagnostics,
  TutorResponse,
} from "@/types/api";

/** Tutor statuses that end a turn (backend history_service.FINAL_TUTOR_STATUSES). */
export const FINAL_TUTOR_STATUSES = [
  "answered",
  "clarification_needed",
  "insufficient_evidence",
  "out_of_scope",
] as const;

export function isFinalStatus(status: string | null | undefined): boolean {
  return !!status && (FINAL_TUTOR_STATUSES as readonly string[]).includes(status);
}

export type LoadState = "idle" | "loading" | "ready" | "error";

/** One bubble in the conversation view. */
export interface ChatEntry {
  key: string;
  role: "student" | "tutor";
  origin: SessionOrigin;
  kind: TimelineItem["kind"];
  content: string;
  timestamp: string;
  mode: LearningMode | null;
  /** Live tutor: answer status. Live student: pending/complete. Imported: null. */
  status: string | null;
  /** Live tutor message id (the timeline item_id), used for GET /diagnostics?message_id=. */
  messageId: string | null;
  citations: ResolvedCitation[] | null;
  confidence: SelfReportedConfidence | null;
  /** Full reply when it was received in this browser session (richer than the stored timeline). */
  response?: TutorResponse;
  /** Live tutor: Challenge state (from the reply, or from the stored timeline after a reload). */
  awaitingAttempt?: boolean;
  hintLevel?: number;
}

/** The student message currently being sent, or the last one that failed. */
export interface PendingTurn {
  clientMessageId: string;
  sessionId: string;
  content: string;
  mode: LearningMode;
  state: "sending" | "failed";
  startedAt: number;
  /** When the last attempt failed (for retry-after countdowns). */
  endedAt: number | null;
  attempts: number;
  /** HTTP / network failure of the last attempt. */
  failure: ApiFailure | null;
  /** A 200 reply whose status is provider_error / invalid_output (the backend kept the message). */
  reply: TutorResponse | null;
  /**
   * Restored after a page reload from the locally saved key: the unanswered message and its failed
   * reply are already in the stored timeline, so only the retry control is shown.
   */
  restored?: { lastStatus: string | null; retryAt: number | null };
}

/** What the diagnostics column shows for the selected tutor message. */
export type DiagnosticsSubject =
  | { kind: "none" }
  | { kind: "historical"; entry: ChatEntry }
  | {
      kind: "live";
      messageId: string | null;
      status: string;
      mode: LearningMode | null;
      /** From the reply or from GET /sessions/{id}/diagnostics. */
      diagnostics: TutorDiagnostics | null;
      diagnosticsState: LoadState;
      diagnosticsError: ApiFailure | null;
      /** Only present for replies received in this browser session; the stored timeline has none. */
      evidence: EvidenceItem[] | null;
      citations: ResolvedCitation[] | null;
      response: TutorResponse | null;
    };
