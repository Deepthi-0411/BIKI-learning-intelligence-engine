/**
 * The one Axios client for the BIKI backend. Every endpoint used by the UI is here; each exists in
 * backend/app/api/ (students.py, sessions.py, health.py, sources.py, learning.py). No provider keys ever pass
 * through the browser: the backend calls Gemini itself.
 */
import axios, { AxiosError } from "axios";
import type {
  CreateSessionRequest,
  ErrorResponse,
  EvaluateMessageResponse,
  LearningReport,
  LearningStateResponse,
  LivenessResponse,
  MessageDiagnostics,
  ModelsResponse,
  PostMessageRequest,
  ReadinessResponse,
  SessionOut,
  SessionTimeline,
  SourceOut,
  StudentOut,
  TutorResponse,
} from "@/types/api";

const BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api";
const MESSAGE_TIMEOUT_MS = Number(import.meta.env.VITE_MESSAGE_TIMEOUT_MS) || 120_000;

export const http = axios.create({
  baseURL: BASE_URL,
  timeout: 15_000,
  headers: { "Content-Type": "application/json", Accept: "application/json" },
});

/** A normalised API failure the UI can show and act on. */
export class ApiFailure extends Error {
  /** HTTP status, or null for network errors and timeouts. */
  readonly status: number | null;
  /** Backend `error.code` (e.g. message_in_progress) or a client code: timeout, network_error. */
  readonly code: string;
  readonly requestId: string | null;
  /** True when sending the same request again may succeed. */
  readonly retryable: boolean;

  constructor(status: number | null, code: string, message: string, requestId: string | null) {
    super(message);
    this.name = "ApiFailure";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.retryable = status === null || status === 429 || status >= 500 || code === "message_in_progress";
  }
}

function isErrorResponse(body: unknown): body is ErrorResponse {
  return (
    typeof body === "object" &&
    body !== null &&
    "error" in body &&
    typeof (body as ErrorResponse).error?.code === "string"
  );
}

export function toApiFailure(err: unknown): ApiFailure {
  if (err instanceof ApiFailure) return err;
  if (err instanceof AxiosError) {
    if (err.code === AxiosError.ECONNABORTED || err.code === AxiosError.ETIMEDOUT) {
      return new ApiFailure(null, "timeout", "The server did not answer in time.", null);
    }
    const res = err.response;
    if (!res) {
      return new ApiFailure(null, "network_error", "Cannot reach the BIKI backend. Is it running?", null);
    }
    const requestId = (res.headers?.["x-request-id"] as string | undefined) ?? null;
    if (isErrorResponse(res.data)) {
      const e = res.data.error;
      return new ApiFailure(res.status, e.code, e.message, e.request_id ?? requestId);
    }
    // e.g. the Vite proxy's 502/504 when the backend is down, or a non-JSON body.
    const fallback =
      res.status === 502 || res.status === 503 || res.status === 504
        ? "The BIKI backend is unavailable."
        : `Request failed (HTTP ${res.status}).`;
    return new ApiFailure(res.status, `http_${res.status}`, fallback, requestId);
  }
  return new ApiFailure(null, "unknown", err instanceof Error ? err.message : String(err), null);
}

async function call<T>(p: Promise<{ data: T }>): Promise<T> {
  try {
    return (await p).data;
  } catch (err) {
    throw toApiFailure(err);
  }
}

const enc = encodeURIComponent;

export const api = {
  health: () => call(http.get<LivenessResponse>("/health")),
  /** 503 carries a ReadinessResponse body too; callers get it via ApiFailure only as http_503. */
  ready: () => call(http.get<ReadinessResponse>("/health/ready")),
  models: () => call(http.get<ModelsResponse>("/health/models")),

  listStudents: () => call(http.get<StudentOut[]>("/students")),
  listStudentSessions: (studentId: string) =>
    call(http.get<SessionOut[]>(`/students/${enc(studentId)}/sessions`)),

  createSession: (body: CreateSessionRequest) => call(http.post<SessionOut>("/sessions", body)),
  getSession: (sessionId: string, studentId?: string) =>
    call(
      http.get<SessionOut>(`/sessions/${enc(sessionId)}`, {
        params: studentId ? { student_id: studentId } : undefined,
      }),
    ),
  getTimeline: (sessionId: string, studentId?: string) =>
    call(
      http.get<SessionTimeline>(`/sessions/${enc(sessionId)}/messages`, {
        params: studentId ? { student_id: studentId } : undefined,
      }),
    ),
  /**
   * POST a student message. `client_message_id` is the idempotency key: resend the same key
   * (same content and mode) to retry a provider_error or a timed-out request without duplicating it.
   */
  postMessage: (sessionId: string, body: PostMessageRequest, signal?: AbortSignal) =>
    call(
      http.post<TutorResponse>(`/sessions/${enc(sessionId)}/messages`, body, {
        timeout: MESSAGE_TIMEOUT_MS,
        signal,
      }),
    ),
  getDiagnostics: (sessionId: string, opts: { studentId?: string; messageId?: string } = {}) =>
    call(
      http.get<MessageDiagnostics>(`/sessions/${enc(sessionId)}/diagnostics`, {
        params: {
          ...(opts.studentId ? { student_id: opts.studentId } : {}),
          ...(opts.messageId ? { message_id: opts.messageId } : {}),
        },
      }),
    ),
  getSource: (sourceId: string) => call(http.get<SourceOut>(`/sources/${enc(sourceId)}`)),

  // Level 2: learning intelligence
  learningState: (studentId: string) =>
    call(http.get<LearningStateResponse>(`/students/${enc(studentId)}/learning-state`)),
  learningReport: (studentId: string) =>
    call(http.get<LearningReport>(`/students/${enc(studentId)}/learning-report`)),
  /** Evaluates a student's answer to the tutor's previous question (one model call). */
  evaluateMessage: (sessionId: string, messageId: string, studentId: string) =>
    call(
      http.post<EvaluateMessageResponse>(
        `/sessions/${enc(sessionId)}/messages/${enc(messageId)}/evaluation`,
        { student_id: studentId },
        { timeout: MESSAGE_TIMEOUT_MS },
      ),
    ),
};

/** A fresh idempotency key matching ^[A-Za-z0-9._:-]{1,64}$ (backend CLIENT_MESSAGE_ID_PATTERN). */
export function newClientMessageId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `cm-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}
