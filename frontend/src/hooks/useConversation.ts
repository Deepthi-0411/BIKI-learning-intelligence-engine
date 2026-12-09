/**
 * All conversation state: students, sessions, the session timeline, sending (with idempotent
 * retry) and the diagnostics of the selected tutor reply. Everything shown comes from the backend.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiFailure, newClientMessageId, toApiFailure } from "@/services/api";
import { isTestRun } from "@/lib/format";
import type {
  LearningMode,
  MessageDiagnostics,
  SessionOut,
  SessionTimeline,
  StudentOut,
  TimelineItem,
  TutorResponse,
} from "@/types/api";
import {
  isFinalStatus,
  type ChatEntry,
  type DiagnosticsSubject,
  type LoadState,
  type PendingTurn,
} from "@/types/chat";

const STORAGE_KEY = "biki.selection.v1";

interface StoredSelection {
  studentId?: string;
  sessionId?: string;
  mode?: LearningMode;
}

function readSelection(): StoredSelection {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") as StoredSelection;
  } catch {
    return {};
  }
}

function writeSelection(sel: StoredSelection) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sel));
  } catch {
    /* storage unavailable: selection just isn't remembered */
  }
}

/**
 * client_message_id of the last unanswered turn per session. The timeline does not return the key,
 * so without this a page reload would lose the ability to retry without duplicating the message.
 */
const FAILED_KEY = "biki.failedTurns.v1";

interface SavedFailedTurn {
  clientMessageId: string;
  content: string;
  mode: LearningMode;
  studentMessageId: string | null;
  /** Epoch ms before which the backend said a retry would be refused (its retry_after_s), if it said. */
  retryAt?: number | null;
}

function readFailed(): Record<string, SavedFailedTurn> {
  try {
    return JSON.parse(localStorage.getItem(FAILED_KEY) || "{}") as Record<string, SavedFailedTurn>;
  } catch {
    return {};
  }
}

function saveFailed(sessionId: string, turn: SavedFailedTurn | null) {
  try {
    const all = readFailed();
    if (turn) all[sessionId] = turn;
    else delete all[sessionId];
    localStorage.setItem(FAILED_KEY, JSON.stringify(all));
  } catch {
    /* storage unavailable */
  }
}

/** Restore the saved unanswered turn if it is still the session's last, pending student message. */
function restoreFailed(data: SessionTimeline): PendingTurn | null {
  const sessionId = data.session.session_id;
  const saved = readFailed()[sessionId];
  if (!saved) return null;
  const students = data.items.filter((i) => i.role === "student");
  const last = students[students.length - 1];
  const matches =
    !!last &&
    last.status === "pending" &&
    last.content === saved.content &&
    (!saved.studentMessageId || saved.studentMessageId === last.item_id);
  if (!matches || !data.session.writable) {
    saveFailed(sessionId, null);
    return null;
  }
  const idx = data.items.indexOf(last);
  const reply = data.items.slice(idx + 1).find((i) => i.role === "tutor");
  return {
    clientMessageId: saved.clientMessageId,
    sessionId,
    content: saved.content,
    mode: saved.mode,
    state: "failed",
    startedAt: Date.now(),
    endedAt: Date.now(),
    attempts: 1,
    failure: null,
    reply: null,
    restored: { lastStatus: reply?.status ?? null, retryAt: saved.retryAt ?? null },
  };
}

function itemToEntry(item: TimelineItem, responses: Map<string, TutorResponse>): ChatEntry {
  const isLiveTutor = item.origin === "live" && item.role === "tutor";
  return {
    key: item.item_id,
    role: item.role,
    origin: item.origin,
    kind: item.kind,
    content: item.content,
    timestamp: item.timestamp,
    mode: item.mode,
    status: item.status,
    messageId: isLiveTutor ? item.item_id : null,
    citations: item.citations,
    confidence: item.self_reported_confidence,
    response: isLiveTutor ? responses.get(item.item_id) : undefined,
    awaitingAttempt: item.awaiting_student_attempt ?? undefined,
    hintLevel: item.hint_level ?? undefined,
  };
}

function replyEntries(turn: PendingTurn, reply: TutorResponse): ChatEntry[] {
  return [
    {
      key: reply.student_message_id,
      role: "student",
      origin: "live",
      kind: "message",
      content: turn.content,
      timestamp: reply.created_at,
      mode: turn.mode,
      status: isFinalStatus(reply.status) ? "complete" : "pending",
      messageId: null,
      citations: null,
      confidence: null,
    },
    {
      key: reply.message_id,
      role: "tutor",
      origin: "live",
      kind: "message",
      content: reply.answer,
      timestamp: reply.created_at,
      mode: reply.mode,
      status: reply.status,
      messageId: reply.message_id,
      citations: reply.citations,
      confidence: null,
      response: reply,
      awaitingAttempt: reply.awaiting_student_attempt,
      hintLevel: reply.hint_level,
    },
  ];
}

const MODE_LABEL: Record<LearningMode, string> = {
  learn: "Learn",
  challenge: "Challenge",
  research: "Research",
};

/** Name of a conversation started from a mode page: "Challenge · Test me on friction". */
function draftTopic(mode: LearningMode, firstMessage: string): string {
  const words = firstMessage.replace(/\s+/g, " ").trim();
  const short = words.length > 80 ? `${words.slice(0, 79).trimEnd()}…` : words;
  return `${MODE_LABEL[mode]} · ${short}`;
}

interface StoredDiag {
  state: LoadState;
  data: MessageDiagnostics | null;
  error: ApiFailure | null;
}

export function useConversation() {
  const initial = useRef(readSelection()).current;

  const [students, setStudents] = useState<StudentOut[]>([]);
  const [studentsState, setStudentsState] = useState<LoadState>("idle");
  const [studentsError, setStudentsError] = useState<ApiFailure | null>(null);
  const [studentId, setStudentId] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionOut[]>([]);
  const [sessionsState, setSessionsState] = useState<LoadState>("idle");
  const [sessionsError, setSessionsError] = useState<ApiFailure | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);

  const [timeline, setTimeline] = useState<SessionTimeline | null>(null);
  const [timelineState, setTimelineState] = useState<LoadState>("idle");
  const [timelineError, setTimelineError] = useState<ApiFailure | null>(null);
  const [localEntries, setLocalEntries] = useState<ChatEntry[]>([]);

  const [mode, setModeState] = useState<LearningMode>(initial.mode ?? "learn");
  /** A blank page for `mode`: no session yet; one is created when the first message is sent. */
  const [draft, setDraft] = useState(false);
  /** The session just created from a draft: its (empty) timeline is set locally, not fetched. */
  const justCreated = useRef<string | null>(null);
  const [pending, setPending] = useState<PendingTurn | null>(null);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<ApiFailure | null>(null);

  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [storedDiag, setStoredDiag] = useState<Record<string, StoredDiag>>({});

  /** Replies received in this browser session, by tutor message id (survive session switches). */
  const responses = useRef(new Map<string, TutorResponse>());
  const timelineReq = useRef(0);
  const sessionsReq = useRef(0);

  // ------------------------------------------------------------------ students
  const loadStudents = useCallback(async () => {
    setStudentsState("loading");
    setStudentsError(null);
    try {
      const list = await api.listStudents();
      setStudents(list);
      setStudentsState("ready");
      setStudentId((current) => {
        if (current && list.some((s) => s.student_id === current)) return current;
        const remembered = list.find((s) => s.student_id === initial.studentId);
        return (remembered ?? list[0])?.student_id ?? null;
      });
    } catch (err) {
      setStudentsError(toApiFailure(err));
      setStudentsState("error");
    }
  }, [initial.studentId]);

  useEffect(() => {
    void loadStudents();
  }, [loadStudents]);

  // ------------------------------------------------------------------ sessions
  const loadSessions = useCallback(
    async (forStudent: string, prefer?: string | null) => {
      const req = ++sessionsReq.current;
      setSessionsState("loading");
      setSessionsError(null);
      try {
        const list = await api.listStudentSessions(forStudent);
        if (req !== sessionsReq.current) return;
        setSessions(list);
        setSessionsState("ready");
        setSessionId((current) => {
          for (const candidate of [prefer, current, initial.sessionId]) {
            if (candidate && list.some((s) => s.session_id === candidate)) return candidate;
          }
          return (list.find((s) => !isTestRun(s)) ?? list[0])?.session_id ?? null;
        });
      } catch (err) {
        if (req !== sessionsReq.current) return;
        setSessions([]);
        setSessionId(null);
        setSessionsError(toApiFailure(err));
        setSessionsState("error");
      }
    },
    [initial.sessionId],
  );

  useEffect(() => {
    if (!studentId) return;
    setSessions([]);
    setSessionId(null);
    void loadSessions(studentId);
  }, [studentId, loadSessions]);

  // ------------------------------------------------------------------ timeline
  const loadTimeline = useCallback(async (forSession: string, forStudent: string) => {
    const req = ++timelineReq.current;
    setTimelineState("loading");
    setTimelineError(null);
    try {
      const data = await api.getTimeline(forSession, forStudent);
      if (req !== timelineReq.current) return;
      setTimeline(data);
      setLocalEntries([]);
      setPending(restoreFailed(data));
      setTimelineState("ready");
    } catch (err) {
      if (req !== timelineReq.current) return;
      setTimeline(null);
      setTimelineError(toApiFailure(err));
      setTimelineState("error");
    }
  }, []);

  useEffect(() => {
    if (sessionId && justCreated.current === sessionId) {
      justCreated.current = null;
      return;
    }
    setSelectedKey(null);
    setPending(null);
    setLocalEntries([]);
    if (!sessionId || !studentId) {
      setTimeline(null);
      setTimelineState("idle");
      return;
    }
    // Only load a session that belongs to the selected student.
    if (!sessions.some((s) => s.session_id === sessionId && s.student_id === studentId)) return;
    void loadTimeline(sessionId, studentId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, studentId, loadTimeline]);

  useEffect(() => {
    if (!studentId) return; // not loaded yet: keep the remembered selection
    writeSelection({ studentId, sessionId: sessionId ?? undefined, mode });
  }, [studentId, sessionId, mode]);

  const session: SessionOut | null = useMemo(
    () =>
      (timeline?.session.session_id === sessionId ? timeline?.session : null) ??
      sessions.find((s) => s.session_id === sessionId) ??
      null,
    [timeline, sessions, sessionId],
  );

  /** Every message of the session, all modes. */
  const allEntries: ChatEntry[] = useMemo(() => {
    const fromTimeline =
      timeline && timeline.session.session_id === sessionId
        ? timeline.items.map((i) => itemToEntry(i, responses.current))
        : [];
    // A retried turn updates its stored reply in place (same ids): the local copy is the newer one.
    const local = new Map(localEntries.map((e) => [e.key, e]));
    const merged = fromTimeline.map((e) => local.get(e.key) ?? e);
    const seen = new Set(fromTimeline.map((e) => e.key));
    return [...merged, ...localEntries.filter((e) => !seen.has(e.key))];
  }, [timeline, localEntries, sessionId]);

  /**
   * The chat box of the selected mode (owner request, 2026-12-09): a live session holds a separate
   * Learn, Challenge and Research conversation, and each mode shows only its own messages (the
   * backend gives each mode only its own history too). A historical dataset session is shown whole.
   */
  const live = session?.origin === "live";
  const entries: ChatEntry[] = useMemo(
    () => (live ? allEntries.filter((e) => (e.mode ?? mode) === mode) : allEntries),
    [allEntries, live, mode],
  );

  // ------------------------------------------------------------------ actions
  const selectStudent = useCallback((id: string) => {
    setDraft(false);
    setStudentId(id);
    setCreateError(null);
  }, []);

  const selectSession = useCallback((id: string) => {
    setDraft(false);
    setSessionId(id);
    setCreateError(null);
  }, []);

  /**
   * Choosing a learning mode switches to that mode's chat box in the selected session; its
   * conversation is kept until a new session is created (owner request, 2026-12-09). With no session
   * selected, it opens a blank page for that mode; the session is created with the first message.
   */
  const setMode = useCallback(
    (m: LearningMode) => {
      setModeState(m);
      setSelectedKey(null);
      setCreateError(null);
      if (!sessionId) setDraft(true);
    },
    [sessionId],
  );

  const createSession = useCallback(
    async (topic?: string) => {
      if (!studentId) return;
      setCreating(true);
      setCreateError(null);
      try {
        const created = await api.createSession({
          student_id: studentId,
          ...(topic && topic.trim() ? { topic: topic.trim() } : {}),
        });
        await loadSessions(studentId, created.session_id);
        setDraft(false);
        setSessionId(created.session_id);
      } catch (err) {
        setCreateError(toApiFailure(err));
      } finally {
        setCreating(false);
      }
    },
    [studentId, loadSessions],
  );

  const runTurn = useCallback(
    async (turn: PendingTurn) => {
      if (!studentId) return;
      setPending({ ...turn, state: "sending", failure: null, startedAt: Date.now(), endedAt: null });
      setSelectedKey(null);
      try {
        const reply = await api.postMessage(turn.sessionId, {
          student_id: studentId,
          content: turn.content,
          mode: turn.mode,
          client_message_id: turn.clientMessageId,
        });
        responses.current.set(reply.message_id, reply);
        if (isFinalStatus(reply.status)) {
          saveFailed(turn.sessionId, null);
          setLocalEntries((prev) => [...prev, ...replyEntries(turn, reply)]);
          setPending(null);
          setSelectedKey(null); // follow the newest reply
          // Keep item_count / last_activity_at current in the selector, without blocking the UI.
          void api
            .listStudentSessions(studentId)
            .then((list) => setSessions(list))
            .catch(() => undefined);
        } else {
          // provider_error / invalid_output: stored by the backend, the student message stays pending.
          saveFailed(turn.sessionId, {
            clientMessageId: turn.clientMessageId,
            content: turn.content,
            mode: turn.mode,
            studentMessageId: reply.student_message_id,
            retryAt: reply.diagnostics.retry_after_s
              ? Date.now() + reply.diagnostics.retry_after_s * 1000
              : null,
          });
          setPending({
            ...turn,
            state: "failed",
            reply,
            failure: null,
            endedAt: Date.now(),
            restored: turn.restored,
          });
        }
      } catch (err) {
        const failure = toApiFailure(err);
        // Keep the key only when resending it can still help (timeouts, 5xx, 429, in progress).
        saveFailed(
          turn.sessionId,
          failure.retryable
            ? {
                clientMessageId: turn.clientMessageId,
                content: turn.content,
                mode: turn.mode,
                studentMessageId: null,
              }
            : null,
        );
        setPending({
          ...turn,
          state: "failed",
          reply: null,
          failure,
          endedAt: Date.now(),
          restored: turn.restored,
        });
      }
    },
    [studentId],
  );

  const startFromDraft = useCallback(
    async (text: string, turnMode: LearningMode = mode) => {
      if (!studentId) return;
      setCreating(true);
      setCreateError(null);
      try {
        const created = await api.createSession({ student_id: studentId, topic: draftTopic(turnMode, text) });
        justCreated.current = created.session_id;
        setSessions((prev) => [created, ...prev.filter((s) => s.session_id !== created.session_id)]);
        setTimeline({ session: created, items: [] });
        setTimelineState("ready");
        setTimelineError(null);
        setLocalEntries([]);
        setSelectedKey(null);
        setDraft(false);
        setSessionId(created.session_id);
        void runTurn({
          clientMessageId: newClientMessageId(),
          sessionId: created.session_id,
          content: text,
          mode: turnMode,
          state: "sending",
          startedAt: Date.now(),
          endedAt: null,
          attempts: 1,
          failure: null,
          reply: null,
        });
      } catch (err) {
        setCreateError(toApiFailure(err));
      } finally {
        setCreating(false);
      }
    },
    [studentId, mode, runTurn],
  );

  /** Level 2 "Start this activity": a new Challenge conversation that opens with the given request. */
  const startActivity = useCallback(
    (text: string) => {
      if (!studentId || creating || pending?.state === "sending") return false;
      setModeState("challenge");
      void startFromDraft(text, "challenge");
      return true;
    },
    [studentId, creating, pending, startFromDraft],
  );

  const send = useCallback(
    (content: string) => {
      const text = content.trim();
      if (text && draft) {
        if (creating || pending?.state === "sending") return false;
        void startFromDraft(text);
        return true;
      }
      if (!text || !sessionId || !session?.writable) return false;
      if (pending?.state === "sending") return false;
      if (pending?.state === "failed") {
        // Keep the unanswered message visible in the history before moving on.
        const failed = pending;
        saveFailed(failed.sessionId, null);
        if (!failed.restored)
          setLocalEntries((prev) => [
            ...prev,
            ...(failed.reply
              ? replyEntries(failed, failed.reply)
              : [
                  {
                    key: `unsent:${failed.clientMessageId}`,
                    role: "student" as const,
                    origin: "live" as const,
                    kind: "message" as const,
                    content: failed.content,
                    timestamp: new Date(failed.startedAt).toISOString(),
                    mode: failed.mode,
                    status: "not_answered",
                    messageId: null,
                    citations: null,
                    confidence: null,
                  },
                ]),
          ]);
      }
      void runTurn({
        clientMessageId: newClientMessageId(),
        sessionId,
        content: text,
        mode,
        state: "sending",
        startedAt: Date.now(),
        endedAt: null,
        attempts: 1,
        failure: null,
        reply: null,
      });
      return true;
    },
    [sessionId, session, pending, mode, runTurn, draft, creating, startFromDraft],
  );

  /** Resend the failed turn with the SAME client_message_id, content and mode (idempotent). */
  const retry = useCallback(() => {
    if (!pending || pending.state !== "failed") return;
    void runTurn({ ...pending, attempts: pending.attempts + 1 });
  }, [pending, runTurn]);

  // ------------------------------------------------------------------ diagnostics
  const tutorEntries = useMemo(() => entries.filter((e) => e.role === "tutor"), [entries]);

  const selectedEntry: ChatEntry | null = useMemo(() => {
    if (selectedKey) return tutorEntries.find((e) => e.key === selectedKey) ?? null;
    return null;
  }, [selectedKey, tutorEntries]);

  const subject: DiagnosticsSubject = useMemo(() => {
    // Default: the failed reply in flight, else the newest tutor message.
    if (
      pending?.state === "failed" &&
      pending.reply &&
      (!selectedKey || selectedKey === pending.reply.message_id)
    ) {
      const r = pending.reply;
      return {
        kind: "live",
        messageId: r.message_id,
        status: r.status,
        mode: r.mode,
        diagnostics: r.diagnostics,
        diagnosticsState: "ready",
        diagnosticsError: null,
        evidence: r.evidence,
        citations: r.citations,
        response: r,
      };
    }
    const entry = selectedEntry ?? tutorEntries[tutorEntries.length - 1] ?? null;
    if (!entry) return { kind: "none" };
    if (entry.origin === "imported") return { kind: "historical", entry };
    if (entry.response) {
      const r = entry.response;
      return {
        kind: "live",
        messageId: r.message_id,
        status: r.status,
        mode: r.mode,
        diagnostics: r.diagnostics,
        diagnosticsState: "ready",
        diagnosticsError: null,
        evidence: r.evidence,
        citations: r.citations,
        response: r,
      };
    }
    const stored = entry.messageId ? storedDiag[entry.messageId] : undefined;
    return {
      kind: "live",
      messageId: entry.messageId,
      status: entry.status ?? "unknown",
      mode: entry.mode,
      diagnostics: stored?.data?.diagnostics ?? null,
      diagnosticsState: stored?.state ?? "loading",
      diagnosticsError: stored?.error ?? null,
      evidence: null,
      citations: entry.citations,
      response: null,
    };
  }, [selectedKey, selectedEntry, tutorEntries, pending, storedDiag]);

  const subjectKey = subject.kind === "live" ? subject.messageId : null;
  const needsStored = subject.kind === "live" && !subject.response && !!subjectKey && !storedDiag[subjectKey];

  const loadStoredDiagnostics = useCallback(
    async (messageId: string) => {
      if (!sessionId) return;
      setStoredDiag((prev) => ({ ...prev, [messageId]: { state: "loading", data: null, error: null } }));
      try {
        const data = await api.getDiagnostics(sessionId, {
          studentId: studentId ?? undefined,
          messageId,
        });
        setStoredDiag((prev) => ({ ...prev, [messageId]: { state: "ready", data, error: null } }));
      } catch (err) {
        setStoredDiag((prev) => ({
          ...prev,
          [messageId]: { state: "error", data: null, error: toApiFailure(err) },
        }));
      }
    },
    [sessionId, studentId],
  );

  useEffect(() => {
    if (needsStored && subjectKey) void loadStoredDiagnostics(subjectKey);
  }, [needsStored, subjectKey, loadStoredDiagnostics]);

  const activeTutorKey =
    subject.kind === "historical"
      ? subject.entry.key
      : subject.kind === "live"
        ? (subject.messageId ?? null)
        : null;

  /** Challenge mode: is BIKI waiting for the student's own attempt? (from the newest reply). */
  const lastReply = tutorEntries.findLast((e) => e.response)?.response ?? null;
  const lastTutor = tutorEntries[tutorEntries.length - 1] ?? null;
  // From the newest tutor turn: its live reply, or the stored timeline state after a reload.
  const awaitingAttempt =
    lastTutor?.response?.awaiting_student_attempt ?? lastTutor?.awaitingAttempt ?? false;
  const lastHintLevel = awaitingAttempt ? (lastTutor?.response?.hint_level ?? lastTutor?.hintLevel ?? 0) : 0;

  // Opening a live conversation restores the mode it was held in (its newest message's mode), so a
  // Challenge with an open question continues as Challenge. Runs once per opened session.
  const sessionMode = live ? (allEntries.findLast((e) => e.mode)?.mode ?? null) : null;
  const autoModeFor = useRef<string | null>(null);
  const usedRemembered = useRef(false);
  // Every opening counts: reopening a conversation (e.g. the one just started from a mode page)
  // restores its mode again.
  useEffect(() => {
    autoModeFor.current = null;
  }, [sessionId]);
  // Wait until the loaded timeline is this session's own (right after a switch it is still the old one).
  const loadedSessionId = timeline?.session.session_id ?? null;
  useEffect(() => {
    if (timelineState !== "ready" || !sessionId || loadedSessionId !== sessionId) return;
    if (autoModeFor.current === sessionId) return;
    autoModeFor.current = sessionId;
    // A page reload reopens the remembered session in the mode chat box last chosen, once.
    if (!usedRemembered.current && sessionId === initial.sessionId && initial.mode) {
      usedRemembered.current = true;
      return;
    }
    usedRemembered.current = true;
    if (sessionMode) setModeState(sessionMode);
  }, [timelineState, sessionId, loadedSessionId, sessionMode, initial.sessionId, initial.mode]);

  return {
    students,
    studentsState,
    studentsError,
    studentId,
    selectStudent,
    reloadStudents: loadStudents,

    sessions,
    sessionsState,
    sessionsError,
    sessionId,
    session,
    selectSession,
    reloadSessions: () => (studentId ? loadSessions(studentId) : Promise.resolve()),
    createSession,
    creating,
    createError,

    timelineState,
    timelineError,
    reloadTimeline: () => (sessionId && studentId ? loadTimeline(sessionId, studentId) : Promise.resolve()),
    entries,
    allEntries,

    mode,
    setMode,
    draft,
    pending,
    send,
    startActivity,
    retry,
    awaitingAttempt,
    lastHintLevel,
    lastReply,

    subject,
    activeTutorKey,
    selectTutor: setSelectedKey,
    reloadDiagnostics: () => (subjectKey ? loadStoredDiagnostics(subjectKey) : Promise.resolve()),
  };
}

export type Conversation = ReturnType<typeof useConversation>;
