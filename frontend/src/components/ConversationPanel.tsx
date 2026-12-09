import { useEffect, useRef } from "react";
import { BarChart3, Lightbulb, MessagesSquare } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusNotice } from "@/components/StatusNotice";
import { StudentSessionSelector } from "@/components/StudentSessionSelector";
import { LearningModeSelector } from "@/components/LearningModeSelector";
import { ChatMessage } from "@/components/ChatMessage";
import { ChatInput } from "@/components/ChatInput";
import { PendingTurnView } from "@/components/PendingTurnView";
import type { Conversation } from "@/hooks/useConversation";

const MODE_NAME = { learn: "Learn", challenge: "Challenge", research: "Research" } as const;
const DRAFT_TEXT = {
  learn:
    "Ask anything about motion, force or Newton’s laws, for example “Why do we jerk forward when a bus brakes?” Then keep asking: every follow-up builds on the last answer.",
  challenge:
    "Name a topic to be tested on, for example “Test me on Newton’s third law.” BIKI asks you a question and gives hints until you get it.",
  research:
    "Ask how a Class 9 idea shows up in real space missions, for example “How does ISRO’s rocket use action and reaction?”",
} as const;

// Sent as the student's own message, so the request is visible in the conversation and in history.
// There is deliberately no "Show the answer" button: BIKI is there to help the student work it out.
const HINT_REQUEST = "Can I have a hint, please?";

interface Props {
  c: Conversation;
  onShowDiagnostics: (key: string) => void;
}

export function ConversationPanel({ c, onShowDiagnostics }: Props) {
  const logRef = useRef<HTMLDivElement>(null);
  const sending = c.pending?.state === "sending";
  const student = c.students.find((s) => s.student_id === c.studentId) ?? null;
  const session = c.session;
  // The turn in flight (or failed) belongs to one mode's chat box.
  const pendingHere =
    !!c.pending &&
    c.pending.sessionId === c.sessionId &&
    (session?.origin !== "live" || c.pending.mode === c.mode);

  // Bring the newest turn into view: the end while waiting, the start of a new reply (long answers
  // should be read from the top).
  const lastCount = useRef(0);
  useEffect(() => {
    const el = logRef.current;
    if (!el || c.timelineState === "loading") return;
    const grew = c.entries.length > lastCount.current && lastCount.current > 0;
    lastCount.current = c.entries.length;
    const replies = el.querySelectorAll<HTMLElement>("article[data-role=tutor]");
    const target = grew && !c.pending ? replies[replies.length - 1] : null;
    if (target) el.scrollTop = Math.max(0, target.offsetTop - 12);
    else el.scrollTop = el.scrollHeight;
  }, [c.entries.length, c.pending, c.timelineState]);

  const disabledReason = !c.studentId
    ? "Select a student first."
    : c.draft
      ? c.creating
        ? "Starting the conversation…"
        : null
      : !session
        ? "Create or select a session to start."
        : !session.writable
          ? "This historical session is read-only. Create a new session to ask BIKI."
          : session.status !== "active"
            ? "This session is closed."
            : c.timelineState === "loading"
              ? "Loading the conversation…"
              : null;

  const placeholder =
    c.mode === "challenge" && c.awaitingAttempt
      ? "Type your attempt at BIKI's question…"
      : "Enter a question, follow-up or answer…";

  const grade = student?.grade;

  return (
    <Card aria-labelledby="conversation-title" className="@container flex min-w-0 flex-col gap-4">
      <h2 id="conversation-title" className="text-xl font-semibold text-ink sm:text-2xl">
        Learn with BIKI <span className="font-normal text-faint">·</span>{" "}
        <span className="font-normal text-muted">your physics study partner</span>
      </h2>

      <StudentSessionSelector c={c} locked={sending} />

      <p className="text-sm text-muted sm:text-[15px]">
        {grade !== undefined ? `Class ${grade}` : "Class —"} · Science (Physics) ·{" "}
        {c.draft ? (
          <span>
            New {MODE_NAME[c.mode]} conversation
            <span className="text-faint"> · saved when you send your first message</span>
          </span>
        ) : (
          (session?.topic ?? <span className="italic">no topic set for this session</span>)
        )}
        {session && !c.draft && (
          <span className="text-faint">
            {" "}
            · {session.origin === "imported" ? "historical dataset session" : "live session"}
            {student?.is_synthetic ? " · synthetic student" : ""}
          </span>
        )}
      </p>

      <LearningModeSelector value={c.mode} onChange={c.setMode} disabled={sending} />

      <div className="flex min-h-0 flex-col rounded-xl border border-line bg-[#f7f9fc]">
        <div className="flex items-center justify-between gap-2 px-4 pb-1 pt-3">
          <h3 className="text-[13px] font-semibold text-muted">
            {session?.origin === "live" ? `${MODE_NAME[c.mode]} conversation` : "Conversation history"}
          </h3>
          {session && (
            <span className="text-xs text-faint">
              {session.origin === "imported"
                ? `${session.item_count} dataset records`
                : `${c.entries.length} messages`}
            </span>
          )}
        </div>
        <div
          ref={logRef}
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-label="Conversation history"
          // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scroll container must be reachable by keyboard to scroll it (WCAG 2.1.1)
          tabIndex={0}
          className="relative max-h-[60vh] min-h-56 space-y-3 overflow-y-auto px-3 pb-4 pt-2 sm:px-4 md:h-[min(56vh,620px)] md:max-h-none"
        >
          {c.timelineState === "loading" && (
            <StatusNotice tone="loading" title="Loading conversation…" live />
          )}
          {c.timelineState === "error" && c.timelineError && (
            <StatusNotice
              tone="danger"
              title="Could not load this conversation"
              action={
                <Button size="sm" variant="outline" onClick={() => void c.reloadTimeline()}>
                  Retry
                </Button>
              }
            >
              {c.timelineError.message}
            </StatusNotice>
          )}
          {c.draft && !c.pending && (
            <EmptyState title={`New ${MODE_NAME[c.mode]} conversation`} text={DRAFT_TEXT[c.mode]} />
          )}
          {!c.draft && c.timelineState === "idle" && !session && c.sessionsState === "ready" && (
            <EmptyState
              title="No session selected"
              text="Create a new session to start a conversation with BIKI."
            />
          )}
          {c.timelineState === "ready" && c.entries.length === 0 && !pendingHere && (
            <EmptyState
              title={`No ${MODE_NAME[c.mode]} messages in this session yet`}
              text={`${DRAFT_TEXT[c.mode]} Your other modes keep their own conversations; switch back any time.`}
            />
          )}

          {session?.origin === "imported" && c.timelineState === "ready" && (
            <StatusNotice tone="info" title="Historical dataset session (read-only)">
              These turns come from the supplied student-interaction dataset. The tutor turns are historical,
              not answers generated or verified by BIKI.
            </StatusNotice>
          )}

          {c.entries.map((e) => (
            <ChatMessage
              key={e.key}
              entry={e}
              active={e.role === "tutor" && e.key === c.activeTutorKey}
              onShowDiagnostics={onShowDiagnostics}
            />
          ))}
          {pendingHere && c.pending && <PendingTurnView turn={c.pending} onRetry={c.retry} />}
        </div>
      </div>

      {c.mode === "challenge" && c.awaitingAttempt && !sending && (
        <div className="-mb-1 flex flex-wrap items-center gap-x-3 gap-y-2">
          <output className="flex items-center gap-1.5 text-sm text-navy">
            <Lightbulb aria-hidden className="size-4" />
            Your turn
            {c.lastHintLevel > 0 ? ` · hint ${c.lastHintLevel} given` : ""}
          </output>
          <div className="ml-auto flex gap-2">
            <Button size="sm" variant="outline" onClick={() => c.send(HINT_REQUEST)}>
              Give me a hint
            </Button>
          </div>
        </div>
      )}

      <ChatInput
        onSend={c.send}
        disabled={!!disabledReason}
        sending={sending}
        placeholder={placeholder}
        disabledReason={disabledReason}
      />

      {session && !session.writable && (
        <div className="-mt-2">
          <Button variant="soft" size="sm" onClick={() => void c.createSession(session.topic ?? undefined)}>
            Start a new live session{session.topic ? ` on “${session.topic}”` : ""}
          </Button>
        </div>
      )}

      <div className="flex items-center justify-between gap-3 border-t border-line-soft pt-3 md:hidden">
        <span className="text-xs text-muted">Model, sources and scores for the selected reply</span>
        <Button size="sm" variant="outline" onClick={() => onShowDiagnostics(c.activeTutorKey ?? "")}>
          <BarChart3 aria-hidden />
          Diagnostics
        </Button>
      </div>
    </Card>
  );
}

function EmptyState({ title, text }: { title: string; text: string }) {
  return (
    <div className="flex flex-col items-center gap-2 px-4 py-10 text-center">
      <MessagesSquare aria-hidden className="size-8 text-faint" />
      <p className="font-medium text-ink">{title}</p>
      <p className="max-w-sm text-sm text-muted">{text}</p>
    </div>
  );
}
