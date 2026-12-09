import { useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";
import type { PendingTurn } from "@/types/chat";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { StatusNotice } from "@/components/StatusNotice";

function fmtWait(s: number): string {
  return s >= 60 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
}

function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [active]);
  return now;
}

interface Explained {
  title: string;
  detail: string;
  retryable: boolean;
  /** Seconds the backend/provider asked us to wait, if it said. */
  waitS: number | null;
}

const SAVED = "Your question is kept here: Retry sends it again without creating a duplicate.";

/**
 * Turn a failure into a truthful, student-facing message, based only on what the backend returned.
 * Provider names, error codes and request ids stay in the diagnostics panel.
 */
function explainFailure(turn: PendingTurn): Explained {
  const r = turn.reply;
  if (r) {
    const d = r.diagnostics;
    if (r.status === "provider_error" && d.error_category === "rate_limited") {
      return {
        title: "BIKI is busy right now",
        detail: `The AI service has reached its usage limit for the moment. ${SAVED}`,
        retryable: true,
        waitS: d.retry_after_s,
      };
    }
    if (r.status === "provider_error") {
      return {
        title:
          d.failed_stage === "embedding"
            ? "BIKI couldn’t search its sources just now"
            : "BIKI couldn’t finish the answer just now",
        detail: `This is usually temporary. ${SAVED}`,
        retryable: true,
        waitS: d.retry_after_s,
      };
    }
    return {
      title: "BIKI couldn’t check its answer",
      detail: "The answer didn’t pass BIKI’s checks, so it isn’t shown. Retry asks again.",
      retryable: true,
      waitS: null,
    };
  }
  const f = turn.failure;
  if (!f && turn.restored) {
    const { retryAt } = turn.restored;
    const from = turn.endedAt ?? turn.startedAt;
    return {
      title: "Your last question hasn’t been answered yet",
      detail: "Retry sends it again without creating a duplicate.",
      retryable: true,
      waitS: retryAt && retryAt > from ? Math.ceil((retryAt - from) / 1000) : null,
    };
  }
  if (!f) return { title: "Something went wrong", detail: SAVED, retryable: true, waitS: null };
  switch (f.code) {
    case "timeout":
      return {
        title: "BIKI is taking longer than usual",
        detail:
          "The answer may still be on its way. Retry asks for the same question again: if the answer is " +
          "ready you get it, without a duplicate.",
        retryable: true,
        waitS: null,
      };
    case "message_in_progress":
      return {
        title: "Still working on it",
        detail: "BIKI is still answering this question. Try again in a few seconds.",
        retryable: true,
        waitS: 5,
      };
    case "network_error":
      return {
        title: "BIKI can’t be reached",
        detail: "Check your connection, or that the BIKI server is running, then retry.",
        retryable: true,
        waitS: null,
      };
    case "session_read_only":
    case "session_closed":
      return {
        title: "This conversation is closed",
        detail: "Start a new session to keep asking questions.",
        retryable: false,
        waitS: null,
      };
    case "client_message_id_conflict":
    case "validation_error":
      return {
        title: "This message couldn’t be sent",
        detail: "Check that it isn’t empty or longer than 2,000 characters, then send it again.",
        retryable: false,
        waitS: null,
      };
  }
  if (f.status === 429) {
    return {
      title: "BIKI is busy right now",
      detail: "Too many questions at once. Please retry in a moment.",
      retryable: true,
      waitS: null,
    };
  }
  if (f.status !== null && f.status >= 500) {
    return {
      title: f.status === 503 ? "BIKI isn’t available right now" : "Something went wrong on BIKI’s side",
      detail: SAVED,
      retryable: true,
      waitS: null,
    };
  }
  return { title: "Something went wrong", detail: "Please try again.", retryable: f.retryable, waitS: null };
}

export function PendingTurnView({ turn, onRetry }: { turn: PendingTurn; onRetry: () => void }) {
  const sending = turn.state === "sending";
  const explained = sending ? null : explainFailure(turn);
  const waitUntil =
    explained?.waitS && explained.waitS > 0
      ? (turn.endedAt ?? turn.startedAt) + explained.waitS * 1000
      : null;
  const now = useNow(sending || waitUntil !== null);
  const elapsed = Math.max(0, Math.round((now - turn.startedAt) / 1000));
  const waitLeft = waitUntil ? Math.max(0, Math.ceil((waitUntil - now) / 1000)) : 0;

  return (
    <div className="space-y-3">
      {/* A restored turn's message is already in the stored timeline above. */}
      {!turn.restored && (
        <article
          aria-label="Student message"
          className="ml-auto w-fit max-w-[92%] rounded-xl bg-bubble px-4 py-3 opacity-90 sm:max-w-[78%]"
        >
          <header className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wide text-muted">
            <span>Student</span>
            <Badge>{turn.mode}</Badge>
            {sending ? <Badge tone="info">sending</Badge> : <Badge tone="warn">not answered</Badge>}
          </header>
          <p className="mt-1 whitespace-pre-wrap break-words text-[15px] text-ink">{turn.content}</p>
        </article>
      )}

      {sending ? (
        <StatusNotice
          tone="loading"
          live
          title={`BIKI is preparing a grounded answer… ${elapsed}s`}
          className="mr-auto max-w-[96%] sm:max-w-[88%]"
        >
          Searching BIKI’s sources and writing the answer. This can take up to a minute
          {turn.attempts > 1 ? ` (attempt ${turn.attempts})` : ""}.
        </StatusNotice>
      ) : (
        explained && (
          <StatusNotice
            tone="danger"
            title={explained.title}
            className="mr-auto max-w-[96%] sm:max-w-[88%]"
            action={
              explained.retryable && (
                <Button size="sm" variant="outline" onClick={onRetry} disabled={waitLeft > 0}>
                  <RotateCcw aria-hidden />
                  {waitLeft > 0 ? `Retry in ${fmtWait(waitLeft)}` : "Retry"}
                </Button>
              )
            }
          >
            {explained.detail}
            {turn.attempts > 1 && <> Attempts so far: {turn.attempts}.</>}
          </StatusNotice>
        )
      )}
    </div>
  );
}
