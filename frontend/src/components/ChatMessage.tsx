import { lazy, Suspense } from "react";
import { AlertTriangle, BarChart3, Lightbulb, MessageCircleQuestion, Telescope } from "lucide-react";
import type { ChatEntry } from "@/types/chat";
import type { TutorResponse } from "@/types/api";
import type { AnswerMarkdownProps } from "@/components/AnswerMarkdown";
import { Badge } from "@/components/ui/badge";
import { CitationLine } from "@/components/CitationLine";
import { fmtTime, humanize } from "@/lib/format";
import { cn } from "@/lib/utils";

// Student-facing wording; the exact status code is in the diagnostics panel.
const STATUS_BADGE: Record<string, { tone: "ok" | "info" | "warn" | "danger"; text: string }> = {
  answered: { tone: "ok", text: "Answered" },
  clarification_needed: { tone: "info", text: "Needs more detail" },
  insufficient_evidence: { tone: "warn", text: "Not enough in BIKI's sources" },
  out_of_scope: { tone: "warn", text: "Outside BIKI's topics" },
  provider_error: { tone: "danger", text: "Not answered" },
  invalid_output: { tone: "danger", text: "Not answered" },
};

// Markdown + KaTeX is the heaviest dependency: load it in its own chunk.
const AnswerMarkdown = lazy(() => import("@/components/AnswerMarkdown"));

function Markdown(props: AnswerMarkdownProps) {
  return (
    <Suspense fallback={<p className="whitespace-pre-wrap break-words text-[15px] text-ink">{props.text}</p>}>
      <AnswerMarkdown {...props} />
    </Suspense>
  );
}

const INLINE_MD = "prose-inline break-words";

function TutorExtras({ r, cite }: { r: TutorResponse; cite: CiteProps }) {
  return (
    <>
      {r.premise_correction && (
        <div className="flex gap-2 rounded-md border border-[#efdcae] bg-warn-soft px-3 py-2 text-sm text-warn">
          <AlertTriangle aria-hidden className="mt-0.5 size-4 shrink-0" />
          <div>
            <span className="font-semibold">Let’s correct the question first: </span>
            <Markdown text={r.premise_correction} className={INLINE_MD} {...cite} />
          </div>
        </div>
      )}
      {r.clarification_question && (
        <div className="flex gap-2 rounded-md border border-[#cfdcf3] bg-accent-soft px-3 py-2 text-sm text-navy">
          <MessageCircleQuestion aria-hidden className="mt-0.5 size-4 shrink-0" />
          <Markdown text={r.clarification_question} className={INLINE_MD} {...cite} />
        </div>
      )}
      {r.contemporary_connection && (
        <div className="flex gap-2 rounded-md border border-line-soft bg-page px-3 py-2 text-sm text-ink">
          <Telescope aria-hidden className="mt-0.5 size-4 shrink-0 text-navy" />
          <div>
            <span className="font-semibold">Real-world connection: </span>
            <Markdown text={r.contemporary_connection} className={INLINE_MD} {...cite} />
          </div>
        </div>
      )}
      {r.mode === "challenge" && (r.awaiting_student_attempt || r.hint_level > 0) && (
        <div className="flex items-center gap-2 text-xs text-muted">
          <Lightbulb aria-hidden className="size-3.5 text-navy" />
          Hints given: {r.hint_level} / 3
          {r.awaiting_student_attempt && <span>· Waiting for your attempt</span>}
        </div>
      )}
    </>
  );
}

type CiteProps = Pick<AnswerMarkdownProps, "anchorPrefix" | "citedIds">;

interface Props {
  entry: ChatEntry;
  active?: boolean;
  onShowDiagnostics?: (key: string) => void;
}

export function ChatMessage({ entry, active, onShowDiagnostics }: Props) {
  const time = fmtTime(entry.timestamp);

  if (entry.role === "student") {
    const label = entry.kind === "student_response" ? "Student · dataset response" : "Student";
    return (
      <article
        aria-label={`${label} message`}
        className="ml-auto w-fit max-w-[92%] rounded-xl bg-bubble px-4 py-3 sm:max-w-[78%]"
      >
        <header className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-semibold uppercase tracking-wide text-muted">
          <span>{label}</span>
          {entry.mode && <Badge>{entry.mode}</Badge>}
          {entry.confidence && (
            <Badge title="Self-reported by the student; not a correctness label">
              confidence: {entry.confidence} (self-reported)
            </Badge>
          )}
          {entry.status === "pending" && <Badge tone="warn">not answered yet</Badge>}
          {entry.status === "not_answered" && <Badge tone="warn">not answered</Badge>}
          {time && <time className="ml-auto font-normal normal-case tracking-normal">{time}</time>}
        </header>
        <p className="mt-1 whitespace-pre-wrap break-words text-[15px] text-ink">{entry.content}</p>
      </article>
    );
  }

  // Tutor
  const imported = entry.origin === "imported";
  const label = imported
    ? entry.kind === "tutor_prompt"
      ? "Tutor prompt · dataset"
      : "Tutor follow-up · dataset (historical, not verified)"
    : "BIKI";
  const badge = entry.status ? STATUS_BADGE[entry.status] : undefined;
  const r = entry.response;
  const citations = r?.citations ?? entry.citations ?? [];
  const cite: CiteProps = {
    anchorPrefix: `cite-${entry.key}`,
    citedIds: new Set(citations.map((c) => c.evidence_id)),
  };
  const notAnswered = !!entry.status && entry.status !== "answered" && !imported;

  return (
    <article
      data-role="tutor"
      aria-label={`${imported ? "Historical tutor" : "BIKI"} message`}
      className={cn(
        "mr-auto w-full max-w-[96%] rounded-xl border bg-panel px-4 py-3 sm:max-w-[88%]",
        active ? "border-navy/60 ring-2 ring-accent-soft" : "border-line",
      )}
    >
      <header className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span
          className={cn(
            "text-[11px] font-bold uppercase tracking-wide",
            imported ? "text-muted" : "text-accent",
          )}
        >
          {label}
        </span>
        {entry.mode && <Badge>{entry.mode}</Badge>}
        {badge && entry.status !== "answered" && <Badge tone={badge.tone}>{badge.text}</Badge>}
        {r?.replayed && (
          <Badge title="The backend returned its stored reply for this client_message_id">replayed</Badge>
        )}
        {time && <time className="ml-auto text-[11px] text-muted">{time}</time>}
      </header>

      <div className="mt-1.5 space-y-2">
        {entry.content ? (
          imported ? (
            <p className="whitespace-pre-wrap break-words text-[15px] text-ink">{entry.content}</p>
          ) : notAnswered ? (
            <div className="rounded-md bg-page px-3 py-2">
              <Markdown text={entry.content} {...cite} />
            </div>
          ) : (
            <Markdown text={entry.content} {...cite} />
          )
        ) : (
          <p className="text-sm italic text-muted">
            {entry.status ? `No answer text (${humanize(entry.status)}).` : "No answer text."}
          </p>
        )}
        {r && <TutorExtras r={r} cite={cite} />}

        {citations.length > 0 && (
          <div className="border-t border-line-soft pt-2">
            <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">
              Sources ({citations.length})
            </p>
            <ul className="space-y-1.5">
              {citations.map((c) => (
                <li
                  key={`${c.evidence_id}-${c.chunk_id}`}
                  id={`${cite.anchorPrefix}-${c.evidence_id}`}
                  className="scroll-mt-2 rounded-md px-1 py-0.5 transition-colors"
                >
                  <CitationLine c={c} showClaim={false} />
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {!imported && onShowDiagnostics && (
        <div className="mt-2 flex justify-end">
          <button
            type="button"
            onClick={() => onShowDiagnostics(entry.key)}
            aria-pressed={active}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-navy hover:bg-page"
          >
            <BarChart3 aria-hidden className="size-3.5" />
            {active ? "Showing diagnostics" : "Show diagnostics"}
          </button>
        </div>
      )}
    </article>
  );
}
