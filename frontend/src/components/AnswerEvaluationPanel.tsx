import { useState } from "react";
import { Card, FieldLabel } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StatusNotice } from "@/components/StatusNotice";
import type { Learning } from "@/hooks/useLearning";
import { fmtTime } from "@/lib/format";
import { REASONING, VERDICT, VERDICT_MEANING, VERDICT_ORDER } from "@/lib/learningLabels";
import type { EvaluationOut, EvidenceRef, Verdict } from "@/types/api";

interface Props {
  l: Learning;
  studentName: string | null;
  /** The session open in the conversation panel: only its answers are shown. */
  sessionId: string | null;
  /** This session's Challenge answers that have no evaluation yet (message ids, oldest first). */
  unevaluated: string[];
}

/**
 * Level 2, milestone A: student answer evaluation.
 *
 * Every answer the student gives to a Challenge question is judged by the backend in the context
 * of the question, the earlier turns and the retrieved textbook passages. This panel shows that
 * judgement and its evidence: the student's own words (quoted) and the academic source. The other
 * Level 2 parts (misconceptions, concept states, recommendations) are built on top of this and
 * are shown again once this milestone is accepted (LearningIntelligencePanel, unchanged).
 */
export function AnswerEvaluationPanel({ l, studentName, sessionId, unevaluated }: Props) {
  const d = l.data;
  const inSession = d ? d.evaluations.filter((e) => e.session_id === sessionId) : [];
  const busy = l.refreshing || l.evaluating || l.state === "loading";
  return (
    <Card aria-labelledby="eval-title" className="min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="eval-title" className="text-xl font-semibold text-ink sm:text-2xl">
            Student answer evaluation
          </h2>
          <FieldLabel className="mt-1">
            {d
              ? `${inSession.length} answers evaluated in this session · ${studentName ?? d.student_id}`
              : "Level 2"}
          </FieldLabel>
        </div>
        <div className="flex flex-col items-end gap-0.5">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => void l.refresh(sessionId, unevaluated)}
            disabled={busy || !sessionId}
            title={
              unevaluated.length
                ? `Evaluate ${unevaluated.length} answer(s) in this session, then update`
                : "Check for new evaluations"
            }
          >
            {l.refreshing
              ? "Refreshing…"
              : unevaluated.length
                ? `Refresh · evaluate ${unevaluated.length}`
                : "Refresh"}
          </Button>
          {l.updatedAt && !busy && (
            <span className="text-[11px] text-faint">
              Updated{" "}
              {new Date(l.updatedAt).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit",
              })}
            </span>
          )}
        </div>
      </div>

      <div className="mt-3 flex flex-col gap-3">
        {l.evaluating && (
          <StatusNotice tone="loading" title="Evaluating the answer" live>
            Reading it with the question, the earlier turns and the textbook passages…
          </StatusNotice>
        )}
        {l.evalError && (
          <StatusNotice tone="warn" title="The answer could not be evaluated">
            {l.evalError.message} The tutor reply is unaffected.
          </StatusNotice>
        )}
        <Body l={l} evaluations={inSession} sessionId={sessionId} unevaluated={unevaluated.length} />
      </div>

      <details className="mt-4 border-t border-line-soft pt-3 text-xs text-muted">
        <summary className="cursor-pointer font-medium text-ink">How answers are evaluated</summary>
        <ul className="mt-1.5 list-disc space-y-1 pl-4">
          <li>
            An AI judge reads the question, the earlier turns and the textbook passages BIKI retrieved, and
            picks one of five verdicts.
          </li>
          <li>
            The server keeps a point only if its quote appears word for word in the student’s answer, and a
            source only if it was really retrieved. Numbers are checked by the server.
          </li>
          <li>
            Vague or unexplained answers get a follow-up question or an explicit “not sure” instead of a
            guess. Nothing is said about how the student thinks or how able they are.
          </li>
          <li>
            Limits: one AI judgement per answer, so unusual wording can be misjudged (it matched the expected
            verdict on 46 of 50 test answers); only Challenge answers are evaluated; the judge knows only
            BIKI’s textbook passages.
          </li>
        </ul>
      </details>
    </Card>
  );
}

function Body({
  l,
  evaluations,
  sessionId,
  unevaluated,
}: {
  l: Learning;
  evaluations: EvaluationOut[];
  sessionId: string | null;
  unevaluated: number;
}) {
  const [filter, setFilter] = useState<Verdict | "all">("all");
  const [collapsed, setCollapsed] = useState<string | null>(null);

  if (l.state === "idle") return <p className="text-sm text-muted">Choose a student to see their answers.</p>;
  if (l.state === "loading" && !l.data)
    return (
      <StatusNotice tone="loading" title="Loading evaluations" live>
        Reading the student’s evaluated answers…
      </StatusNotice>
    );
  if (l.state === "error" && !l.data)
    return (
      <StatusNotice
        tone="danger"
        title="Evaluations unavailable"
        action={
          <Button size="sm" variant="outline" onClick={() => void l.reload()}>
            Try again
          </Button>
        }
      >
        {l.error?.message}
      </StatusNotice>
    );
  if (!sessionId) return <p className="text-sm text-muted">Choose or start a session to see its answers.</p>;
  if (evaluations.length === 0)
    return (
      <StatusNotice tone="info" title="No evaluated answers in this session yet">
        {unevaluated > 0
          ? `${unevaluated} answer(s) in this session are not evaluated yet: press Refresh. `
          : ""}
        In Challenge mode, every answer the student gives to BIKI’s question is evaluated and appears here.
      </StatusNotice>
    );

  const counts = Object.fromEntries(
    VERDICT_ORDER.map((v) => [v, evaluations.filter((e) => e.verdict === v).length]),
  ) as Record<Verdict, number>;
  const shown = evaluations.filter((e) => filter === "all" || e.verdict === filter).toReversed();
  // The newest answer of this session opens by default (or the one just evaluated or chosen).
  const chosen = l.selected && evaluations.some((e) => e.evaluation_id === l.selected!.evaluation_id);
  const selectedId = chosen ? l.selected!.evaluation_id : (evaluations.at(-1)?.evaluation_id ?? null);
  const openId = selectedId !== collapsed ? selectedId : null;

  return (
    <>
      <fieldset className="flex flex-wrap gap-1.5">
        <legend className="sr-only">Filter by verdict</legend>
        <FilterChip active={filter === "all"} onClick={() => setFilter("all")}>
          All <span className="text-faint">{evaluations.length}</span>
        </FilterChip>
        {VERDICT_ORDER.map((v) => (
          <FilterChip key={v} active={filter === v} onClick={() => setFilter(v)} disabled={!counts[v]}>
            {VERDICT[v].label} <span className="text-faint">{counts[v]}</span>
          </FilterChip>
        ))}
      </fieldset>
      <ul
        aria-label="Evaluated answers, newest first"
        className="max-h-[32rem] divide-y divide-line-soft overflow-y-auto rounded-xl border border-line-soft"
      >
        {shown.map((e) => (
          <EvaluationRow
            key={e.evaluation_id}
            e={e}
            open={e.evaluation_id === openId}
            onToggle={() => {
              if (e.evaluation_id === openId) setCollapsed(e.evaluation_id);
              else {
                l.select(e.evaluation_id);
                setCollapsed(null);
              }
            }}
          />
        ))}
        {shown.length === 0 && (
          <li className="px-3 py-3 text-sm text-muted">No answers with this verdict.</li>
        )}
      </ul>
    </>
  );
}

function FilterChip({
  active,
  disabled = false,
  onClick,
  children,
}: {
  active: boolean;
  disabled?: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      disabled={disabled}
      onClick={onClick}
      className={`rounded-full border px-2.5 py-0.5 text-xs disabled:opacity-40 ${
        active
          ? "border-accent bg-accent-soft font-medium text-navy"
          : "border-line-soft text-muted hover:bg-page"
      }`}
    >
      {children}
    </button>
  );
}

/** BIKI's question as stored still carries its evidence markers ("[E4]"); they mean nothing here. */
function withoutMarkers(text: string): string {
  return text.replace(/\s*\[E\d+(?:\s*,\s*E\d+)*\]/g, "");
}

function sourceName(e: EvidenceRef): string {
  if (e.category === "ncert_textbook")
    return `NCERT ${e.section ?? ""} ${e.section_title ?? ""}`.replace(/\s+/g, " ").trim();
  return e.title;
}

function EvaluationRow({ e, open, onToggle }: { e: EvaluationOut; open: boolean; onToggle: () => void }) {
  const unsure = e.verdict === "insufficient_evidence" || e.uncertainty !== "low";
  return (
    <li className="px-3 py-2.5">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-start gap-2 text-left"
      >
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium text-ink">{e.concept_name}</span>
          <span className="block text-[11px] text-faint">
            {e.source === "live" ? `answered ${fmtTime(e.occurred_at)}` : e.turn_label}
          </span>
        </span>
        <Badge tone={VERDICT[e.verdict].tone} className="shrink-0">
          {VERDICT[e.verdict].label}
        </Badge>
      </button>
      {!open && <p className="mt-1 truncate text-sm text-muted italic">“{e.student_answer}”</p>}
      {open && (
        <div className="mt-2 flex flex-col gap-2.5 text-[13px]">
          <Field label="Question">
            <span className="text-ink">{withoutMarkers(e.question)}</span>
          </Field>
          <Field label="Student’s answer">
            <blockquote className="border-l-2 border-line pl-2 text-ink italic">
              “{e.student_answer}”
            </blockquote>
          </Field>
          <Field label="Verdict">
            <span className="text-ink">{VERDICT_MEANING[e.verdict]}</span>{" "}
            <span className="text-muted">Reason: {REASONING[e.reasoning]}.</span>
          </Field>

          {(e.correct_points.length > 0 || e.incorrect_points.length > 0 || e.missing_ideas.length > 0) && (
            <Field label="Evidence from the answer">
              <ul className="flex flex-col gap-1">
                {e.correct_points.map((p) => (
                  <li key={`c-${p.quote}`}>
                    <span className="font-medium text-ok">✓ “{p.quote}”</span>{" "}
                    <span className="text-muted">{p.explanation}</span>
                  </li>
                ))}
                {e.incorrect_points.map((p) => (
                  <li key={`i-${p.quote}`}>
                    <span className="font-medium text-danger">✗ “{p.quote}”</span>{" "}
                    <span className="text-muted">{p.explanation}</span>
                  </li>
                ))}
                {e.missing_ideas.map((m) => (
                  <li key={`m-${m}`}>
                    <span className="font-medium text-warn">○ Missing:</span>{" "}
                    <span className="text-muted">{m}</span>
                  </li>
                ))}
              </ul>
            </Field>
          )}

          <Field label="Academic source">
            {e.evidence.length ? (
              <ul className="flex flex-col gap-0.5">
                {e.evidence.map((s) => (
                  <li key={s.chunk_id}>
                    <a href={s.url} target="_blank" rel="noreferrer" className="text-accent hover:underline">
                      {sourceName(s)}
                      {s.page_start ? `, p. ${s.page_start}` : ""}
                    </a>
                  </li>
                ))}
              </ul>
            ) : (
              <span className="text-muted">No textbook passage was needed for this judgement.</span>
            )}
          </Field>

          {unsure && (
            <p className="rounded-lg border border-[#ecd9a8] bg-warn-soft px-2.5 py-1.5 text-ink">
              <span className="font-semibold">
                Not certain{e.uncertainty !== "low" ? ` (${e.uncertainty})` : ""}:{" "}
              </span>
              {e.uncertainty_reason ||
                "The answer does not show enough to judge; the follow-up question below would settle it."}
            </p>
          )}
          {e.follow_up_question && (
            <p className="rounded-lg bg-accent-soft/70 px-2.5 py-1.5 text-ink">
              <span className="font-semibold text-navy">Follow-up question: </span>
              {e.follow_up_question}
            </p>
          )}
        </div>
      )}
    </li>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <p className="text-[11px] font-semibold tracking-wide text-faint uppercase">{label}</p>
      <div className="mt-0.5">{children}</div>
    </div>
  );
}
