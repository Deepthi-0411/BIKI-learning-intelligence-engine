import { useState } from "react";
import { Card, FieldLabel } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { LearningReportDialog } from "@/components/LearningReportDialog";
import type { Learning } from "@/hooks/useLearning";
import { ACTIVITY, STATE, STATUS } from "@/lib/learningLabels";
import type { EvaluationOut, LearningStateResponse, MisconceptionOut, RecommendationOut } from "@/types/api";

interface Props {
  l: Learning;
  studentName: string | null;
  /** Starts a new Challenge conversation that opens with the recommended activity. */
  onStartActivity: (taskPrompt: string) => boolean;
  canStart: boolean;
}

/** Misconceptions shown before "Show more": the backend lists confirmed ones first. */
const SHOWN = 3;

/**
 * Level 2: what the student should do next and why, from all their evaluated answers. Three short
 * parts (next step, misconceptions, concepts); the reasons and history open on demand. The answers
 * themselves are in AnswerEvaluationPanel, so they are not repeated here.
 */
export function LearningIntelligencePanel({ l, studentName, onStartActivity, canStart }: Props) {
  const [reportOpen, setReportOpen] = useState(false);
  const d = l.data;
  if (!d || d.evaluated_answers === 0) return null; // AnswerEvaluationPanel shows those states
  return (
    <Card aria-labelledby="progress-title" className="min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="progress-title" className="text-xl font-semibold text-ink sm:text-2xl">
            Learning progress
          </h2>
          <FieldLabel className="mt-1">
            {studentName ?? d.student_id} · all sessions · {d.evaluated_answers} answers
          </FieldLabel>
        </div>
        <Button size="sm" variant="ghost" onClick={() => setReportOpen(true)}>
          Full report
        </Button>
      </div>
      {/* Keyed by student: the "show more" choice starts fresh for each one. */}
      <Sections key={d.student_id} d={d} onStart={onStartActivity} canStart={canStart} />
      {reportOpen && <LearningReportDialog studentId={d.student_id} onClose={() => setReportOpen(false)} />}
    </Card>
  );
}

function Sections({
  d,
  onStart,
  canStart,
}: {
  d: LearningStateResponse;
  onStart: (t: string) => boolean;
  canStart: boolean;
}) {
  const [all, setAll] = useState(false);
  const byId = new Map(d.evaluations.map((e) => [e.evaluation_id, e]));
  const listed = all ? d.misconceptions : d.misconceptions.slice(0, SHOWN);
  const hidden = d.misconceptions.length - SHOWN;
  return (
    <div className="mt-4 flex flex-col gap-5">
      <section aria-labelledby="progress-next">
        <h3 id="progress-next" className="text-[15px] font-semibold text-ink">
          Recommended next step
        </h3>
        <div className="mt-1.5 flex flex-col gap-2">
          {d.recommendations.map((r) => (
            <NextStep key={r.topic} r={r} onStart={onStart} canStart={canStart} />
          ))}
        </div>
      </section>

      <section aria-labelledby="progress-mis">
        <h3 id="progress-mis" className="text-[15px] font-semibold text-ink">
          Misconceptions
        </h3>
        {d.misconceptions.length === 0 ? (
          <p className="mt-1 text-sm text-muted">None found in the answers so far.</p>
        ) : (
          <ul className="mt-1 divide-y divide-line-soft">
            {listed.map((m) => (
              <Misconception key={m.code} m={m} byId={byId} />
            ))}
          </ul>
        )}
        {hidden > 0 && (
          <Button size="sm" variant="ghost" onClick={() => setAll(!all)} aria-expanded={all}>
            {all ? "Show fewer" : `Show ${hidden} more`}
          </Button>
        )}
      </section>

      <details>
        <summary className="cursor-pointer text-[15px] font-semibold text-ink">Concept history</summary>
        <ul className="mt-1.5 flex flex-col gap-1.5">
          {d.concepts.map((c) => (
            <li key={c.concept_id} className="flex items-center justify-between gap-2 text-sm">
              <span className="min-w-0 text-ink">
                {c.name}{" "}
                <span className="text-xs text-faint">
                  {c.history.length} {c.history.length === 1 ? "answer" : "answers"}
                </span>
              </span>
              <Badge tone={STATE[c.state].tone} className="shrink-0">
                {STATE[c.state].label}
              </Badge>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** "S02 t3" (the backend's turn label) in plain words. */
function plain(text: string): string {
  return text.replace(/\bS0*(\d+) t(\d+)\b/g, "Session $1 Q$2");
}

function NextStep({
  r,
  onStart,
  canStart,
}: {
  r: RecommendationOut;
  onStart: (t: string) => boolean;
  canStart: boolean;
}) {
  return (
    <div className="rounded-xl border border-line-soft bg-accent-soft/60 p-3">
      <p className="text-[11px] font-semibold tracking-wide text-faint uppercase">{r.topic}</p>
      <p className="mt-0.5 text-[15px] font-semibold text-navy">{ACTIVITY[r.activity]}</p>
      <p className="text-sm text-ink">{r.concept_name}</p>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        <Button size="sm" onClick={() => onStart(r.task_prompt)} disabled={!canStart}>
          Start this activity
        </Button>
        {r.textbook_refs.map((t) => (
          <a
            key={t.chunk_id}
            href={t.url}
            target="_blank"
            rel="noreferrer"
            className="text-xs text-accent hover:underline"
          >
            NCERT {t.section}
            {t.page_start ? `, p. ${t.page_start}` : ""}
          </a>
        ))}
      </div>
      <details className="mt-2 text-xs text-muted">
        <summary className="cursor-pointer">Why this?</summary>
        <p className="mt-1">{plain(r.rationale)}</p>
      </details>
    </div>
  );
}

function Misconception({ m, byId }: { m: MisconceptionOut; byId: Map<string, EvaluationOut> }) {
  return (
    <li className="py-2">
      <div className="flex items-start justify-between gap-2">
        <p className="min-w-0 text-sm text-ink">{m.description}</p>
        <Badge tone={STATUS[m.status].tone} className="shrink-0">
          {STATUS[m.status].label}
        </Badge>
      </div>
      <details className="mt-1 text-xs text-muted">
        <summary className="cursor-pointer">Show the evidence</summary>
        <ul className="mt-1 flex flex-col gap-1">
          {m.supporting.map((t) => (
            <li key={t.evaluation_id}>
              <span className="text-faint">{plain(t.turn_label)}:</span>{" "}
              <span className="italic">“{byId.get(t.evaluation_id)?.student_answer}”</span>
            </li>
          ))}
          {m.counter.map((t) => (
            <li key={t.evaluation_id}>
              <span className="font-medium text-ok">Later corrected, {plain(t.turn_label)}:</span>{" "}
              <span className="italic">“{byId.get(t.evaluation_id)?.student_answer}”</span>
            </li>
          ))}
          <li>Status over time: {m.history.map((h) => STATUS[h.status].label).join(" → ")}</li>
        </ul>
      </details>
    </li>
  );
}
