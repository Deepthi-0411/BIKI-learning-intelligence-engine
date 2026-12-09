import { useState } from "react";
import { Card, FieldLabel } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StatusNotice } from "@/components/StatusNotice";
import { LearningReportDialog } from "@/components/LearningReportDialog";
import type { Learning } from "@/hooks/useLearning";
import { ACTIVITY, STATE, STATUS, VERDICT } from "@/lib/learningLabels";
import type { EvaluationOut, EvidenceRef, MisconceptionOut, RecommendationOut, TurnRef } from "@/types/api";

interface Props {
  l: Learning;
  studentName: string | null;
  onStartActivity: (taskPrompt: string) => boolean;
  canStart: boolean;
}

/** Level 2: answer evaluation, misconceptions, concept history and the next activity, all from the backend. */
export function LearningIntelligencePanel({ l, studentName, onStartActivity, canStart }: Props) {
  const [reportOpen, setReportOpen] = useState(false);
  const d = l.data;
  return (
    <Card aria-labelledby="level2-title" className="min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 id="level2-title" className="text-xl font-semibold text-ink sm:text-2xl">
            Learning intelligence
          </h2>
          <FieldLabel className="mt-1">
            {d ? `${d.evaluated_answers} evaluated answers · ${studentName ?? d.student_id}` : "Level 2"}
          </FieldLabel>
        </div>
        <div className="flex gap-1.5">
          <Button size="sm" variant="ghost" onClick={() => void l.reload()} disabled={l.state === "loading"}>
            Refresh
          </Button>
          <Button
            size="sm"
            variant="soft"
            onClick={() => setReportOpen(true)}
            disabled={!d?.evaluated_answers}
          >
            Report
          </Button>
        </div>
      </div>

      <div className="mt-3 flex flex-col gap-4">
        {l.evaluating && (
          <StatusNotice tone="loading" title="Evaluating your answer" live>
            Checking it against the question, the earlier turns and the textbook passages…
          </StatusNotice>
        )}
        {l.evalError && (
          <StatusNotice tone="warn" title="The answer could not be evaluated">
            {l.evalError.message} The tutor reply is unaffected.
          </StatusNotice>
        )}
        <Body l={l} onStartActivity={onStartActivity} canStart={canStart} />
      </div>

      <p className="mt-5 border-t border-line-soft pt-3 text-xs text-muted">
        BIKI checks each answer against the textbook. Progress and next steps are based on those checks, not
        on how confident the student feels.
      </p>
      {reportOpen && d && (
        <LearningReportDialog studentId={d.student_id} onClose={() => setReportOpen(false)} />
      )}
    </Card>
  );
}

function Body({ l, onStartActivity, canStart }: Omit<Props, "studentName">) {
  if (l.state === "idle")
    return <p className="text-sm text-muted">Choose a student to see their learning state.</p>;
  if (l.state === "loading" && !l.data)
    return (
      <StatusNotice tone="loading" title="Loading learning state" live>
        Reading evaluations and history from the backend…
      </StatusNotice>
    );
  if (l.state === "error" && !l.data)
    return (
      <StatusNotice
        tone="danger"
        title="Learning state unavailable"
        action={
          <Button size="sm" variant="outline" onClick={() => void l.reload()}>
            Try again
          </Button>
        }
      >
        {l.error?.message}
      </StatusNotice>
    );
  const d = l.data!;
  if (d.evaluated_answers === 0)
    return (
      <StatusNotice tone="info" title="No evaluated answers yet">
        {d.unevaluated_imported_answers > 0
          ? `${d.unevaluated_imported_answers} historical answers are waiting to be evaluated (backend: uv run python -m scripts.process_learning_history). `
          : ""}
        In Challenge mode, every answer you give to BIKI’s question is evaluated and appears here.
      </StatusNotice>
    );

  const byId = new Map(d.evaluations.map((e) => [e.evaluation_id, e]));
  return (
    <>
      {d.unevaluated_imported_answers > 0 && (
        <p className="text-xs text-warn">
          {d.unevaluated_imported_answers} historical answers not evaluated yet; the picture below is partial.
        </p>
      )}
      <section aria-labelledby="l2-rec">
        <h3 id="l2-rec" className="text-[15px] font-semibold text-ink">
          Recommended next activity
        </h3>
        {d.recommendations.map((r, i) =>
          i === 0 ? (
            <RecommendationCard key={r.topic} r={r} l={l} onStart={onStartActivity} canStart={canStart} />
          ) : (
            <details key={r.topic} className="mt-2 rounded-lg border border-line-soft px-3 py-2">
              <summary className="cursor-pointer text-sm text-muted">
                {r.topic}: {ACTIVITY[r.activity]}
              </summary>
              <RecommendationCard r={r} l={l} onStart={onStartActivity} canStart={canStart} bare />
            </details>
          ),
        )}
      </section>

      <EvaluationSection l={l} />

      <section aria-labelledby="l2-mis">
        <h3 id="l2-mis" className="text-[15px] font-semibold text-ink">
          Misconception analysis
        </h3>
        {d.misconceptions.length === 0 ? (
          <p className="mt-1 text-sm text-muted">No answer so far shows a recognised misconception.</p>
        ) : (
          <ul className="mt-1 divide-y divide-line-soft">
            {d.misconceptions.map((m) => (
              <Misconception key={m.code} m={m} byId={byId} l={l} />
            ))}
          </ul>
        )}
      </section>

      <section aria-labelledby="l2-con">
        <h3 id="l2-con" className="text-[15px] font-semibold text-ink">
          Concept learning history
        </h3>
        <ul className="mt-1 divide-y divide-line-soft">
          {d.concepts.map((c) => (
            <li key={c.concept_id} className="py-2">
              <details>
                <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-sm">
                  <span className="font-medium text-ink">{c.name}</span>
                  <Badge tone={STATE[c.state].tone}>{STATE[c.state].label}</Badge>
                  <span className="text-xs text-faint">NCERT {c.ncert_sections.join(", ")}</span>
                </summary>
                <p className="mt-1 text-xs text-muted">Now: {c.rule}.</p>
                <ol className="mt-1.5 flex flex-col gap-1 border-l-2 border-line-soft pl-3">
                  {c.history.map((h) => (
                    <li key={h.evaluation_id} className="text-xs text-muted">
                      <button
                        type="button"
                        className="font-medium text-accent hover:underline"
                        onClick={() => l.select(h.evaluation_id)}
                      >
                        {h.turn_label}
                      </button>{" "}
                      <Badge tone={STATE[h.state].tone}>{STATE[h.state].label}</Badge>{" "}
                      {h.previous_state && h.previous_state !== h.state
                        ? `(was ${STATE[h.previous_state].label}) `
                        : ""}
                      {h.rule}
                    </li>
                  ))}
                </ol>
              </details>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}

function TurnChips({ refs, l }: { refs: TurnRef[]; l: Learning }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      {refs.map((t) => (
        <button
          key={t.evaluation_id}
          type="button"
          onClick={() => l.select(t.evaluation_id)}
          title={`Show the evaluation of ${t.turn_label}`}
          className="rounded-md focus-visible:outline-2"
        >
          <Badge tone={VERDICT[t.verdict].tone}>{t.turn_label}</Badge>
        </button>
      ))}
    </span>
  );
}

function RecommendationCard({
  r,
  l,
  onStart,
  canStart,
  bare = false,
}: {
  r: RecommendationOut;
  l: Learning;
  onStart: (t: string) => boolean;
  canStart: boolean;
  bare?: boolean;
}) {
  return (
    <div className={bare ? "mt-2" : "mt-1.5 rounded-xl border border-[#c9d6ee] bg-accent-soft/60 p-3"}>
      <p className="text-[15px] font-semibold text-navy">{ACTIVITY[r.activity]}</p>
      <p className="text-xs text-muted">
        {r.topic} · targets <span className="font-medium text-ink">{r.concept_name}</span> · after{" "}
        {r.based_on}
      </p>
      <p className="mt-1.5 text-sm text-ink">{r.rationale}</p>
      {r.evidence.length > 0 && (
        <p className="mt-1.5 flex flex-wrap items-center gap-1 text-xs text-muted">
          Evidence: <TurnChips refs={r.evidence} l={l} />
        </p>
      )}
      {r.textbook_refs.length > 0 && (
        <p className="mt-1 text-xs text-muted">
          Read:{" "}
          {r.textbook_refs.map((t, i) => (
            <span key={t.chunk_id}>
              {i > 0 && "; "}
              <a href={t.url} target="_blank" rel="noreferrer" className="text-accent hover:underline">
                NCERT {t.section} {t.section_title}
                {t.page_start ? `, p. ${t.page_start}` : ""}
              </a>
            </span>
          ))}
        </p>
      )}
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Button size="sm" onClick={() => onStart(r.task_prompt)} disabled={!canStart}>
          Start this activity
        </Button>
        <span className="text-xs text-faint">Opens Challenge mode with: “{r.task_prompt}”</span>
      </div>
      {r.previous.length > 0 && (
        <details className="mt-2 text-xs text-muted">
          <summary className="cursor-pointer">Earlier recommendations ({r.previous.length})</summary>
          <ol className="mt-1 flex flex-col gap-0.5">
            {r.previous.slice(-6).map((p) => (
              <li key={`${p.turn_label}-${p.occurred_at}`}>
                after {p.turn_label}: {ACTIVITY[p.activity]} ({p.concept_id})
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}

/** One short source line, like the chat bubble's: "NCERT 6.5, p. 103". No chunk ids. */
function sourceLine(evidence: EvidenceRef[]): string | null {
  const names = evidence.map((e) =>
    e.category === "ncert_textbook"
      ? `NCERT ${e.section ?? ""}${e.page_start ? `, p. ${e.page_start}` : ""}`.trim()
      : e.category === "supplementary_isro"
        ? "ISRO"
        : "NASA",
  );
  const unique = [...new Set(names)];
  return unique.length ? unique.join(" · ") : null;
}

function EvaluationRow({ e, open, onToggle }: { e: EvaluationOut; open: boolean; onToggle: () => void }) {
  const right = e.correct_points.map((p) => p.quote);
  const wrong = [...e.incorrect_points.map((p) => p.explanation), ...e.missing_ideas];
  const source = sourceLine(e.evidence);
  return (
    <li className="px-3 py-2.5">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center gap-2 text-left"
      >
        <span className="rounded bg-page px-1.5 py-0.5 font-mono text-[11px] text-muted">{e.turn_label}</span>
        <span className="min-w-0 flex-1 truncate text-sm text-ink">{e.concept_name}</span>
        <Badge tone={VERDICT[e.verdict].tone}>{VERDICT[e.verdict].label}</Badge>
      </button>
      <p className={`mt-1 text-sm text-muted italic ${open ? "" : "truncate"}`}>“{e.student_answer}”</p>
      {open && (
        <div className="mt-2 flex flex-col gap-1.5 text-[13px]">
          {right.length > 0 && (
            <p>
              <span className="font-medium text-ok">Right: </span>
              <span className="text-ink">{right.map((q) => `“${q}”`).join(", ")}</span>
            </p>
          )}
          {wrong.length > 0 && (
            <div>
              <span className="font-medium text-warn">To work on:</span>
              <ul className="mt-0.5 list-disc pl-5 text-ink">
                {wrong.map((w) => (
                  <li key={w}>{w.charAt(0).toUpperCase() + w.slice(1).replace(/[.;]+$/, "")}</li>
                ))}
              </ul>
            </div>
          )}
          {e.follow_up_question && (
            <p>
              <span className="font-medium text-navy">Next question: </span>
              <span className="text-ink">{e.follow_up_question}</span>
            </p>
          )}
          {source && <p className="text-xs text-faint">Source: {source}</p>}
        </div>
      )}
    </li>
  );
}

function EvaluationSection({ l }: { l: Learning }) {
  const d = l.data!;
  const selected = l.selected?.evaluation_id;
  return (
    <section aria-labelledby="l2-eval">
      <h3 id="l2-eval" className="text-[15px] font-semibold text-ink">
        Answer checks
      </h3>
      <ul
        aria-label="Checked answers, newest first"
        className="mt-1.5 max-h-96 divide-y divide-line-soft overflow-y-auto rounded-xl border border-line-soft"
      >
        {d.evaluations.toReversed().map((e) => (
          <EvaluationRow
            key={e.evaluation_id}
            e={e}
            open={e.evaluation_id === selected}
            onToggle={() => l.select(e.evaluation_id)}
          />
        ))}
      </ul>
    </section>
  );
}

function Misconception({
  m,
  byId,
  l,
}: {
  m: MisconceptionOut;
  byId: Map<string, EvaluationOut>;
  l: Learning;
}) {
  return (
    <li className="py-2">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={STATUS[m.status].tone}>{STATUS[m.status].label}</Badge>
        {m.changed && <span className="text-[11px] text-faint">diagnosis changed over time</span>}
      </div>
      <p className="mt-1 text-sm text-ink">{m.description}</p>
      <p className="text-xs text-faint">
        {m.code} · concepts: {m.concepts.join(", ")}
      </p>
      {m.supporting.length > 0 && (
        <div className="mt-1 text-xs text-muted">
          <span>Supporting answers: </span>
          <TurnChips refs={m.supporting} l={l} />
          <ul className="mt-1 flex flex-col gap-0.5">
            {m.supporting.map((t) => (
              <li key={t.evaluation_id} className="italic">
                {t.turn_label}: “{byId.get(t.evaluation_id)?.student_answer}”
              </li>
            ))}
          </ul>
        </div>
      )}
      {m.counter.length > 0 && (
        <p className="mt-1 text-xs text-muted">
          Contradicted by: <TurnChips refs={m.counter} l={l} />
        </p>
      )}
      <details className="mt-1 text-xs text-muted">
        <summary className="cursor-pointer">Status history ({m.history.length})</summary>
        <ol className="mt-1 flex flex-col gap-0.5 border-l-2 border-line-soft pl-3">
          {m.history.map((h) => (
            <li key={h.evaluation_id}>
              {h.turn_label}: {h.previous_status ? `${STATUS[h.previous_status].label} → ` : ""}
              <span className="font-medium">{STATUS[h.status].label}</span>. {h.rule}
            </li>
          ))}
        </ol>
      </details>
    </li>
  );
}
