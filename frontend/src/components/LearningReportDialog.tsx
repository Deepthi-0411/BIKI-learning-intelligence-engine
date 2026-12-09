import { useEffect, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StatusNotice } from "@/components/StatusNotice";
import { ACTIVITY, STATE, STATUS, VERDICT } from "@/lib/learningLabels";
import { api, ApiFailure, toApiFailure } from "@/services/api";
import type { LearningReport, MisconceptionOut, TurnRef, Verdict } from "@/types/api";

function Refs({ refs }: { refs: TurnRef[] }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      {refs.map((t) => (
        <Badge key={t.evaluation_id} tone={VERDICT[t.verdict].tone}>
          {t.turn_label}
        </Badge>
      ))}
    </span>
  );
}

function MisconceptionRows({ items }: { items: MisconceptionOut[] }) {
  if (!items.length) return <p className="text-sm text-muted">None.</p>;
  return (
    <ul className="flex flex-col gap-2">
      {items.map((m) => (
        <li key={m.code} className="text-sm">
          <Badge tone={STATUS[m.status].tone}>{STATUS[m.status].label}</Badge>{" "}
          <span className="text-ink">{m.description}</span>
          <div className="mt-0.5 text-xs text-muted">
            Shown in <Refs refs={m.supporting} />
            {m.counter.length > 0 && (
              <>
                {" "}
                · contradicted by <Refs refs={m.counter} />
              </>
            )}
          </div>
          <div className="text-xs text-faint">{m.history[m.history.length - 1]?.rule}</div>
        </li>
      ))}
    </ul>
  );
}

/** The Learning Intelligence Report (GET /students/{id}/learning-report), every conclusion with its turns. */
export function LearningReportDialog({ studentId, onClose }: { studentId: string; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [report, setReport] = useState<LearningReport | null>(null);
  const [error, setError] = useState<ApiFailure | null>(null);

  useEffect(() => {
    ref.current?.showModal();
    let live = true;
    api
      .learningReport(studentId)
      .then((r) => live && setReport(r))
      .catch((err) => live && setError(toApiFailure(err)));
    return () => {
      live = false;
    };
  }, [studentId]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      aria-labelledby="report-title"
      className="m-auto w-[min(920px,94vw)] rounded-2xl border border-line bg-panel p-0 text-ink backdrop:bg-ink/40"
    >
      <div className="flex items-center justify-between border-b border-line-soft px-5 py-3">
        <h2 id="report-title" className="text-lg font-semibold">
          Learning Intelligence Report · {studentId}
        </h2>
        <Button size="sm" variant="ghost" onClick={() => ref.current?.close()}>
          Close
        </Button>
      </div>
      <div className="max-h-[80vh] overflow-y-auto px-5 py-4">
        {!report && !error && (
          <StatusNotice tone="loading" title="Building the report" live>
            Reading evaluations and history…
          </StatusNotice>
        )}
        {error && (
          <StatusNotice tone="danger" title="Report unavailable">
            {error.message}
          </StatusNotice>
        )}
        {report && (
          <div className="flex flex-col gap-5 text-sm">
            <p className="text-muted">
              {report.answers_evaluated} answers evaluated ·{" "}
              {Object.entries(report.verdicts)
                .map(([v, n]) => `${n} ${VERDICT[v as Verdict]?.label.toLowerCase() ?? v}`)
                .join(", ")}
            </p>

            <section>
              <h3 className="font-semibold">1. Progression across sessions</h3>
              <div className="mt-1 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-muted">
                    <tr>
                      <th className="py-1 pr-3">Session</th>
                      <th className="py-1 pr-3">Answers</th>
                      <th className="py-1 pr-3">Verdicts</th>
                      <th className="py-1">Concept states at the end</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.progression.map((p) => (
                      <tr key={p.session_id} className="border-t border-line-soft align-top">
                        <td className="py-1.5 pr-3">
                          {p.label}
                          <div className="text-faint">{p.topic}</div>
                        </td>
                        <td className="py-1.5 pr-3">{p.answers}</td>
                        <td className="py-1.5 pr-3">
                          {Object.entries(p.verdicts)
                            .map(([v, n]) => `${n} ${VERDICT[v as Verdict]?.label.toLowerCase() ?? v}`)
                            .join(", ")}
                        </td>
                        <td className="py-1.5">
                          <span className="flex flex-wrap gap-1">
                            {Object.entries(p.concept_states).map(([cid, s]) => (
                              <Badge key={cid} tone={STATE[s].tone}>
                                {cid.split(".")[1].replace(/_/g, " ")}: {STATE[s].label}
                              </Badge>
                            ))}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {report.changes.length > 0 && (
                <ul className="mt-2 flex flex-col gap-1 text-xs">
                  {report.changes.map((c) => (
                    <li key={c.text}>
                      {c.text} <Refs refs={c.evidence} />
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section>
              <h3 className="font-semibold">2. Concept-level understanding</h3>
              <ul className="mt-1 flex flex-col gap-1">
                {report.concepts.map((c) => (
                  <li key={c.concept_id}>
                    <Badge tone={STATE[c.state].tone}>{STATE[c.state].label}</Badge>{" "}
                    <span className="font-medium">{c.name}</span>{" "}
                    <span className="text-xs text-muted">{c.rule}.</span> <Refs refs={c.evidence} />
                  </li>
                ))}
              </ul>
            </section>

            <section>
              <h3 className="font-semibold">3. Answer patterns</h3>
              <ul className="mt-1 flex flex-col gap-1">
                {report.patterns.map((p) => (
                  <li key={p.label}>
                    {p.label}: <span className="font-medium">{p.count}</span> <Refs refs={p.evidence} />
                  </li>
                ))}
              </ul>
            </section>

            <section>
              <h3 className="font-semibold">4. Suspected or confirmed misconceptions</h3>
              <MisconceptionRows items={report.open_misconceptions} />
            </section>
            <section>
              <h3 className="font-semibold">5. Resolved misconceptions</h3>
              <MisconceptionRows items={report.resolved_misconceptions} />
            </section>

            <section>
              <h3 className="font-semibold">6. Recommended next activities</h3>
              <ul className="mt-1 flex flex-col gap-2">
                {report.recommendations.map((r) => (
                  <li key={r.topic}>
                    <span className="font-medium">{r.topic}:</span> {ACTIVITY[r.activity]} on {r.concept_name}
                    . <span className="text-muted">{r.rationale}</span> <Refs refs={r.evidence} />
                  </li>
                ))}
              </ul>
            </section>

            <section>
              <h3 className="font-semibold">Limitations</h3>
              <ul className="mt-1 list-disc pl-5 text-xs text-muted">
                {report.limitations.map((x) => (
                  <li key={x}>{x}</li>
                ))}
              </ul>
              <p className="mt-2 text-[11px] text-faint">
                Generated {new Date(report.generated_at).toLocaleString()} · evaluator{" "}
                {report.evaluator_version}
              </p>
            </section>
          </div>
        )}
      </div>
    </dialog>
  );
}
