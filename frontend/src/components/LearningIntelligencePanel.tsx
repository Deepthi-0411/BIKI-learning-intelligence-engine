import { Card, FieldLabel } from "@/components/ui/card";

const PLANNED = [
  { title: "Student answer evaluation", what: "Correctness, reasoning, uncertainty" },
  { title: "Misconception & evidence", what: "Detected concept gap and supporting turns" },
  { title: "Understanding / progress", what: "Evidence-based estimate and history" },
  { title: "Recommended next activity", what: "Personalised action with rationale" },
];

/**
 * Level 2 is designed but not built in the backend (no tables, no endpoints), so this panel only
 * names the planned outputs. It shows no results, because there are none.
 */
export function LearningIntelligencePanel() {
  return (
    <Card aria-labelledby="level2-title">
      <h2 id="level2-title" className="text-xl font-semibold text-ink sm:text-2xl">
        Level 2 <span className="font-normal text-faint">/</span> Learning intelligence
      </h2>
      <FieldLabel className="mt-1">Optional extension · not available yet</FieldLabel>
      <p className="mt-2 text-sm text-muted">
        Planned for a later milestone. The backend has no Level 2 endpoints yet, so nothing is evaluated and
        no results are shown here.
      </p>
      <ul className="mt-3 divide-y divide-line-soft border-t border-line-soft">
        {PLANNED.map((p) => (
          <li key={p.title} className="py-2.5">
            <p className="text-[15px] font-semibold text-ink">{p.title}</p>
            <p className="text-sm text-faint">
              {p.what} <span className="italic">· not implemented</span>
            </p>
          </li>
        ))}
      </ul>
    </Card>
  );
}
