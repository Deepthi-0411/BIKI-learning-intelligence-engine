/** Display labels and badge tones for Level 2 values (verdicts, statuses, states, activities). */
import type { Activity, ConceptState, MisconceptionStatus, Verdict } from "@/types/api";

type Tone = "neutral" | "info" | "ok" | "warn" | "danger";

export const VERDICT: Record<Verdict, { label: string; tone: Tone }> = {
  correct: { label: "Correct", tone: "ok" },
  partially_correct: { label: "Partially correct", tone: "warn" },
  incorrect: { label: "Incorrect", tone: "danger" },
  correct_flawed_reasoning: { label: "Correct, flawed reasoning", tone: "warn" },
  insufficient_evidence: { label: "Not enough evidence", tone: "neutral" },
};
/** The five verdicts in the order the requirement lists them. */
export const VERDICT_ORDER: Verdict[] = [
  "correct",
  "partially_correct",
  "incorrect",
  "correct_flawed_reasoning",
  "insufficient_evidence",
];
/** One plain sentence per verdict, as the evaluator prompt defines it. */
export const VERDICT_MEANING: Record<Verdict, string> = {
  correct: "Correct: the answer is right and nothing in it is wrong.",
  partially_correct: "Partially correct: some required parts are right, others are wrong or missing.",
  incorrect: "Incorrect: the main claim is wrong.",
  correct_flawed_reasoning:
    "Correct, flawed reasoning: the result is right but the stated reason has a physics error.",
  insufficient_evidence: "Not enough evidence: the answer is too vague or short to judge yet.",
};
export const REASONING: Record<"sound" | "flawed" | "absent", string> = {
  sound: "given and correct",
  flawed: "given but wrong",
  absent: "not given",
};
export const STATUS: Record<MisconceptionStatus, { label: string; tone: Tone }> = {
  suspected: { label: "Suspected", tone: "warn" },
  confirmed: { label: "Confirmed", tone: "danger" },
  needs_more_evidence: { label: "Needs more evidence", tone: "info" },
  resolved: { label: "Resolved", tone: "ok" },
};
export const STATE: Record<ConceptState, { label: string; tone: Tone }> = {
  no_evidence: { label: "No evidence", tone: "neutral" },
  emerging: { label: "Emerging", tone: "danger" },
  developing: { label: "Developing", tone: "warn" },
  secure: { label: "Secure", tone: "ok" },
};
export const ACTIVITY: Record<Activity, string> = {
  revisit_concept: "Revisit the concept and its textbook section",
  clarifying_question: "Answer a clarifying question",
  simpler_question: "Try a simpler question",
  conceptual_question: "Explain why (conceptual question)",
  numerical_problem: "Solve a numerical problem",
  challenge_question: "Try a harder question",
};
