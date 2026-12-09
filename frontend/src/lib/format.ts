/** Display helpers. They never invent a value: a missing input renders as null / "unavailable". */

export function fmtMs(ms: number | null | undefined): string | null {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return null;
  if (ms >= 10_000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.round(ms).toLocaleString()} ms`;
}

export function fmtInt(n: number | null | undefined): string | null {
  if (n === null || n === undefined || !Number.isFinite(n)) return null;
  return n.toLocaleString();
}

export function fmtScore(n: number | null | undefined, digits = 3): string | null {
  if (n === null || n === undefined || !Number.isFinite(n)) return null;
  return n.toFixed(digits);
}

export function fmtPages(start: number | null, end: number | null): string | null {
  if (start === null && end === null) return null;
  if (start !== null && end !== null && end !== start) return `pp. ${start}–${end}`;
  return `p. ${start ?? end}`;
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function humanize(code: string): string {
  return code.replace(/_/g, " ");
}

/** Sessions created by the evaluation and demo scripts, not by a student (hidden by default). */
const TEST_RUN_TOPIC = /^(M\d+ (eval|demo)\b|Mode (preview|check)\b|Answer quality check\b)/i;

export function isTestRun(s: { origin: string; topic: string | null }): boolean {
  return s.origin === "live" && !!s.topic && TEST_RUN_TOPIC.test(s.topic);
}

/** "Force and Laws of Motion · 09 Dec, 07:02" for live sessions; the dataset label for history. */
export function sessionOptionLabel(s: {
  origin: string;
  topic: string | null;
  label: string;
  created_at: string;
}): string {
  if (s.origin === "imported") return `${s.label} · history (read-only)`;
  return `${s.topic?.trim() || "Untitled session"} · ${fmtTime(s.created_at)}`;
}
