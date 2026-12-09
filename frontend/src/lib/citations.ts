import type { ResolvedCitation } from "@/types/api";
import { fmtPages } from "@/lib/format";

/** Backend categories: ncert_textbook, supplementary_nasa, supplementary_isro, ... */
export function isNcert(c: { category: string }) {
  return c.category.toLowerCase().startsWith("ncert");
}

export function categoryLabel(category: string): string {
  const cat = category.toLowerCase();
  if (cat.startsWith("ncert")) return "NCERT";
  if (cat.startsWith("supplementary_")) return cat.slice("supplementary_".length).toUpperCase();
  return category;
}

/**
 * The one-line source shown under a chat reply: "NCERT Class 9 Science (Physics)", plus NASA / ISRO
 * when cited. Chapter, section and page stay in the diagnostics panel (the assessment requires them there).
 */
export function sourceSummary(citations: { category: string; published?: string | null }[]): string {
  const dates = new Map<string, string[]>();
  for (const c of citations) {
    const name = isNcert(c) ? "NCERT Class 9 Science (Physics)" : categoryLabel(c.category);
    const list = dates.get(name) ?? [];
    // NASA / ISRO: the publication date when the source states one (NCERT: no book details).
    const date = isNcert(c) ? null : fmtPublished(c.published);
    if (date && !list.includes(date)) list.push(date);
    dates.set(name, list);
  }
  const names = [...dates.keys()].toSorted(
    (a, b) => Number(b.startsWith("NCERT")) - Number(a.startsWith("NCERT")),
  );
  return names
    .map((n) => {
      const d = dates.get(n) ?? [];
      return d.length ? `${n} (published ${d.join(", ")})` : n;
    })
    .join(" · ");
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2025-02-08" -> "8 Feb 2025", "2026-04" -> "Apr 2026", "2021" -> "2021"; anything else as given. */
export function fmtPublished(value: string | null | undefined): string | null {
  if (!value) return null;
  const m = /^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$/.exec(value.trim());
  if (!m) return value.trim();
  const [, y, mo, d] = m;
  const month = mo ? MONTHS[Number(mo) - 1] : undefined;
  if (!month) return y ?? value.trim();
  return d ? `${Number(d)} ${month} ${y}` : `${month} ${y}`;
}

/** "Chapter 9 · §9.2 Balanced and unbalanced forces · pp. 115–116", from the citation's own fields. */
export function locationText(c: ResolvedCitation): string | null {
  const parts = [
    c.chapter ? (/^\d/.test(c.chapter) ? `Chapter ${c.chapter}` : c.chapter) : null,
    c.section || c.section_title
      ? [c.section ? `§${c.section}` : null, c.section_title].filter(Boolean).join(" ")
      : null,
    fmtPages(c.page_start, c.page_end),
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : null;
}

/** Student view: drop the "[E2]" markers (and the space before them); the source is shown once below. */
const MARKER_WITH_SPACE = /[ \t\u00a0]?\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\](?!\()/g;

export function stripMarkers(text: string): string {
  return text.replace(MARKER_WITH_SPACE, "");
}
