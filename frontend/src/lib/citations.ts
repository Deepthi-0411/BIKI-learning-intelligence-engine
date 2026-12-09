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
export function sourceSummary(citations: { category: string }[]): string {
  const names: string[] = [];
  for (const c of citations) {
    const name = isNcert(c) ? "NCERT Class 9 Science (Physics)" : categoryLabel(c.category);
    if (!names.includes(name)) names.push(name);
  }
  names.sort((a, b) => Number(b.startsWith("NCERT")) - Number(a.startsWith("NCERT")));
  return names.join(" · ");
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
