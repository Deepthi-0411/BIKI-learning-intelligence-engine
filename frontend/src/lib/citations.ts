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
