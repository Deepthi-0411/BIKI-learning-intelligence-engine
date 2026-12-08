import { ExternalLink } from "lucide-react";
import type { ResolvedCitation } from "@/types/api";
import { categoryLabel, isNcert, locationText } from "@/lib/citations";
import { Badge } from "@/components/ui/badge";

/** One citation exactly as the backend resolved it. */
export function CitationLine({ c, showClaim = true }: { c: ResolvedCitation; showClaim?: boolean }) {
  const loc = locationText(c);
  return (
    <div className="min-w-0 text-[13px] leading-snug">
      <div className="flex flex-wrap items-center gap-1.5">
        <Badge tone={isNcert(c) ? "info" : "neutral"}>
          {c.evidence_id} · {categoryLabel(c.category)}
        </Badge>
        <a
          href={c.url}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex min-w-0 items-center gap-1 font-medium text-navy underline decoration-line underline-offset-2 hover:decoration-navy"
        >
          <span className="break-words">{c.title}</span>
          <ExternalLink aria-hidden className="size-3 shrink-0" />
          <span className="sr-only">(opens in a new tab)</span>
        </a>
      </div>
      <div className="mt-0.5 text-muted">
        {c.publisher}
        {loc && <> · {loc}</>}
        {c.published && <> · published {c.published}</>}
      </div>
      {showClaim && c.claim && <div className="mt-0.5 text-ink/80">Supports: “{c.claim}”</div>}
    </div>
  );
}
