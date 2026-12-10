import type {
  EvidenceItem,
  ResolvedCitation,
  RetrievalChunkDiagnostics,
  RetrievalDiagnostics,
} from "@/types/api";
import { CitationLine } from "@/components/CitationLine";
import { isNcert } from "@/lib/citations";
import { Badge } from "@/components/ui/badge";
import { FieldLabel } from "@/components/ui/card";
import { fmtScore } from "@/lib/format";
import { Unavailable } from "@/components/Unavailable";

interface Props {
  citations: ResolvedCitation[] | null;
  /** null: not available for this message (stored replies keep citations and chunk scores only). */
  evidence: EvidenceItem[] | null;
  retrieval: RetrievalDiagnostics | null;
}

/** " · NCERT", from the chunk id ("NCERT-9SCI-2026-CH06-s6.1-001"); "" for an unknown source. */
function publisher(chunkId: string): string {
  const name = chunkId.split("-", 1)[0] ?? "";
  return ["NCERT", "NASA", "ISRO"].includes(name) ? ` · ${name}` : "";
}

/** Citations split into NCERT / supplementary, then every retrieved chunk with its scores. */
export function EvidenceReferences({ citations, evidence, retrieval }: Props) {
  const academic = (citations ?? []).filter(isNcert);
  const supplementary = (citations ?? []).filter((c) => !isNcert(c));
  const byChunk = new Map((evidence ?? []).map((e) => [e.chunk_id, e]));
  const citedChunks = new Set((citations ?? []).map((c) => c.chunk_id));
  // Kept chunks in prompt order; older replies stored none, then the evidence list stands in.
  const chunks: RetrievalChunkDiagnostics[] = retrieval?.chunks?.length
    ? retrieval.chunks
    : (evidence ?? []).map((e) => ({ chunk_id: e.chunk_id, score: e.score }));

  return (
    <div className="space-y-4">
      <div>
        <FieldLabel>Academic (NCERT): chapter / section / page</FieldLabel>
        {citations === null ? (
          <Unavailable className="mt-1 block" />
        ) : academic.length ? (
          <ul className="mt-1.5 space-y-2">
            {academic.map((c) => (
              <li key={`${c.evidence_id}-${c.chunk_id}`}>
                <CitationLine c={c} />
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-sm text-muted">No NCERT source cited in this reply.</p>
        )}
      </div>

      <div>
        <FieldLabel>Supplementary: source / URL</FieldLabel>
        {citations === null ? (
          <Unavailable className="mt-1 block" />
        ) : supplementary.length ? (
          <ul className="mt-1.5 space-y-2">
            {supplementary.map((c) => (
              <li key={`${c.evidence_id}-${c.chunk_id}`}>
                <CitationLine c={c} />
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-sm text-muted">No supplementary source cited in this reply.</p>
        )}
      </div>

      <div>
        <FieldLabel>Retrieved: chunk ID / score / evidence</FieldLabel>
        {chunks.length > 0 && (
          <p className="mt-1 text-xs text-muted">
            Every passage is from a trusted source (NCERT, NASA or ISRO). “Used in answer” marks the ones this
            reply is based on; the others were found but not needed.
          </p>
        )}
        {!retrieval ? (
          <Unavailable className="mt-1 block" />
        ) : chunks.length === 0 && retrieval.kept > 0 ? (
          <p className="mt-1 text-sm text-muted">
            {retrieval.kept} chunk{retrieval.kept > 1 ? "s" : ""} kept, but per-chunk IDs and scores were not
            recorded in this reply's stored diagnostics. Cited chunk IDs:{" "}
            {citedChunks.size ? [...citedChunks].join(", ") : <Unavailable />}
          </p>
        ) : chunks.length === 0 ? (
          <p className="mt-1 text-sm text-muted">
            No chunk passed the relevance threshold ({fmtScore(retrieval.threshold, 2) ?? "—"}).
          </p>
        ) : (
          <ul className="mt-1.5 divide-y divide-line-soft rounded-lg border border-line-soft">
            {chunks.map((ch, i) => {
              const ev = byChunk.get(ch.chunk_id);
              const cosine = typeof ch.cosine === "number" ? ch.cosine : ch.score;
              const cited = ev ? ev.cited : citedChunks.has(ch.chunk_id);
              return (
                <li key={`${ch.chunk_id}-${i}`} className="px-3 py-2 text-[13px]">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {ev && <Badge tone="neutral">{ev.evidence_id}</Badge>}
                    <code className="break-all font-mono text-[12px] text-ink">{ch.chunk_id}</code>
                    <Badge tone="ok">trusted source{publisher(ch.chunk_id)}</Badge>
                    {cited && <Badge tone="info">used in answer</Badge>}
                  </div>
                  <dl className="mt-1 grid grid-cols-2 gap-x-3 gap-y-0.5 text-muted sm:grid-cols-4">
                    <Metric label="cosine" value={fmtScore(cosine)} />
                    {retrieval.method === "hybrid" && (
                      <>
                        <Metric label="vector rank" value={ch.vector_rank ?? null} none="not in list" />
                        <Metric label="text rank" value={ch.fts_rank ?? null} none="not in list" />
                        <Metric label="RRF" value={fmtScore(ch.rrf as number | undefined, 4)} />
                      </>
                    )}
                  </dl>
                  {ev?.excerpt && (
                    <details className="mt-1">
                      <summary className="cursor-pointer text-xs font-medium text-navy">
                        Evidence excerpt{ev.source_id ? ` · ${ev.source_id}` : ""}
                      </summary>
                      <p className="mt-1 whitespace-pre-wrap break-words rounded-md bg-page p-2 text-xs text-ink">
                        {ev.excerpt}
                      </p>
                    </details>
                  )}
                </li>
              );
            })}
          </ul>
        )}
        {retrieval && evidence === null && chunks.length > 0 && (
          <p className="mt-1 text-xs text-faint">
            Evidence excerpts are only returned with a live reply; the stored diagnostics keep chunk IDs and
            scores.
          </p>
        )}
      </div>
    </div>
  );
}

function Metric({
  label,
  value,
  none = "—",
}: {
  label: string;
  value: string | number | null | undefined;
  none?: string;
}) {
  return (
    <div className="min-w-0">
      <dt className="text-[10px] uppercase tracking-wide text-faint">{label}</dt>
      <dd className="font-mono text-[12px] text-ink">
        {value === null || value === undefined ? <span className="text-faint">{none}</span> : value}
      </dd>
    </div>
  );
}
