import { forwardRef, type ReactNode } from "react";
import type { DiagnosticsSubject } from "@/types/chat";
import type { TutorDiagnostics } from "@/types/api";
import { Card, FieldLabel } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StatusNotice } from "@/components/StatusNotice";
import { EvidenceReferences } from "@/components/EvidenceReferences";
import { Unavailable } from "@/components/Unavailable";
import { fmtInt, fmtMs, fmtScore, humanize } from "@/lib/format";

interface Props {
  subject: DiagnosticsSubject;
  onReload: () => void;
}

export const DiagnosticsPanel = forwardRef<HTMLElement, Props>(({ subject, onReload }, ref) => (
  <Card
    ref={ref}
    aria-labelledby="diag-title"
    tabIndex={-1}
    className="min-w-0 scroll-mt-4 focus:outline-none"
  >
    <h2 id="diag-title" className="text-xl font-semibold text-ink sm:text-2xl">
      AI diagnostics
    </h2>
    <div className="mt-3">
      <Body subject={subject} onReload={onReload} />
    </div>
    <p className="mt-5 border-t border-line-soft pt-3 text-xs text-muted">
      Every value comes from the backend's reply or its stored diagnostics. “unavailable” means the backend
      did not report it; nothing is estimated.
    </p>
  </Card>
));
DiagnosticsPanel.displayName = "DiagnosticsPanel";

function Body({ subject, onReload }: Props) {
  if (subject.kind === "none") {
    return (
      <>
        <ModelBlock d={null} />
        <Tiles d={null} />
        <p className="mt-4 text-sm text-muted">
          No BIKI reply in this session yet. Diagnostics appear after the first answer.
        </p>
      </>
    );
  }

  if (subject.kind === "historical") {
    return (
      <StatusNotice tone="info" title="Historical dataset turn">
        This tutor turn comes from the supplied interaction dataset, not from BIKI's model, so there is no
        model, token, latency, retrieval or citation data for it.
      </StatusNotice>
    );
  }

  const d = subject.diagnostics;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted">
        <span>Selected reply:</span>
        {subject.mode && <Badge>{subject.mode}</Badge>}
        <Badge
          tone={
            subject.status === "answered"
              ? "ok"
              : subject.status === "provider_error" || subject.status === "invalid_output"
                ? "danger"
                : "warn"
          }
        >
          {humanize(subject.status)}
        </Badge>
        {subject.messageId && (
          <code className="break-all font-mono text-[11px] text-faint" title="Tutor message id">
            {subject.messageId}
          </code>
        )}
      </div>

      {subject.diagnosticsState === "loading" && !d && (
        <StatusNotice tone="loading" title="Loading stored diagnostics…" />
      )}
      {subject.diagnosticsState === "error" && (
        <StatusNotice
          tone="danger"
          title="Could not load diagnostics"
          action={
            <Button size="sm" variant="outline" onClick={onReload}>
              Retry
            </Button>
          }
        >
          {subject.diagnosticsError?.message}
        </StatusNotice>
      )}

      <ModelBlock d={d} />
      <Tiles d={d} />
      {d && <RunDetails d={d} />}

      <section aria-labelledby="evidence-title" className="space-y-3">
        <h3 id="evidence-title" className="text-lg font-semibold text-ink">
          Retrieved evidence &amp; references
        </h3>
        {d && <RetrievalSummary d={d} />}
        <EvidenceReferences
          citations={subject.citations}
          evidence={subject.evidence}
          retrieval={d?.retrieval ?? null}
        />
      </section>
    </div>
  );
}

function ModelBlock({ d }: { d: TutorDiagnostics | null }) {
  return (
    <div>
      <FieldLabel>Model</FieldLabel>
      <p className="mt-0.5 break-all text-lg text-ink">
        {d?.model_used ?? (
          <Unavailable
            className="text-base"
            text={d ? "unavailable (no generation request was sent)" : "unavailable"}
          />
        )}
      </p>
      {d && <p className="text-xs text-muted">Provider: {d.provider}</p>}
      {d && d.model_requested && d.model_requested !== d.model_used && (
        <p className="text-xs text-muted">Configured: {d.model_requested}</p>
      )}
      {d?.provider_fallback === "used" && (
        <p className="text-xs text-muted">
          Fallback used{d.provider_fallback_reason ? ` after ${d.provider_fallback_reason}` : ""}.
        </p>
      )}
      {d && (
        <p className="mt-0.5 text-xs text-muted">
          Fingerprint: {d.model_version ?? "unavailable"} · prompt {d.prompt_version}
          {d.finish_reason ? ` · finish: ${d.finish_reason}` : ""}
        </p>
      )}
    </div>
  );
}

function Tile({ label, value, unit }: { label: string; value: string | null; unit?: string }) {
  return (
    <div className="min-w-0 rounded-lg border border-line px-3 py-2">
      <FieldLabel className="text-[10px]">{label}</FieldLabel>
      <p className="mt-1 break-words text-base font-medium leading-tight text-ink lg:text-lg">
        {value ?? (
          <span className="text-faint" title="unavailable">
            —{unit ? ` ${unit}` : ""}
            <span className="sr-only"> unavailable</span>
          </span>
        )}
      </p>
    </div>
  );
}

function Tiles({ d }: { d: TutorDiagnostics | null }) {
  return (
    <div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Tile label="Latency" value={fmtMs(d?.latency_ms?.total)} unit="ms" />
        <Tile label="Input tokens" value={fmtInt(d?.tokens.input)} />
        <Tile label="Output tokens" value={fmtInt(d?.tokens.output)} />
      </div>
      {d && (
        <p className="mt-1 text-[11px] text-faint">
          Latency: whole answer (retrieval + generation). Tokens: answer generation
          {d.repair_attempted ? " incl. repair" : ""}
          {d.tokens.thoughts !== null ? ` · reasoning ${fmtInt(d.tokens.thoughts)}` : ""}.
        </p>
      )}
    </div>
  );
}

function Row({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div className="flex justify-between gap-3 py-1 text-[13px]">
      <dt className="shrink-0 text-muted">{k}</dt>
      <dd className="min-w-0 break-words text-right text-ink">{children}</dd>
    </div>
  );
}

function RunDetails({ d }: { d: TutorDiagnostics }) {
  const stages = Object.entries(d.latency_ms ?? {}).filter(([k]) => k !== "total");
  const failed = !!(d.error_category || d.error_code || d.provider_error || d.failed_stage);
  return (
    <details className="rounded-lg border border-line-soft px-3 py-2" open={failed}>
      <summary className="cursor-pointer text-sm font-medium text-navy">
        Run details{failed ? " · error" : ""}
        {d.warnings.length ? ` · ${d.warnings.length} warning${d.warnings.length > 1 ? "s" : ""}` : ""}
      </summary>
      <dl className="mt-1 divide-y divide-line-soft">
        <Row k="Latency by stage">
          {stages.map(([k, v]) => (
            <span key={k} className="block">
              {k}: {fmtMs(v) ?? <span className="text-faint">not run</span>}
            </span>
          ))}
        </Row>
        <Row k="API attempts / retries">
          {d.attempts} / {d.retries}
          {d.retry_wait_s > 0 ? ` · waited ${d.retry_wait_s.toFixed(1)} s` : ""}
        </Row>
        {d.http_status !== null && <Row k="Last HTTP status">{d.http_status}</Row>}
        {d.failed_stage && <Row k="Failed stage">{d.failed_stage}</Row>}
        {d.error_category && <Row k="Error category">{d.error_category}</Row>}
        {d.error_code && <Row k="Error code">{d.error_code}</Row>}
        {d.retry_after_s !== null && <Row k="Retry after">{d.retry_after_s} s</Row>}
        {d.provider_error && <Row k="Provider error">{d.provider_error}</Row>}
        <Row k="History turns used">{d.history_turns}</Row>
        {d.rewrite && (
          <Row k="Query rewrite">
            {humanize(d.rewrite.method)}
            {d.rewrite.latency_ms !== null ? ` · ${fmtMs(d.rewrite.latency_ms)}` : ""}
            {d.rewrite.input_tokens !== null
              ? ` · ${fmtInt(d.rewrite.input_tokens)} in / ${fmtInt(d.rewrite.output_tokens) ?? "—"} out`
              : ""}
            {d.rewrite.fallback_reason ? ` · ${d.rewrite.fallback_reason}` : ""}
          </Row>
        )}
        <Row k="Embedding model">
          {d.embedding_model}
          {d.embedding
            ? ` · ${d.embedding.cache_hit ? "cache hit" : `${d.embedding.attempts} request(s)`}`
            : ""}
          {d.embedding?.error_category ? ` · ${d.embedding.error_category}` : ""}
        </Row>
        {d.request_id && (
          <Row k="Provider request id">
            <code className="font-mono text-[11px]">{d.request_id}</code>
          </Row>
        )}
        {d.warnings.length > 0 && (
          <Row k="Warnings">
            {d.warnings.map((w) => (
              <span key={w} className="block">
                {w}
              </span>
            ))}
          </Row>
        )}
      </dl>
    </details>
  );
}

function RetrievalSummary({ d }: { d: TutorDiagnostics }) {
  const r = d.retrieval;
  const exp = r.expansion;
  return (
    <div className="rounded-lg bg-page px-3 py-2 text-[13px] text-muted">
      <p>
        <span className="font-medium text-ink">{r.method === "hybrid" ? "Hybrid" : "Vector"} search</span> ·
        kept {r.kept} of {r.candidates} candidates · best cosine {fmtScore(r.best_score) ?? "unavailable"}{" "}
        (threshold {fmtScore(r.threshold, 2)}){r.grounded ? "" : " · not grounded"}
      </p>
      {r.queries.length > 0 && (
        <ul className="mt-1 space-y-0.5">
          {r.queries.map((q, i) => (
            <li key={i} className="break-words">
              <span className="text-faint">query {i}:</span> “{q}”
            </li>
          ))}
        </ul>
      )}
      {exp && (
        <p className="mt-1 break-words">
          <span className="text-faint">expansion:</span> {humanize(exp.method)}
          {exp.query ? ` → “${exp.query}”` : ""}
          {exp.reason ? ` (${exp.reason})` : ""}
        </p>
      )}
      {d.failed_stage === "embedding" && (
        <p className="mt-1 text-warn">Retrieval did not run: the embedding call failed.</p>
      )}
    </div>
  );
}
