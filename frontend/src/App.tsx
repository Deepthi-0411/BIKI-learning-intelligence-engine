import { useCallback, useEffect, useMemo, useRef } from "react";
import { AppHeader } from "@/components/AppHeader";
import { ConversationPanel } from "@/components/ConversationPanel";
import { DiagnosticsPanel } from "@/components/DiagnosticsPanel";
import { AnswerEvaluationPanel } from "@/components/AnswerEvaluationPanel";
import { LearningIntelligencePanel } from "@/components/LearningIntelligencePanel";
import { useBackendHealth } from "@/hooks/useBackendHealth";
import { useConversation } from "@/hooks/useConversation";
import { isHelpRequest, useLearning } from "@/hooks/useLearning";
import { challengeAttempts } from "@/lib/challengeAttempts";

export default function App() {
  const health = useBackendHealth();
  const c = useConversation();
  const diagRef = useRef<HTMLElement>(null);
  const learning = useLearning(c.studentId);
  const evaluated = useRef(new Set<string>());

  // Level 2: a Challenge-mode reply to the student's attempt at BIKI's question means that
  // message was an answer, so it is evaluated and the learning panel updates in place.
  const reply = c.lastReply;
  const { entries, sessionId } = c;
  const { evaluate } = learning;
  useEffect(() => {
    if (!reply || !sessionId || reply.session_id !== sessionId || reply.replayed) return;
    const studentKey = reply.student_message_id;
    if (evaluated.current.has(studentKey)) return;
    const idx = entries.findIndex((e) => e.key === studentKey);
    const before = idx > 0 ? entries.slice(0, idx).findLast((e) => e.role === "tutor") : undefined;
    const answeredQuestion = before?.response?.awaiting_student_attempt ?? before?.awaitingAttempt ?? false;
    if (before?.mode !== "challenge" || !answeredQuestion) return;
    if (reply.status === "out_of_scope") return; // "What is the capital of France?" is not an answer
    if (isHelpRequest(entries[idx]?.content ?? "")) return; // "Can I have a hint?" is not an attempt
    evaluated.current.add(studentKey);
    void evaluate(sessionId, studentKey);
  }, [reply, entries, sessionId, evaluate]);

  // This session's Challenge answers with no evaluation yet: Refresh evaluates them.
  const { allEntries, session } = c;
  const evaluations = learning.data?.evaluations;
  const unevaluated = useMemo(() => {
    if (session?.origin !== "live") return [];
    const done = new Set((evaluations ?? []).map((e) => e.message_id));
    return challengeAttempts(allEntries).filter((id) => !done.has(id));
  }, [allEntries, session, evaluations]);

  const showDiagnostics = useCallback(
    (key: string) => {
      if (key) c.selectTutor(key);
      // In the stacked (small-screen) layout the panel is below the conversation: bring it into view.
      if (window.matchMedia("(max-width: 767px)").matches) {
        diagRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
        diagRef.current?.focus({ preventScroll: true });
      }
    },
    [c],
  );

  return (
    <div className="mx-auto flex min-h-screen max-w-[1440px] flex-col gap-4 p-3 sm:p-4 lg:gap-5 lg:p-6">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:rounded-md focus:bg-panel focus:px-3 focus:py-2"
      >
        Skip to conversation
      </a>
      <AppHeader backend={health.state} onRecheck={() => void health.recheck()} />

      {health.state === "unreachable" && (
        <div
          role="alert"
          className="rounded-xl border border-[#efc7c3] bg-danger-soft px-4 py-3 text-sm text-danger"
        >
          BIKI can’t reach its server right now. Make sure the backend is running, then press “Tutor offline”
          above to try again.
        </div>
      )}

      <main
        id="main"
        className="grid flex-1 grid-cols-1 items-start gap-4 md:grid-cols-[minmax(0,1fr)_minmax(280px,320px)] lg:grid-cols-[minmax(0,1.6fr)_minmax(340px,1fr)] lg:gap-5"
      >
        <ConversationPanel c={c} onShowDiagnostics={showDiagnostics} />
        <aside
          className="flex min-w-0 flex-col gap-4 lg:gap-5"
          aria-label="Diagnostics and learning intelligence"
        >
          <DiagnosticsPanel ref={diagRef} subject={c.subject} onReload={() => void c.reloadDiagnostics()} />
          {/* Level 2: this session's evaluated answers, then misconceptions and the next step. */}
          <AnswerEvaluationPanel
            l={learning}
            studentName={c.students.find((s) => s.student_id === c.studentId)?.display_name ?? null}
            sessionId={c.sessionId}
            unevaluated={unevaluated}
          />
          <LearningIntelligencePanel
            l={learning}
            studentName={c.students.find((s) => s.student_id === c.studentId)?.display_name ?? null}
            onStartActivity={c.startActivity}
            canStart={!!c.studentId && !c.creating && c.pending?.state !== "sending"}
          />
        </aside>
      </main>

      <footer className="px-1 pb-2 text-xs text-muted">
        B.I.K.I. Academic AI · CBSE Class 9 Physics · answers are generated by the backend from curated NCERT
        and supplementary sources.
      </footer>
    </div>
  );
}
