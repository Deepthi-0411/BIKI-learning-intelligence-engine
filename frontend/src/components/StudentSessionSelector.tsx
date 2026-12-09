import { useId, useState, type FormEvent } from "react";
import { Loader2, Plus, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { FieldLabel } from "@/components/ui/card";
import { NativeSelect } from "@/components/ui/native-select";
import { StatusNotice } from "@/components/StatusNotice";
import type { Conversation } from "@/hooks/useConversation";
import { isTestRun, sessionOptionLabel } from "@/lib/format";

export function StudentSessionSelector({ c, locked }: { c: Conversation; locked: boolean }) {
  const studentSel = useId();
  const sessionSel = useId();
  const topicInput = useId();
  const [showForm, setShowForm] = useState(false);
  const [topic, setTopic] = useState("");
  const [showTestRuns, setShowTestRuns] = useState(false);
  const testRuns = c.sessions.filter(isTestRun).length;
  // The selected session always stays in the list, even when it is a hidden test run.
  const visibleSessions = c.sessions.filter(
    (s) => showTestRuns || !isTestRun(s) || s.session_id === c.sessionId,
  );

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    await c.createSession(topic);
    setTopic("");
    setShowForm(false);
  };

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-3 @md:grid-cols-2 @2xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] @md:items-end">
        <div>
          <FieldLabel>
            <label htmlFor={studentSel}>Student</label>
          </FieldLabel>
          <div className="mt-1">
            <NativeSelect
              id={studentSel}
              value={c.studentId ?? ""}
              onChange={(e) => c.selectStudent(e.target.value)}
              disabled={locked || c.studentsState !== "ready" || c.students.length === 0}
            >
              {c.studentsState === "loading" && <option value="">Loading students…</option>}
              {c.studentsState === "error" && <option value="">Students unavailable</option>}
              {c.studentsState === "ready" && c.students.length === 0 && (
                <option value="">No students</option>
              )}
              {c.students.map((s) => (
                <option key={s.student_id} value={s.student_id}>
                  {s.display_name ? `${s.display_name} (${s.student_id})` : s.student_id}
                </option>
              ))}
            </NativeSelect>
          </div>
        </div>

        <div>
          <FieldLabel>
            <label htmlFor={sessionSel}>Session</label>
          </FieldLabel>
          <div className="mt-1">
            <NativeSelect
              id={sessionSel}
              value={c.sessionId ?? ""}
              onChange={(e) => c.selectSession(e.target.value)}
              disabled={locked || c.sessionsState !== "ready" || c.sessions.length === 0}
            >
              {c.sessionsState === "loading" && <option value="">Loading sessions…</option>}
              {c.sessionsState === "error" && <option value="">Sessions unavailable</option>}
              {c.sessionsState === "ready" && c.sessions.length === 0 && (
                <option value="">No sessions yet</option>
              )}
              {c.draft && (
                <option value="">
                  New {c.mode.charAt(0).toUpperCase() + c.mode.slice(1)} conversation (not saved yet)
                </option>
              )}
              {visibleSessions.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {sessionOptionLabel(s)}
                </option>
              ))}
            </NativeSelect>
          </div>
          {testRuns > 0 && (
            <label className="mt-1.5 flex cursor-pointer items-center gap-1.5 text-xs text-muted">
              <input
                type="checkbox"
                checked={showTestRuns}
                onChange={(e) => setShowTestRuns(e.target.checked)}
                className="size-3.5 accent-[var(--color-navy,#1f3a68)]"
              />
              Show test runs ({testRuns})
            </label>
          )}
        </div>

        <Button
          variant="soft"
          size="lg"
          className="w-full @md:col-span-2 @2xl:col-span-1 @2xl:w-auto"
          onClick={() => setShowForm((v) => !v)}
          disabled={locked || !c.studentId || c.creating}
          aria-expanded={showForm}
        >
          {c.creating ? <Loader2 className="animate-spin" aria-hidden /> : <Plus aria-hidden />}
          New session
        </Button>
      </div>

      {showForm && (
        <form
          onSubmit={submit}
          className="flex flex-col gap-2 rounded-lg border border-line-soft bg-page p-3 @md:flex-row @md:items-end"
        >
          <div className="flex-1">
            <FieldLabel>
              <label htmlFor={topicInput}>Topic (optional)</label>
            </FieldLabel>
            <input
              id={topicInput}
              value={topic}
              maxLength={128}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="e.g. Force and Laws of Motion"
              className="mt-1 h-10 w-full rounded-lg border border-line bg-panel px-3 text-[15px] placeholder:text-faint"
            />
          </div>
          <div className="flex gap-2">
            <Button type="submit" disabled={c.creating}>
              {c.creating && <Loader2 className="animate-spin" aria-hidden />}
              Create session
            </Button>
            <Button variant="ghost" size="icon" onClick={() => setShowForm(false)} aria-label="Cancel">
              <X aria-hidden />
            </Button>
          </div>
        </form>
      )}

      {c.studentsError && (
        <StatusNotice
          tone="danger"
          title="Could not load students"
          action={
            <Button size="sm" variant="outline" onClick={() => void c.reloadStudents()}>
              Retry
            </Button>
          }
        >
          {c.studentsError.message}
        </StatusNotice>
      )}
      {c.sessionsError && (
        <StatusNotice
          tone="danger"
          title="Could not load sessions"
          action={
            <Button size="sm" variant="outline" onClick={() => void c.reloadSessions()}>
              Retry
            </Button>
          }
        >
          {c.sessionsError.message}
        </StatusNotice>
      )}
      {c.createError && (
        <StatusNotice tone="danger" title="Could not create the session">
          {c.createError.message} ({c.createError.code})
        </StatusNotice>
      )}
    </div>
  );
}
