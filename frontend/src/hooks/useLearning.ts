import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiFailure, toApiFailure } from "@/services/api";
import type { EvaluationOut, LearningStateResponse } from "@/types/api";

type LoadState = "idle" | "loading" | "ready" | "error";

interface Store {
  studentId: string;
  data: LearningStateResponse | null;
  state: LoadState;
  error: ApiFailure | null;
  evaluating: boolean;
  evalError: ApiFailure | null;
  selectedId: string | null;
}

const empty = (studentId: string, state: LoadState = "loading"): Store => ({
  studentId,
  data: null,
  state,
  error: null,
  evaluating: false,
  evalError: null,
  selectedId: null,
});

/**
 * Level 2 learning state for the selected student, straight from the backend
 * (GET /students/{id}/learning-state). `evaluate` sends one live answer for evaluation and replaces
 * the state with the one the backend returns, so the panel updates without a page reload.
 * Everything is keyed by student, so a late response for another student is never shown.
 */
export function useLearning(studentId: string | null) {
  const [store, setStore] = useState<Store | null>(null);
  const current = useRef<string | null>(null);

  const patch = useCallback((sid: string, change: Partial<Store>) => {
    setStore((prev) => (prev && prev.studentId === sid ? { ...prev, ...change } : prev));
  }, []);

  // Only asynchronous state updates here: the effect below calls it, and "loading" for a student with
  // no stored state yet is derived during render.
  const load = useCallback(async (sid: string) => {
    try {
      const res = await api.learningState(sid);
      setStore((prev) => ({
        ...(prev && prev.studentId === sid ? prev : empty(sid)),
        data: res,
        state: "ready",
        error: null,
      }));
    } catch (err) {
      setStore((prev) => ({
        ...(prev && prev.studentId === sid ? prev : empty(sid)),
        error: toApiFailure(err),
        state: "error",
      }));
    }
  }, []);

  useEffect(() => {
    current.current = studentId;
    if (studentId) void load(studentId);
  }, [studentId, load]);

  const evaluate = useCallback(
    async (sessionId: string, messageId: string) => {
      const sid = current.current;
      if (!sid) return;
      patch(sid, { evaluating: true, evalError: null });
      try {
        const res = await api.evaluateMessage(sessionId, messageId, sid);
        patch(sid, {
          data: res.learning_state,
          state: "ready",
          selectedId: res.evaluation.evaluation_id,
          evaluating: false,
        });
      } catch (err) {
        patch(sid, { evalError: toApiFailure(err), evaluating: false });
      }
    },
    [patch],
  );

  const s = store && store.studentId === studentId ? store : null;
  const data = s?.data ?? null;
  const evaluations = data?.evaluations ?? [];
  const selected: EvaluationOut | null =
    evaluations.find((e) => e.evaluation_id === s?.selectedId) ?? evaluations[evaluations.length - 1] ?? null;

  return {
    data,
    state: (studentId ? (s?.state ?? "loading") : "idle") as LoadState,
    error: s?.error ?? null,
    reload: () => {
      if (!studentId) return Promise.resolve();
      patch(studentId, { state: "loading", error: null });
      return load(studentId);
    },
    evaluate,
    evaluating: s?.evaluating ?? false,
    evalError: s?.evalError ?? null,
    selected,
    select: (id: string) => {
      if (studentId) patch(studentId, { selectedId: id });
    },
  };
}

export type Learning = ReturnType<typeof useLearning>;
