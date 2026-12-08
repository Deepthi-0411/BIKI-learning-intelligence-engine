import { useCallback, useEffect, useState } from "react";
import { api, toApiFailure, type ApiFailure } from "@/services/api";
import type { ModelsResponse } from "@/types/api";

export type BackendState = "checking" | "ready" | "not_ready" | "unreachable";

interface Health {
  state: Exclude<BackendState, "checking">;
  error: ApiFailure | null;
  models: ModelsResponse | null;
}

/** GET /health/ready (database, pgvector, migrations) and /health/models (startup model check). */
async function probeHealth(): Promise<Health> {
  let state: Health["state"];
  let error: ApiFailure | null = null;
  try {
    const ready = await api.ready();
    state = ready.status === "ready" ? "ready" : "not_ready";
  } catch (err) {
    error = toApiFailure(err);
    // /health/ready answers 503 with its own body when the DB is not ready.
    state = error.status === 503 ? "not_ready" : "unreachable";
  }
  let models: ModelsResponse | null = null;
  try {
    models = await api.models();
  } catch {
    models = null;
  }
  return { state, error, models };
}

export function useBackendHealth() {
  const [state, setState] = useState<BackendState>("checking");
  const [error, setError] = useState<ApiFailure | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);

  const apply = useCallback((h: Health) => {
    setState(h.state);
    setError(h.error);
    setModels(h.models);
  }, []);

  useEffect(() => {
    let live = true;
    void probeHealth().then((h) => {
      if (live) apply(h);
    });
    return () => {
      live = false;
    };
  }, [apply]);

  const recheck = useCallback(async () => {
    setState("checking");
    apply(await probeHealth());
  }, [apply]);

  return { state, error, models, recheck };
}
