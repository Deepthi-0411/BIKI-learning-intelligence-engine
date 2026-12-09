import { GraduationCap, RefreshCw } from "lucide-react";
import type { BackendState } from "@/hooks/useBackendHealth";
import { cn } from "@/lib/utils";

const STATE_TEXT: Record<BackendState, string> = {
  checking: "Connecting…",
  ready: "Tutor available 24/7",
  not_ready: "Tutor starting up",
  unreachable: "Tutor offline",
};

interface Props {
  backend: BackendState;
  onRecheck: () => void;
}

export function AppHeader({ backend, onRecheck }: Props) {
  // What the badge means: the backend answered /health/ready (database, pgvector and migrations OK).
  // It does not call Gemini; a model failure shows on the reply itself and in AI diagnostics.
  const statusTitle =
    backend === "ready"
      ? "BIKI's server, database and knowledge base are ready. Click to check again."
      : backend === "not_ready"
        ? "BIKI's server is running but its database is not ready yet. Click to check again."
        : backend === "unreachable"
          ? "BIKI's server cannot be reached. Start the backend, then click to check again."
          : "Checking BIKI's server…";

  return (
    <header className="rounded-2xl border border-line bg-panel px-4 py-3 sm:px-6 sm:py-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <div className="flex items-center gap-3 sm:gap-4">
          <span
            aria-hidden
            className="grid size-10 place-items-center rounded-xl bg-navy text-white sm:size-11"
          >
            <GraduationCap className="size-6" />
          </span>
          <div className="leading-tight">
            <p className="text-xl font-bold tracking-tight text-navy sm:text-2xl">BIKI</p>
            <p className="text-xs text-muted sm:text-sm">CBSE Class 9 Physics tutor</p>
          </div>
          <span aria-hidden className="mx-1 hidden h-8 w-px bg-line sm:block" />
          <h1 className="text-lg font-semibold text-ink sm:text-2xl">AI Learning Playground</h1>
        </div>
        <button
          type="button"
          onClick={onRecheck}
          title={statusTitle}
          className="ml-auto inline-flex items-center gap-1.5 rounded-full border border-line-soft px-3 py-1 text-xs text-muted hover:bg-page sm:text-sm"
          aria-label={`${STATE_TEXT[backend]}. Check the connection again`}
        >
          <span
            aria-hidden
            className={cn(
              "size-2 rounded-full",
              backend === "ready" && "bg-ok",
              backend === "checking" && "bg-faint",
              backend === "not_ready" && "bg-warn",
              backend === "unreachable" && "bg-danger",
            )}
          />
          {STATE_TEXT[backend]}
          <RefreshCw aria-hidden className="size-3" />
        </button>
      </div>
    </header>
  );
}
