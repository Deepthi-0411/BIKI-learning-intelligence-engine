import type { ReactNode } from "react";
import { AlertTriangle, Info, Loader2, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";

type Tone = "info" | "warn" | "danger" | "loading";

const TONE: Record<Tone, string> = {
  info: "border-[#cfdcf3] bg-accent-soft text-navy",
  warn: "border-[#efdcae] bg-warn-soft text-warn",
  danger: "border-[#efc7c3] bg-danger-soft text-danger",
  loading: "border-line-soft bg-page text-muted",
};

const ICON = { info: Info, warn: AlertTriangle, danger: XCircle, loading: Loader2 };

export function StatusNotice({
  tone,
  title,
  children,
  action,
  className,
  live = false,
}: {
  tone: Tone;
  title: ReactNode;
  children?: ReactNode;
  action?: ReactNode;
  className?: string;
  /** Announce changes to screen readers. */
  live?: boolean;
}) {
  const Icon = ICON[tone];
  return (
    <div
      role={tone === "danger" ? "alert" : live ? "status" : undefined}
      className={cn("flex gap-2.5 rounded-lg border px-3 py-2.5 text-sm", TONE[tone], className)}
    >
      <Icon aria-hidden className={cn("mt-0.5 size-4 shrink-0", tone === "loading" && "animate-spin")} />
      <div className="min-w-0 flex-1">
        <p className="font-medium">{title}</p>
        {children && <div className="mt-0.5 text-[13px] opacity-90">{children}</div>}
      </div>
      {action && <div className="shrink-0 self-center">{action}</div>}
    </div>
  );
}
