import { cn } from "@/lib/utils";

/** Explicit marker for a value the backend did not report. Never replaced by a guess. */
export function Unavailable({ className, text = "unavailable" }: { className?: string; text?: string }) {
  return <span className={cn("text-sm italic text-faint", className)}>{text}</span>;
}
