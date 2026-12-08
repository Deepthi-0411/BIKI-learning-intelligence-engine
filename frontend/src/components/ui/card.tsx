import type { ComponentProps, HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

export function Card({ className, ...props }: ComponentProps<"section">) {
  return (
    <section
      className={cn("rounded-2xl border border-line bg-panel p-4 sm:p-5 lg:p-6", className)}
      {...props}
    />
  );
}

/** Small uppercase field label, as in the reference ("STUDENT", "MODEL", ...). */
export function FieldLabel({ className, ...props }: HTMLAttributes<HTMLElement>) {
  return (
    <span
      className={cn("block text-[11px] font-semibold uppercase tracking-wide text-muted", className)}
      {...props}
    />
  );
}
