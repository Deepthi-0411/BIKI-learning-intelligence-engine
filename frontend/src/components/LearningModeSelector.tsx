import { useId } from "react";
import type { LearningMode } from "@/types/api";
import { cn } from "@/lib/utils";

const MODES: { value: LearningMode; label: string; help: string }[] = [
  {
    value: "learn",
    label: "Learn",
    help: "Curious why things move the way they do? Ask, then ask again: BIKI builds the idea with you until it clicks.",
  },
  {
    value: "challenge",
    label: "Challenge",
    help: "Think first, peek later. BIKI asks the questions, and hints nudge you until you crack it yourself.",
  },
  {
    value: "research",
    label: "Research",
    help: "Rockets, missions and experiments you can safely try, with what the sources say kept apart from guesses.",
  },
];

/**
 * Native radio group (the browser gives arrow-key selection and focus), styled as the reference's three
 * mode buttons.
 */
export function LearningModeSelector({
  value,
  onChange,
  disabled,
}: {
  value: LearningMode;
  onChange: (m: LearningMode) => void;
  disabled?: boolean;
}) {
  const name = useId();
  const helpId = useId();
  const help = MODES.find((m) => m.value === value)?.help;

  return (
    <fieldset aria-describedby={helpId} disabled={disabled} className="min-w-0">
      <legend className="sr-only">Learning mode</legend>
      <div className="grid grid-cols-3 gap-2 sm:gap-3">
        {MODES.map((m) => (
          <label key={m.value} className="block">
            <input
              type="radio"
              name={name}
              value={m.value}
              checked={m.value === value}
              onChange={() => onChange(m.value)}
              // Clicking the mode that is already selected also opens a new page (no change event).
              onClick={() => m.value === value && onChange(m.value)}
              className="peer sr-only"
            />
            <span
              className={cn(
                "flex h-11 cursor-pointer select-none items-center justify-center rounded-lg border text-[15px] font-medium transition-colors sm:text-base",
                "border-line bg-panel text-ink hover:bg-page",
                "peer-checked:border-navy peer-checked:bg-navy peer-checked:text-white",
                "peer-focus-visible:ring-2 peer-focus-visible:ring-accent peer-focus-visible:ring-offset-2",
                "peer-disabled:cursor-not-allowed peer-disabled:opacity-55",
              )}
            >
              {m.label}
            </span>
          </label>
        ))}
      </div>
      <p id={helpId} className="mt-1.5 text-xs text-muted">
        {help}
      </p>
    </fieldset>
  );
}
