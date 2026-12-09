import { useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Loader2, SendHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";

const MAX_CHARS = 2000; // backend MAX_CONTENT_CHARS

/** Auto-grow the textarea up to 160 px, then scroll. */
function grow(el: HTMLTextAreaElement) {
  el.style.height = "";
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

interface Props {
  onSend: (text: string) => boolean;
  disabled: boolean;
  sending: boolean;
  placeholder: string;
  disabledReason?: string | null;
}

export function ChatInput({ onSend, disabled, sending, placeholder, disabledReason }: Props) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  const hintId = useId();
  const inputId = useId();

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (disabled || sending || !text.trim()) return;
    if (onSend(text)) {
      setText("");
      requestAnimationFrame(() => {
        if (ref.current) ref.current.style.height = "";
        ref.current?.focus();
      });
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const near = text.length > MAX_CHARS * 0.85;

  return (
    <form onSubmit={submit} className="space-y-1.5">
      <div className="flex items-end gap-2 sm:gap-3">
        <label htmlFor={inputId} className="sr-only">
          Your question, follow-up or answer
        </label>
        <textarea
          id={inputId}
          ref={ref}
          rows={1}
          value={text}
          maxLength={MAX_CHARS}
          disabled={disabled}
          aria-describedby={disabledReason || near ? hintId : undefined}
          placeholder={placeholder}
          onChange={(e) => {
            setText(e.target.value);
            grow(e.target);
          }}
          onKeyDown={onKeyDown}
          className="min-h-12 flex-1 resize-none rounded-lg border border-line bg-panel px-4 py-3 text-[15px] leading-snug text-ink placeholder:text-faint disabled:cursor-not-allowed disabled:bg-page"
        />
        <Button
          type="submit"
          size="lg"
          className="h-12 min-w-24 px-5 sm:min-w-32"
          disabled={disabled || sending || !text.trim()}
        >
          {sending ? <Loader2 className="animate-spin" aria-hidden /> : <SendHorizontal aria-hidden />}
          {sending ? "Sending" : "Send"}
        </Button>
      </div>
      {(disabledReason || near) && (
        <p id={hintId} className="flex flex-wrap justify-between gap-2 text-xs text-muted">
          <span>{disabledReason}</span>
          {near && (
            <span className={text.length >= MAX_CHARS ? "text-danger" : undefined}>
              {text.length} / {MAX_CHARS}
            </span>
          )}
        </p>
      )}
    </form>
  );
}
