import { isHelpRequest } from "@/hooks/useLearning";
import type { ChatEntry } from "@/types/chat";

/**
 * The student's attempts at BIKI's Challenge questions in one live session, oldest first, as
 * message ids: a student message in the Challenge chat that follows a Challenge reply waiting for
 * an attempt. A hint or answer request ("Can I have a hint, please?") is not an attempt.
 * These are the answers the evaluation panel judges (the same rule the live auto-evaluation uses).
 */
export function challengeAttempts(entries: ChatEntry[]): string[] {
  const ids: string[] = [];
  let lastTutor: ChatEntry | null = null;
  let pendingId = false; // the last id pushed has no reply yet
  for (const e of entries) {
    if (e.origin !== "live" || e.mode !== "challenge") continue;
    if (e.role === "tutor") {
      if (e.status === "out_of_scope" && pendingId) ids.pop(); // an off-topic message was no attempt
      pendingId = false;
      lastTutor = e;
      continue;
    }
    const waiting = lastTutor?.response?.awaiting_student_attempt ?? lastTutor?.awaitingAttempt ?? false;
    if (waiting && e.status === "complete" && !isHelpRequest(e.content)) {
      ids.push(e.key);
      pendingId = true;
    }
  }
  return ids;
}
