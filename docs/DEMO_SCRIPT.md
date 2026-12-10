# Demo video script (under 3 minutes)

Read the **Say** lines aloud. Type the **Type** lines exactly. They were rehearsed on 2026-12-09.

**Record each scene as a separate clip, then join them.** If one scene goes wrong, you redo only that scene. Cut out the waiting time (an answer takes 5 to 40 seconds).

## The scenes

### Scene 1 — Running on my computer (0:00–0:15)

**Show:** VS Code with the backend and frontend terminals running, then the app in the browser.

> **Say:** "This is BIKI, an AI physics tutor for CBSE Class 9. It is running on my own computer: the database, the backend and the web app. It answers from the real NCERT textbook, plus NASA and ISRO pages."

### Scene 2 — A conversation with follow-ups (0:15–0:55)

**Click:** student **STU_001** → **New session** → **Learn**

**Type**, one at a time:

1. `What is Newton's third law?`
2. `So how does that make a rocket move?`
3. `But there is no air in space, so what does it push against?`
4. `Give me an ISRO example`

> **Say:** "I ask a question, then follow up without repeating myself. BIKI knows that 'that' means the third law. Many students think a rocket pushes against air. BIKI corrects this using NASA. And here is a modern example from ISRO. Every answer shows its source."

### Scene 3 — How the answer was made (0:55–1:10)

**Click:** **Show diagnostics** under the third answer (the one with both NASA and NCERT). Scroll slowly down the right side.

> **Say:** "Diagnostics shows how BIKI made this answer: the model, the time taken, the tokens, and the exact passages it used, with the chapter and page. So anyone can check it."

### Scene 4 — Research mode (1:10–1:25)

**Click:** **Research**

**Type:** `How do seat belts relate to inertia?`

> **Say:** "Research mode answers a real-life question, links it back to the textbook, and clearly marks what is only BIKI's own inference."

### Scene 5 — Checking a student's answer (1:25–2:00)

**Click:** **New session** → **Challenge**

**Type**, one at a time. After each answer, scroll down the right side to **Student answer evaluation** and **Learning progress**.

1. The question: `Using inertia, explain why a standing passenger falls forward when a moving bus brakes suddenly.`
2. A wrong answer: `The braking force pushes the passenger forward.`
3. The right answer: `The bus slows down, but the passenger's body keeps moving forward at the same speed because of inertia.`

> **Say:** "In Challenge mode, BIKI never gives the answer away. I will answer wrongly on purpose. BIKI tells me what I misunderstood and teaches it another way. On the right, it marks my answer incorrect, using my own words as evidence. It also suspects a misconception: that motion needs a force. Now I correct myself, and the misconception is resolved."

### Scene 6 — Different students, different advice (2:00–2:25)

**Click:** student **STU_003** → scroll to **Learning progress** → **Show the evidence** under the misconception about motion needing a force. Then student **STU_004** → scroll to **Learning progress**.

> **Say:** "Student three made the same mistake twice, so the misconception is confirmed. BIKI recommends revisiting the concept, with the textbook page. Student four answered well, so for the same chapter BIKI suggests a harder question."

### Scene 7 — When things go wrong (2:25–2:52)

**Click:** student **STU_001** → **New session** → **Learn**

1. **Type:** `What is the capital of France?`
2. In the backend terminal, press **Ctrl+C**.
3. **Type:** `What is inertia?` — the app shows an error and a **Retry** button.
4. Start the backend again, wait for *Application startup complete*, then press **Retry**.

> **Say:** "This question is outside BIKI's sources, so it says so instead of guessing. Now I stop the server. My question is kept. I start the server again, press Retry, and BIKI answers, with no duplicate."

### Scene 8 — Close (2:52–3:00)

> **Say:** "That is BIKI: answers you can check, and honest when it does not know. Thank you."

## What the video must show

| Required | Scene |
|---|---|
| Actual local execution | 1, 7 |
| Multi-turn conversation | 2 |
| Source-backed academic answers (NCERT) | 2, 3 |
| Source-backed contemporary answers (NASA, ISRO) | 2 |
| Diagnostics | 3 |
| Student evaluation | 5 |
| Misconception detection | 5, 6 |
| Adaptive recommendations | 6 |
| Failure / uncertainty path | 7 |

## Before you record

1. **Choose the time.** The free backup Gemini model allows 20 requests a day. The limit resets at midnight US Pacific time (about 1:30 pm in India in winter). Record soon after that, and avoid long practice runs the same day.
2. **Hide private things.** Close every `.env` file in VS Code: the video must never show the Gemini key. Turn on Do not disturb.
3. **Start everything** from the project folder, each in its own terminal.

   ```powershell
   docker compose up -d
   ```

   ```powershell
   cd backend; uv run uvicorn app.main:app --port 8000
   ```

   ```powershell
   cd frontend; npm.cmd run dev
   ```

   If `frontend/.env.local` sets `BIKI_BACKEND_URL`, use that port for the backend instead of 8000.
4. **Open** http://localhost:5173 and check that it says *Tutor available 24/7*. Ask one question to check that Gemini answers.
5. **Set the browser zoom to 90%** so that both columns fit.

## Recording and joining the clips

- **Record:** Windows **Snipping Tool** → the video icon → **New** → select the screen → turn the microphone on → **Start**.
- **Join:** Microsoft **Clipchamp** → import the clips → drag them in order → cut the waiting → check the total is under 3:00 → **Export** at 1080p.

## If something goes wrong while recording

| Problem | What to do |
|---|---|
| "BIKI couldn't finish the answer" | Gemini is busy. Wait a minute and press **Retry**. You can keep this clip: it is a real failure path. |
| It keeps failing | Restart the backend (this clears BIKI's two-minute pause on a busy model), then press **Retry**. If it still fails, try later. |
| Scene 5 marks the wrong answer differently | Say what the screen shows. The marking is done by an AI model, so it can vary. |
| Scene 5 says the misconception is *Needs more evidence* | This can happen if you record the scene twice, because BIKI remembers the earlier take. Say "it now needs more evidence". |
