# voice-addon

A voice layer that plugs into any agent harness. You talk to it naturally, and it
interrupts, answers and hands real work to the harness behind it. The harness keeps
doing the work, while the add-on owns the conversation. `voice-addon` is a working name.

## Rules

### This project is open source (MIT)

Everything committed here is public. Write every file, test, fixture and commit
message as if a stranger will read it.

- No secrets in the repo: no API keys, tokens or passwords in code, tests, fixtures or
  history. Configuration comes from environment variables, and `.env` is gitignored.
- No private information: no names of people, customers or employers, no internal
  hostnames, IPs or URLs, and no machine paths like `/Users/...`. Use neutral
  placeholders in examples.
- Write code, comments, docs, commit messages and issues in English.
- Only take dependencies under licences compatible with MIT (MIT, BSD, Apache-2.0, ISC).
  GPL or AGPL code does not go into the core.
- Do not copy code from other projects without checking its licence and crediting it.
- No AI co-author lines: commit messages and pull requests get no `Co-Authored-By:`
  trailer for Claude or any other AI, and no "Generated with" footer.
- Keep commit messages simple and very short: a plain title such as
  `Add turn-taking`, and a body of a line or two only when the title is not
  enough. The same goes for pull request titles and descriptions.

### How we build

- **A program, not a library.** voice-addon is a standalone program, installed with pip
  and run next to the harness, for example `voice-addon --agent "gemini --acp"`. It
  owns the microphone, the speaker and the voice engine. Nobody imports it into their
  harness code.
- **Harnesses connect over ACP.** voice-addon is an
  [Agent Client Protocol](https://agentclientprotocol.com) client. Any ACP agent works
  without code from us: Gemini CLI natively, Claude Code and Codex through adapters.
  A harness without ACP adds it once. Our own small protocol is only the fallback if
  ACP does not fit. Do not write per-harness integrations.
- **Python first.** Other languages come later.
- **Keep the core provider-free.** The core never imports a provider SDK or a specific
  harness. Those live in adapters behind the two connector interfaces (see below).
- **Test all logic.** Write tests for every piece of logic and run them before calling
  anything done.
- `prototype/` is local only and gitignored. It holds the planning page and the browser
  demos. The decisions from it are recorded here.

## Development

- `uv sync` sets up `.venv`, `uv run pytest` runs the tests, `uv run ruff check .` lints.
- Layout: `src/voice_addon/` (package), `tests/`. `src/voice_addon/turn_taking.py` is the
  Python port of `prototype/turn-taking.js`.
- `src/voice_addon/harness.py` is the ACP harness connector (`AcpHarness`), tested against
  `tests/fake_agent.py`. `voice-addon --agent "<cmd>" --text` drives it by typing.
  Tried against a real agent: Codex through
  `npx -y @agentclientprotocol/codex-acp` (2.16.1). Claude Code's adapter is
  `@agentclientprotocol/claude-agent-acp`.

## Design (settled 2026-12-18)

**Turn-taking: are you done talking?** When the user goes quiet, two checks run: how
long the pause is, and whether the words sound finished. Sentences ending in "and",
"to", "um" and similar words do not sound finished.

| Words so far  | Pause                 | Result                             |
|---------------|-----------------------|------------------------------------|
| sound finished| ≥ 0.5 s               | end of turn                        |
| not finished  | ≥ 1.5 s               | say "mm-hm" once, keep listening   |
| any           | ≥ 3.0 s               | end of turn anyway                 |

Implemented in `src/voice_addon/turn_taking.py`, with tests.

**How it responds.** A small, fast voice model either answers by itself (a quick
question or small talk) or hands the work to the harness. When it hands work off, it
acknowledges at once ("Sure, on it."), then stays quiet until the task is done and
tells the result briefly. If the harness needs an answer from the user, it asks right
away. There are no progress updates for now.

**Interruptions: real or backchannel?** This applies when the user makes a sound while
the add-on is speaking.

- Noise, a cough, or the add-on's own echo is ignored.
- "yeah", "mm-hm" or "okay" is a backchannel: it keeps talking.
- A few real words (start with 3 or more) are a real interruption.
- Context counts: "yeah" right after it asked a question is an answer, not a backchannel.
- On a real interruption it stops within about 200 ms, drops the rest of its reply,
  and remembers only what the user actually heard.
- On a false alarm, where no words came, it resumes where it stopped.
- Start with simple rules such as a word count, and move to a model later.

**Voice or task?** After an interruption it decides what the user meant:

- a correction of what it is saying, which stays in the voice layer
- a change to a running task: `steer(id)`
- calling a task off: `cancel(id)`
- something new: `submit(task)`, and the old task keeps running

If the meaning or the task is unclear (for example, several tasks are running), **it
asks the user.**

**Memory.** The voice side remembers three things:

1. The conversation. Its own lines are cut to what was actually heard, and older
   parts are summarised.
2. A task board: id, short name, status (running, needs you, done, failed, called
   off) and a short result.
3. What is waiting to be said: an unanswered harness question, or a result not yet
   told.

The harness gets only what each task needs, never the whole call. Full results are
kept on the board, spoken briefly, and "tell me more" reads the rest. Nothing is kept
after the call ends, because the harness has its own memory.

### Connectors (drafted, not built)

- **Voice engine:** `connect`, `send_audio`, `start_user_turn`, `end_user_turn`,
  `cancel_reply`, `say(text)`, `deliver_result(id, result, when)`, `close`
- **Events from the voice engine:** user transcript, audio out, spoken transcript,
  delegate request, reply done
- **Harness:** `submit`, `steer`, `cancel`, `answer`, `tasks`
- **Events from the harness:** progress, question, result, failed
- **First voice engine: Gemini Live.**
  - Turn its own activity detection off, and drive `activityStart`/`activityEnd`
    from our turn-taking.
  - Turn on input and output transcription.
  - Declare one non-blocking tool, `delegate_to_harness`, and return results with
    `WHEN_IDLE`, `INTERRUPT` or `SILENT`.
  - Check the chosen model supports async tools. Google's docs say Gemini 3.1 Flash
    Live does not.
- Later: OpenAI (Realtime, GPT-Live), Claude with speech in and out, custom models.

### Harness connector on ACP (checked against the spec, 2026-12-18)

voice-addon starts the agent as a subprocess and speaks newline-delimited JSON-RPC
over stdio.

| Ours           | ACP                                                                 |
|----------------|---------------------------------------------------------------------|
| start          | `initialize`                                                        |
| `submit(task)` | `session/new`, then `session/prompt`. One session per task, and one agent process can hold several sessions. |
| `steer(id)`    | v1: `session/cancel`, then a new `session/prompt`. v2 (preview) allows `session/prompt` mid-turn, but whether the agent steers or queues is up to the agent. |
| `cancel(id)`   | `session/cancel` (a notification)                                   |
| progress       | `session/update` notifications. Kept quiet for now.                 |
| question       | `session/request_permission` (fixed options) or `elicitation/create` (a form, needs the client capability). Asked right away. |
| result         | the `session/prompt` response with its `stopReason`                 |

Official SDKs exist for Python, TypeScript, Rust, Java and Kotlin. Check the Python
SDK before building on it.

### Still open, decide along the way

Several tasks at once, audio (echo, headphones, push-to-talk fallback), latency
targets, language and voice, and how to measure that it feels natural.
