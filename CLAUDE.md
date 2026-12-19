# voice-addon

A voice layer that plugs into any agent harness. You talk to it naturally, and it
interrupts, answers and hands real work to the harness behind it. The harness keeps
doing the work, while the add-on owns the conversation. `voice-addon` is a working name.

## Rules

### This project is open source (MIT)

Everything committed here is public. Write every file, test, fixture and commit
message as if a stranger will read it.

- No secrets in the repo: no API keys, tokens or passwords in code, tests, fixtures or
  history. Keys are passed in code (the SDK's `api_key`) or come from the environment;
  nothing reads a `.env` file, and `.env` stays gitignored.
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

- **An SDK, with a program on top** (changed 2026-12-19). A harness puts a voice on its
  agent in a few lines: `VoiceAddon(agent_command, provider=Gemini(api_key=...)).run()`
  (`addon.py`), passing the key however it keeps its keys. The `voice-addon` command
  is a thin wrapper around it that reads the key from the environment. The
  provider's key variables are taken out of the agent's environment unless
  `share_key_with_agent` (`--share-key`). Either way it owns the microphone, the
  speaker and the voice engine, and talks to the agent over ACP.
- **Universal on both sides: this is the main point of the project.** Any ACP agent
  behind it, any voice provider in front. `pip install voice-addon` installs the core
  only (ACP, audio, echo cancellation), never a provider; a provider is an extra
  (`voice-addon[gemini]`) or a package of its own. No provider name, key variable or
  default model goes into the SDK, the command or the core; they live in the
  provider's adapter. Decided 2026-12-19, after 0.1.1 had made Gemini a dependency
  and was stopped before release.
- **Harnesses connect over ACP.** voice-addon is an
  [Agent Client Protocol](https://agentclientprotocol.com) client. Any ACP agent works
  without code from us: Gemini CLI natively, Claude Code and Codex through adapters.
  A harness without ACP adds it once. Our own small protocol is only the fallback if
  ACP does not fit. Do not write per-harness integrations.
- **Python first.** Other languages come later.
- **Keep the core provider-free.** The core never imports a provider SDK or a specific
  harness (`test_the_core_imports_no_provider_sdk` checks it). Those live in adapters
  behind the connector interfaces (see below).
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
  `npx -y @agentclientprotocol/codex-acp` (2.16.1), and Claude Code through
  `npx -y @agentclientprotocol/claude-agent-acp` (2026-12-19: starts in about 9 s,
  answers, uses tools), and Gemini CLI through `npx -y @google/gemini-cli --acp`
  (0.74.1, 2026-12-19). Gemini CLI logs in as its own settings say; a personal
  Google login now fails at `session/new` ("no longer supported for Gemini Code Assist
  for individuals"), so the harness can pick the login over ACP `authenticate`
  (`auth_method`, SDK `agent_auth`, `--agent-auth gemini-api-key`, with `--share-key`).
  Gemini CLI then saves that choice in `~/.gemini/settings.json`. Its first start
  after a download took over 2 minutes; later ones about 2 s. Claude Code's adapter
  writes diagnostic lines to stderr, so in a call
  the agent's stderr goes to `~/.cache/voice-addon/agent.log` (`agent_log`,
  `--agent-log`; `-` keeps it in the terminal, `none` drops it), new for each call,
  0600 in a 0700 folder, symlinks refused (it may hold file contents). If the agent
  does not start, the error names the file.
- `src/voice_addon/addon.py` is the SDK (`VoiceAddon`): it builds the engine,
  transcriber, echo canceller, devices and harness, and runs the call. `cli.py` only
  parses options and calls it (plus the `--text` loop). Tested with fakes in
  `tests/test_addon.py`.
- `src/voice_addon/conversation.py` is the voice loop, tested with a fake engine,
  speaker and clock in `tests/test_conversation.py`. Audio and echo
  cancellation are in the core since 0.2.0 (2026-12-19); the old `audio` and `aec`
  extras stay, empty, so older install lines work. Gemini is the `gemini` extra.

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
acknowledges at once in a few words that name the action ("Okay, I'll run the
tests."), tells what the agent is doing while it works (see Long tasks below), and
tells the result briefly. If the harness needs an answer from the user, it asks right
away.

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

### Connectors (built 2026-12-18)

- **Voice provider** (`voice.py`, `Provider`; built 2026-12-19): one object per
  provider with `name`, `key_variables`, `voice_id` and `engine()`, optionally
  `transcriber()`, `backchannel(engine)` and a static `available()`. Its constructor
  takes keyword options only (`api_key`, `model`, `voice`, `language`,
  `transcriber`). `providers.py` finds providers by name through the
  `voice_addon.providers` entry point group; Gemini registers there too, so a
  provider from another package is found the same way. No name given: the only
  installed one; none or several: a clear error. `--provider`, `--list-providers`.
  Tested with a provider that is not Gemini (`tests/test_addon.py`).
- **Second provider: OpenAI** (`openai_realtime.py`, class `OpenAI`, extra `openai`,
  `OPENAI_API_KEY`; built 2026-12-19 from the docs at developers.openai.com, read that
  day). Realtime API over WebSocket with the `openai` SDK (`client.realtime.connect`),
  default model `gpt-realtime-2.1`, voice `marin`. Server turn detection off
  (`turn_detection: null`): `end_user_turn` commits the buffer and sends
  `response.create`; one response at a time, a later request waits for
  `response.done`. Audio is PCM 24 kHz only, so the mic stays at 16 kHz (echo
  cancellation works there) and `audio_io.Resampler` converts. Tool calls are answered
  at once with `function_call_output` (docs show no async tools for Realtime; ours
  return straight away anyway). Its server keeps the whole reply after a barge-in, so
  the core got an optional engine hook, `reply_heard(ms)`: the conversation tells
  the engine how much was played, and the engine sends `response.cancel` and
  `conversation.item.truncate`. Live words: a separate transcription session
  (`intent=transcription`, no turn detection), committed by our own VAD after 0.6 s
  of quiet. A session lasts at most 60 minutes and cannot be resumed.
  Tried live 2026-12-19, recorded speech, against Gemini on the same recording:
  - First sound of a plain answer 1.05 s after the commit (0.86 s with
    `reasoning="low"`, 0.73 s with `gpt-realtime-2.1-mini`).
  - Live words stream without a commit, but the last word or two only come after
    one, so the commit on quiet is needed. `gpt-realtime-whisper` is about 0.4 s
    ahead of `gpt-live-transcribe` with the same text, so it is the default;
    `delay: "minimal"` put a full stop mid-sentence ("readme. And"), which makes a
    turn sound finished too early, so the delay stays at its default.
  - A task: the turn ended 0.83 s after the speech (Gemini 0.81 s).
  - A barge-in with "Stop." 3 s into a story: cut after 3.2 s heard, the reply
    trimmed, the next answer right. What the user hears is the same with both
    providers: playback pauses 0.37 s after they start talking (200 ms of speech).
    Only the decision (drop the reply, or resume after "yeah") waits for words, and
    OpenAI's come about 0.4 s after Gemini's. First word after the speech began, same
    recording: "Stop." Gemini 1.1 s, `gpt-live-transcribe` 1.4 s,
    `gpt-realtime-whisper` 1.5 s; "I want you to..." 0.64, 1.1 and 1.0 s.
    Committing sooner (100 or 250 ms of quiet instead of 600) does not bring the
    first word sooner, and it puts full stops mid-sentence ("look at the road
    readme."), so it stays at 600 ms. The one lever is a transcriber from another
    provider (OpenAI voice, Gemini words); decided 2026-12-19 to leave it.
  - The SDK path with Claude Code and echo cancellation answered; the "mm-hm" in
    `marin` came out at 0.36 s.
  Two fixes came from it. The model talked before a tool call and again after its
  result ("Okay, I'll get that started and hand it off to the harness", then "Sure,
  on it"), so the shared instructions now say to call the tool first and to never
  mention the harness or tools. And a cancelled reply must still send `reply_done`,
  or the next reply is added to it in memory. The engine sends the user's words
  once per turn (from `...transcription.completed`), as Gemini does.
  The "mm-hm" maker is generic now (`backchannel.py`, `ask_for_backchannel`), and the
  `error` engine event is logged.
- OpenAI also has **GPT-Live** (`gpt-live-1.2`, `v1/live/sessions`): full duplex,
  the server does turn-taking and barge-in itself, and work can be delegated to a
  client backend. It does not fit the current contract, where our core owns turns;
  supporting it means a mode in which the provider owns the conversation. Later.
- **A voice made of parts** (`cascade.py`, `Cascade`; built 2026-12-19): speech to
  text, a fast text model and text to speech, each an adapter of its own
  (`voice.SpeechToText`, `voice.ChatModel`, `voice.TextToSpeech`), so they can come
  from three companies. Both kinds of voice stay supported: one speech-to-speech
  model, or parts. `Cascade(stt=..., chat=..., tts=..., language=...)` is a provider
  like any other. Its speech-to-text stream is the call's live transcriber; the
  engine (`CascadeEngine`, `takes_turn_text`) gets the turn's words from the
  conversation at the end of the turn, then closes its own transcriber's stretch with its
  optional `finish()` and answers the final words if they hold the turn's start. The engine keeps the conversation as text (each tool result right
  after its call; one not there yet reads `{"status": "pending"}`), asks the text
  model once per turn, note or spoken result (silent results ask nothing), and
  streams its text into speech as it comes. One answer at a time. A barge-in cancels
  the answer and the speech stream; `reply_heard(ms)` trims the latest answer even
  when it is already made, because speech is made faster than it is played. The
  "mm-hm" is said by the TTS. The voice speaks the language the transcriber last
  heard, else `language`, else English. `Cascade.engine()` makes each call's
  transcriber with its engine (`own_transcriber`, which `VoiceAddon` uses instead of
  `provider.transcriber()`), so two calls on one `Cascade` never read each other's
  words (found by a security review, 2026-12-19).
  - Soniox (`soniox.py`, extra `soniox` = `websockets`, `SONIOX_API_KEY`; docs read
    2026-12-19): `SonioxSTT` (`stt-rt-v6`, endpoint detection off, language
    identification on, `language` as a hint, `context`, `region` eu/jp/in) and
    `SonioxTTS` (`tts-rt-v2`, voice `Adrian`, 24 kHz, one connection per call and a
    stream per answer, cancel on barge-in). The transcriber sends a keepalive after
    15 s without audio (Soniox closes at 20 s, our silence comes every 30 s), opens a
    new stream when one drops (a new stretch; gives up after 3 in a row without
    words) and never retries a refused key. A key works only in its project's region.
  - Text models: `gemini.GeminiChat` (`gemini-3.5-flash-lite`, thinking `minimal`,
    our own tool call ids, thought signatures sent back) and `openai_chat.OpenAIChat`
    (Chat Completions, `gpt-5.4-mini`, `reasoning_effort` `none`, `base_url` for any
    compatible server). Tried with real keys 2026-12-19, our instructions and tools:
    Gemini called `start_task` 0.40 s after the request and said "Sure, on it." 0.43 s
    after the result (a plain answer 1.4 s, the first request of the connection);
    OpenAI 1.1 to 1.4 s, and wrote a long task request in English for a Slovenian
    question. So Gemini Flash Lite is the one to start with.
  - Tried live 2026-12-19, Soniox STT + Gemini Flash Lite + Soniox TTS through
    `VoiceAddon` with `RemoteAudio`, Slovenian speech made by Soniox TTS as the
    microphone, the fake ACP agent behind it. Soniox TTS: first audio 0.46 to 0.60 s
    after the first text. Soniox STT: language `sl` heard; the guess lags about
    0.5 s, and the final words came 0.15 s after `finalize`. The first run heard
    "Koliko je 2 plus" and answered "Koliko je dva plus koliko?": the turn ends
    while the last word is still a guess. So the engine now waits for the final
    words (`finish()`, at most 0.8 s) before it asks the text model, and the turn
    read "Živjo, koliko je 2 plus 2?". First voice about 1.1 s after the turn ended
    (1.8 s after the speech; Gemini Live about 0.8 s after the turn). A task: tool
    called 1.4 s after the turn, "Točno tako, na tem že delam." then the result. The
    call's output, transcribed again by Soniox, was clear. A barge-in with "Stop,
    dovolj." over a story paused it, kept the heard part, and the next question
    ("Kakšno je glavno mesto Francije?") was answered "Pariz".
  - Not yet: Soniox agent text input (`agent_text`, so the transcriber knows what
    the assistant says and tells it from the user), which must be timed to playback;
    CLI options for the parts; Soniox Omnio as a third speech-to-speech provider (its
    server owns the conversation, like GPT-Live).
- **Voice engine** (`voice.py`, `VoiceEngine`): `connect`, `send_audio`,
  `start_user_turn` (also cuts off a reply), `end_user_turn`, `say(text)`,
  `deliver_result(call, result, when)`, `close`. Events: `audio`, `user_transcript`,
  `reply_transcript`, `tool_call`, `interrupted`, `reply_done`, `closed`.
- **Harness** (`harness.py`, `AcpHarness`): `submit`, `steer`, `cancel`,
  `answer(question_id, reply)`, `questions`, `tasks`. Events: progress, question,
  result, failed.
- **On a server** (built 2026-12-19, for a harness that serves users elsewhere):
  `VoiceAddon(agent, audio=RemoteAudio(send, control))` (`remote.py`). The far end's
  microphone comes in through `audio.mic(pcm)`; the voice goes out through `send`,
  paced by the clock with `lead_ms` (200) ahead of what is played, so `played` (what
  the user heard) is known without the far end reporting it. `control` gets
  `pause`, `resume` and `clear`. No echo cancellation here: the far end does it
  (`echo_cancelled`, default true, keeps the 1.5 barge-in boost). The agent may be an
  ACP agent object instead of a command: `AcpHarness(agent=...)` joins it over an
  in-memory message transport (`_Pipe`, our own, since the SDK's is private), still
  plain ACP, so no per-harness code.
- **The loop** (`conversation.py`, `Conversation`) joins them, provider-free. The voice
  model gets seven tools: `start_task`, `change_task`, `cancel_task`, `answer_question`,
  `list_tasks`, `task_details`, `end_call`. Results and questions wait in a queue and
  are said when the line is quiet, questions first.
- **Long tasks** (changed 2026-12-19 after `docs/natural-voice.md`): the loop keeps
  each task's steps (the agent's tool call titles). The user hears what it is doing
  after 10 s without news (`progress_first_ms`), then only when the agent moved to a
  new step, after growing waits of 15, 20, then 30 s (`progress_backoff_ms`), or after
  45 s on the same step (`progress_same_step_ms`); at most 5 notes a task
  (`progress_max`), only after 2 s without the user's voice (`progress_quiet_ms`).
  Once a task has run 30 s, one note also says the user can talk meanwhile or stop it
  (`progress_offer_after_ms`). Each note asks for new words and no guessing of the
  outcome. Fillers like "hmm" are not used for this: they promise an answer within
  seconds. Steps are agent text, so they go in the `<task-output-…>` tag like a
  result; news about the task drops a waiting progress note. `list_tasks` gives
  `latest_step` for running tasks. Each new step is logged as "(task N: step)".
  Steps come from `ToolCallStart` and from `ToolCallProgress` that carries a title:
  Claude Code starts every shell step as "Terminal" and sends the command as the new
  title, so without the update every note said "still in the terminal".
- **First live call with a real agent** (2026-12-20, the maintainer on the mic, OpenAI
  voice, Claude Code in this repo), and what it changed:
  - The task's acknowledgement came 4.2 s after the speech: Claude Code takes about
    1.9 s to open a session, and `submit` waited for it. `AcpHarness` now opens the
    next session ahead (`_spare`, begun after `initialize` and after each task; if it
    failed, a new one is opened then). Replayed: 2.2 to 2.3 s.
  - The voice answered "how does the voice decide I'm done talking" from its own
    knowledge, then sent a general research question as the task. The CLI gave it no
    context, so `VoiceAddon` now tells it, when the caller gives none, the agent's ACP
    name and, for an agent run as a program, the folder it works in
    (`addon.agent_context`); the instructions say a question about the user's own
    project, code or files is work even when it sounds general, and `start_task` asks
    to keep what the user pointed at. Replayed: the task named the voice-addon project.
  - A progress note came right after the voice asked "Do you want to end anyway?".
    Progress now also waits 2 s after the assistant was heard, and not at all after a
    reply that ends with a question until the user has spoken.
  - "Stop the task and turn off this chat" still got "end anyway?": `end_call`'s
    answer now says to call again with `confirm` if the user already said to stop.
  - A tool call from a reply that was dropped (or cut) while the user still talked
    ran, and was refused with "the user has not asked"; tool calls that arrive while
    the user is talking are now declined silently instead.
- **Ending the call by voice** (`end_call`): the program says goodbye and exits (code
  0). It needs the user's own words like the task tools. If tasks are still running,
  the first call only says so; the model asks, and once the user agrees it calls
  again with `confirm`. The call closes when the goodbye's audio has played, or after
  2.5 s without one, or after 10 s at most.
- **Permission answers come from the user's own words**, the transcript of the first
  turn after the question was put to them, never from text the voice model writes.
  Only one question is out with the user at a time, and one thing the user says
  answers one question, once.
- **Agent text is data.** Results and questions from the harness go to the voice model
  inside a `<task-output-…>` tag with a random name, with brackets and tags removed. `start_task`, `change_task`,
  `cancel_task` and `end_call` only run when the user spoke after the last note, so a result
  cannot start work by itself. `task_details` and `list_tasks` count as notes too.
- **Interruptions, first version:** speech of 200 ms while it talks pauses playback,
  600 ms is a real interruption (a stand-in for "3 or more words"), anything shorter
  resumes. The user must be twice as loud as usual while it talks (1.5 times with echo
  cancellation), so its own echo is not taken for the user.
- **Echo cancellation** (`echo.py`, `--echo-cancel auto|on|off`): the
  WebRTC audio processing module from `livekit` (Apache-2.0; it brings numpy and
  protobuf). The speaker hands it every block it plays, the mic
  runs every block through it on the audio thread, with a lock between them; the delay
  hint is both device latencies plus one block, and it finds the exact delay itself.
  Checked 2026-12-19 on a simulated room echo (70 ms, two reflections): the echo fell
  by about 40 dB; with the assistant talking over the user, the live transcriber heard
  the assistant without it and only "Hi there, what is 2 + 2?" with it. Tried on real
  speakers the same day: it works, no self-interruptions.
- The "mm-hm" is said in the voice model's own voice: on first use a short Live session
  of its own asks for one (`make_backchannel`), checks that the transcript is only a
  listening sound and that it lasts 0.2 to 1.5 s, trims and lowers it (`soften`, peak
  6000) and keeps it in `~/.cache/voice-addon/` per model and voice. If anything
  fails, a hum made in code is used. Checked 2026-12-19: 1.7 s the first time.
- **First voice provider: Gemini** (`gemini.py`, class `Gemini`, extra `gemini`). Default model
  `gemini-4-live` (GA, async tools; `gemini-live-1` is not open to every key). Its own activity detection is off, our
  turn-taking sends `activity_start`/`activity_end`. Input and output transcription
  on. Tools are `NON_BLOCKING`; results go back with `SILENT` or `WHEN_IDLE`. Notes
  go in with `send_client_content`. Docs checked 2026-12-18; the
  docs now live under aistudio.google.com/docs/live-api.
- Audio (`audio_io.py`): sounddevice, 16 kHz in, 24 kHz out, 20 ms
  frames. VAD (`vad.py`): energy with an adaptive floor, no dependencies.
- Tried with a real key on 2026-12-18, a recorded question instead of the microphone:
  Gemini heard it and answered. The Live API needs `api_version="v1beta"`.
- **Long calls** (`GeminiLive`): context window compression lifts the 15-minute limit
  of an audio session, and session resumption carries it over the end of a connection
  (about 10 minutes). On `go_away` the engine moves to a new connection with the
  latest handle, between replies (or 1 s before the deadline); a dropped connection
  with a handle does the same. Checked live 2026-12-19: the server refuses to resume
  a session that is still connected ("already connected to an existing client"), so
  the old connection is closed first; audio in that gap is dropped, notes and tool
  results wait, and an open user turn is started again. The model kept what it was
  told before the switch. The transcriber simply opens a new connection.
- **Gemini sends the input transcript only after `activity_end`**, so turn-taking gets
  its words from a **live transcriber** beside it (`Transcriber` in `voice.py`,
  `GeminiTranscriber` with `gemini-transcribe-live-1`, on by default, `--transcriber
  none` turns it off). Measured 2026-12-18: it sends the whole text so far about every
  250 ms, 0.3 to 0.5 s behind the voice. A short question now ends about 0.9 s after
  the voice stops, against 1.6 s on the no-words rule.
  - Words only count as finished when the transcript was updated at least 250 ms after
    the pause began (`TurnConfig.fresh_ms`), because a stale one can look finished.
  - The transcriber does not split at our turns; its text keeps growing. On every new
    turn or barge-in the words it already had are cut off (`_after`, which allows
    "read me" and "README" to match).
  - Over the assistant, words decide (`interruption()` in `turn_taking.py`): a stop word
    ("stop", "wait", "no"…) or 3 or more words that are not all backchannel interrupt;
    "yeah", "mm-hm" and the like let it go on. After a short sound it waits 700 ms for
    the words, then resumes. Without a transcriber the 600 ms rule stays.
  - If the transcriber dies, turns fall back to pauses alone.
  - The transcriber drops a trailing "and" before a pause ("look at the readme, and
    …" came out as "look at the readme."), so such a pause can end the turn. So a
    **quick continuation is the same thought**: speech within 2 s of the turn's end
    (`continue_window_ms`) cuts the fresh reply at once, and work tools (`start_task`,
    `change_task`, `cancel_task`, `end_call`) wait 0.6 s after a turn (`hold_work_ms`,
    1.5 s until 2026-12-19); if the user goes on meanwhile, they are declined and the
    model hears the whole thought. The hold is a trade: it delays the acknowledgement
    of every task by that much; a pause longer than that still starts the first half
    on its own.
  - **Early replies** (2026-12-19): after 100 ms of pause past the VAD's 180 ms
    hangover, if the words do not sound unfinished, the turn is ended at the engine
    already (`early_reply_ms`, `early_end` from `TurnTaker`). Everything the engine
    sends about its reply is held back until the turn is surely over, then played. If
    the user goes on first, the reply is dropped unheard (`reply_heard(0)` where the
    engine has it, then `start_user_turn`), its tool calls are declined silently, and
    the mic audio of the pause is sent after all. A turn that began by cutting the
    assistant off gets no early reply: Gemini ignores an `activity_start` that comes
    while it still stops the old reply, so it answered "Stop." and never heard the
    rest. Measured live from the end of speech to the first sound: plain answers
    0.9 to 1.4 s with both providers (OpenAI was about 1.85 s before), a new task
    about 1.9 to 2.0 s (2.8 to 3.2 s before). Every answer logs "(answered N s after
    you stopped)", and the call ends with a summary line (`Conversation.summary()`:
    median and p90 of that gap, early replies dropped, words per reply, repeated
    openings).
- Later: GPT-Live, Soniox Omnio, Claude with speech in and out, custom models.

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

### Releases

0.1.0 is on PyPI since 2026-12-19. It still had Gemini settings on `VoiceAddon`
(`api_key`, `model`) and Gemini as an extra; 0.2.0 moves them into the provider. 0.4.0
adds `RemoteAudio` and `AcpHarness(agent=...)`, for running on a server. 0.5.1 (2026-12-20)
holds the fixes from the first live calls with Claude Code: early replies even when
the words lag, a session opened ahead, the agent's name and folder for the voice,
step titles from tool call updates. Never
publish without the maintainer's go-ahead. A release is published
by a GitHub release: `publish.yml` builds, tests and uploads it through trusted
publishing (the `pypi` environment; no token). Still to do: a demo recording for the
README. CI
(`ci.yml`: ruff and tests on Python 3.11 to 3.13 on Ubuntu, and 3.12 on macOS) is in
since 2026-12-19. The repo is public since 2026-12-19 (history checked first: no keys,
no `.env`, no private paths or names). 

### Still open, decide along the way

Several tasks at once, a push-to-talk fallback, latency targets, language and voice,
and how to measure that it feels natural.
Research on sounding human (gaps, backchannels, the wait during a task, how to
measure it) and the changes it suggests, by expected gain: `docs/natural-voice.md`
(2026-12-19).
