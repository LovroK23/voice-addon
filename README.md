# voice-addon

A natural voice for any agent harness.

voice-addon runs next to your coding agent and lets you talk to it like to a person.
It knows when you are done talking, lets you cut in, answers small things itself and
hands real work to your agent. When the agent finishes or needs your permission, it
tells you. It talks to agents over the
[Agent Client Protocol](https://agentclientprotocol.com) (ACP), so any ACP agent
works without extra code.

**Status:** early, but usable every day. Tested with Codex, Claude Code and Gemini CLI.
The voice comes from a provider you pick: Gemini or OpenAI. Adding another is one
small adapter (see [Voice providers](#voice-providers)).

## What it does

- **Turn-taking.** A live transcript tells it whether you sound finished. "Look at the
  readme" ends your turn quickly; "look at the readme and" waits for the rest. If you
  go on right after a pause, it takes it as the same thought.
- **Interruptions.** Say "stop", "wait" or a real question while it talks, and it stops
  and listens. "Yeah", "mm-hm" or a cough do not stop it.
- **Work goes to your agent.** Ask for anything that needs real work and it starts a
  task, says in a few words what it is doing, tells you what the agent is up to while
  it works, and stays free to talk. You can change
  or call off a task by voice, and ask how it is going.
- **It speaks up when there is news:** a result, a failure, a new step of a long task,
  or a question from the agent.
- **Permissions stay yours.** When the agent asks for permission, the answer is taken
  from your own words, not from what the voice model says.
- **Speakers work.** Echo cancellation takes the assistant's voice out of the
  microphone. Without it, use headphones.
- **Long calls.** A call goes on past the limits of one connection.
- Say "turn off this chat" to end.

## Quick start

You need Python 3.11 or newer, a microphone, and a key for a voice provider. With
Gemini, the key comes from [Google AI Studio](https://aistudio.google.com/apikey).

```sh
pip install "voice-addon[gemini]"
export GEMINI_API_KEY=...
voice-addon --agent "npx -y @agentclientprotocol/codex-acp" --cwd path/to/your/project
```

`pip install voice-addon` alone gives the core (ACP, microphone and speaker, echo
cancellation) without a voice provider; the extra in brackets adds one. For OpenAI:
`pip install "voice-addon[openai]"` and `export OPENAI_API_KEY=...`. With more than one
installed, pick with `--provider gemini` or `--provider openai`.

`--agent` is the command that starts any ACP agent, for example:

| Agent | `--agent` |
|---|---|
| Codex | `npx -y @agentclientprotocol/codex-acp` |
| Claude Code | `npx -y @agentclientprotocol/claude-agent-acp` |
| Gemini CLI | `npx -y @google/gemini-cli --acp`, with `--agent-auth gemini-api-key --share-key` |

Gemini CLI logs in however its own settings say. A personal Google login no longer
works there, so `--agent-auth gemini-api-key` picks the API key, and `--share-key`
lets it see `GEMINI_API_KEY`. Gemini CLI remembers that choice in its settings.

To type instead of talking, add `--text`.

## In your own harness

voice-addon is also a Python SDK. Give it the command that starts your agent and a
voice provider with its key, however your harness keeps its keys:

```python
from voice_addon import VoiceAddon
from voice_addon.gemini import Gemini

addon = VoiceAddon(
    "npx -y @agentclientprotocol/codex-acp",
    provider=Gemini(api_key=my_settings.gemini_key),
    cwd="path/to/project",
)
addon.run()  # until the user says "turn off this chat"; addon.stop() ends it too
```

In async code, `await addon.run_async()`. The provider's own options (`model`,
`voice`, `language`, `transcriber`) go to the provider; without `api_key`, Gemini
reads `GEMINI_API_KEY`. `provider` may also be a name (`provider="gemini"`), and
without it the only installed provider is used.

The key is for the voice only: the provider's key variables are taken out of the
agent's environment. For an agent that uses the same key itself, pass
`share_key_with_agent=True` (`--share-key` on the command line). The other arguments
match the options below (`echo_cancel`, `input_device`, `output_device`, `agent_log`,
`agent_auth`), and `on_log` gets every line of what is going on.

### On a server

When the user is not at this machine (a browser, a phone line), give voice-addon the
audio with `RemoteAudio`, and the agent as an ACP agent object in the same process if
you have one:

```python
from voice_addon import RemoteAudio, VoiceAddon

audio = RemoteAudio(send=ws.send_bytes, control=ws.send_text)
addon = VoiceAddon(MyAcpAgent(), provider=Gemini(api_key=key), audio=audio)
call = asyncio.create_task(addon.run_async())
async for pcm in ws.iter_bytes():  # the user's microphone, 16-bit mono at 16 kHz
    audio.mic(pcm)
addon.stop()  # the user hung up
```

`send` gets the voice in 20 ms pieces (16-bit mono, 24 kHz by default, `out_rate`),
sent only `lead_ms` (200) ahead of what is being played, so the user hears an
interruption cut it off at once. `control` gets `"pause"`, `"resume"` and `"clear"`
for the audio the far end holds. Both may be async. The far end cancels its own echo,
as a browser does with `getUserMedia({audio: {echoCancellation: true}})`; say
`echo_cancelled=False` if it does not.

`context` tells the voice about the agent it speaks for (its name, what it can do,
the language to speak), so it does not promise work the agent cannot do. It goes
into the voice model's instructions after the rules.

The agent object is any `acp.Agent` from the ACP Python SDK. It is reached over an
in-memory connection, so it needs no subprocess, and it works like one started by
command: a session per task, `session/update` for progress and
`session/request_permission` for questions.

## Options

| Option | What it does |
|---|---|
| `--cwd` | the folder the agent works in (default: the current folder) |
| `--provider` | the voice provider (default: the only one installed); `--list-providers` lists them |
| `--model` | voice model (default: the provider's, for Gemini `gemini-4-live`) |
| `--voice`, `--language` | voice name and language code (for example `en-US`) |
| `--transcriber` | live transcription model for turn-taking (default: the provider's, for Gemini `gemini-transcribe-live-1`; `none` turns it off) |
| `--echo-cancel auto\|on\|off` | echo cancellation (default: on when it is available) |
| `--input-device`, `--output-device` | microphone and speaker, by name or number; `--list-devices` lists them |
| `--agent-log` | file for the agent's own messages (default: `~/.cache/voice-addon/agent.log`; `-` shows them in the terminal, `none` drops them) |
| `--agent-auth` | the login method the agent should use, by the id it offers over ACP |
| `--share-key` | let the agent see the voice provider's key too |
| `--text` | type instead of talking |

## Voice providers

| Provider | Install | Key |
|---|---|---|
| Gemini (Gemini Live, live transcription) | `pip install "voice-addon[gemini]"` | `GEMINI_API_KEY` |
| OpenAI (Realtime API, `gpt-realtime-2.1`, live transcription) | `pip install "voice-addon[openai]"` | `OPENAI_API_KEY` |

With OpenAI, one call lasts at most 60 minutes: the Realtime API cannot resume a
session.

### A voice made of parts

Instead of one speech-to-speech model, a voice can be put together from speech to
text, a fast text model and text to speech, each from any company:

```python
from voice_addon import Cascade, VoiceAddon
from voice_addon.gemini import GeminiChat
from voice_addon.soniox import SonioxSTT, SonioxTTS

voice = Cascade(
    stt=SonioxSTT(api_key=soniox_key, language="sl-SI"),
    chat=GeminiChat(api_key=gemini_key),
    tts=SonioxTTS(api_key=soniox_key, voice="Adrian"),
    language="sl-SI",
)
VoiceAddon(agent, provider=voice).run()
```

| Part | Adapter | Install | Key |
|---|---|---|---|
| Speech to text | `soniox.SonioxSTT` (`stt-rt-v6`) | `pip install "voice-addon[soniox]"` | `SONIOX_API_KEY` |
| Text model | `gemini.GeminiChat` (`gemini-3.5-flash-lite`) | `pip install "voice-addon[gemini]"` | `GEMINI_API_KEY` |
| Text model | `openai_chat.OpenAIChat` (`gpt-5.4-mini`) | `pip install "voice-addon[openai]"` | `OPENAI_API_KEY` |
| Text to speech | `soniox.SonioxTTS` (`tts-rt-v2`) | `pip install "voice-addon[soniox]"` | `SONIOX_API_KEY` |

Turn-taking, interruptions and tasks work as with any provider: the speech-to-text
stream is the live transcriber, and the text model gets the same tools. The answer is
spoken while the text model still writes it, and after a barge-in only the part the
user heard is kept. The voice answers in the language the transcriber hears, or in
`language` until it has heard one. A part is a small class (`voice.SpeechToText`,
`voice.ChatModel`, `voice.TextToSpeech`), so another company's is easy to add.

The core only knows a small contract, and each provider is an adapter that turns its
own API into it. Turn-taking, interruptions, tasks, permissions and memory stay the
same whichever provider speaks. To add a provider:

1. Write a **voice engine** (`voice_addon.VoiceEngine`): connect with instructions and
   tools, take microphone audio, start and end the user's turn, speak a note, answer
   a tool call. It reports what happens as events: `audio`, `user_transcript`,
   `reply_transcript`, `tool_call`, `interrupted`, `reply_done`, `closed`.
2. Optionally a **transcriber** (`voice_addon.Transcriber`) with live words while the
   user talks. Without one, turns end on pauses alone.
3. Wrap them in a **provider** class (`voice_addon.Provider`): its `name`, the
   environment variables that hold its key, `engine()`, and optionally
   `transcriber()` and `backchannel()` (the "mm-hm" in its own voice).
4. Register it in your package's `pyproject.toml`:

   ```toml
   [project.entry-points."voice_addon.providers"]
   myvoice = "my_package.voice:MyVoice"
   ```

   It then works as `--provider myvoice`, or `VoiceAddon(agent, provider=MyVoice(...))`.

`src/voice_addon/gemini.py` and `src/voice_addon/openai_realtime.py` are the examples
to follow, and `tests/test_addon.py` runs the whole call with a made-up provider. An
engine whose server keeps the whole reply after a barge-in (OpenAI does) also offers
`reply_heard(ms)`, so it can trim the reply to what the user heard. If the API takes
another sample rate than the microphone's 16 kHz, `voice_addon.audio_io.Resampler`
converts it, and `voice_addon.backchannel.ask_for_backchannel` makes the "mm-hm"
with any engine.

## Good to know

- **Your voice goes to the provider.** The audio and the conversation are sent to its
  API (to Google, with Gemini). Task results are read to the voice model so it can
  tell you about them.
- **The agent works with your permissions** in the `--cwd` folder. voice-addon only
  passes on what you ask for; what the agent may do is up to the agent and its own
  settings.
- **Agent text is treated as data.** A task result cannot start, change or cancel work
  by itself: that needs your own words.
- On Linux, the microphone and speaker need PortAudio (`sudo apt install
  libportaudio2` on Debian and Ubuntu). macOS and Windows need nothing extra.

## Development

```sh
uv sync --all-extras
uv run pytest
uv run ruff check .
```

CI runs the tests and ruff on every push. Publishing a GitHub release publishes the
package to PyPI (`.github/workflows/publish.yml`, trusted publishing).

## License

MIT
