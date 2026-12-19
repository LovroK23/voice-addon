# voice-addon

A natural voice for any agent harness.

voice-addon runs next to your coding agent and lets you talk to it like to a person.
It knows when you are done talking, lets you cut in, answers small things itself and
hands real work to your agent. When the agent finishes or needs your permission, it
tells you. It talks to agents over the
[Agent Client Protocol](https://agentclientprotocol.com) (ACP), so any ACP agent
works without extra code.

**Status:** early, but usable every day. Tested with Codex, Claude Code and Gemini CLI. The voice is Gemini Live;
other voice models can be added behind the same interface.

## What it does

- **Turn-taking.** A live transcript tells it whether you sound finished. "Look at the
  readme" ends your turn quickly; "look at the readme and" waits for the rest. If you
  go on right after a pause, it takes it as the same thought.
- **Interruptions.** Say "stop", "wait" or a real question while it talks, and it stops
  and listens. "Yeah", "mm-hm" or a cough do not stop it.
- **Work goes to your agent.** Ask for anything that needs real work and it starts a
  task, says "Sure, on it", and stays free to talk while the task runs. You can change
  or call off a task by voice, and ask how it is going.
- **It speaks up when there is news:** a result, a failure, a long task that is still
  running, or a question from the agent.
- **Permissions stay yours.** When the agent asks for permission, the answer is taken
  from your own words, not from what the voice model says.
- **Speakers work.** Echo cancellation takes the assistant's voice out of the
  microphone. Without it, use headphones.
- **Long calls.** A call goes on past the limits of one connection.
- Say "turn off this chat" to end.

## Quick start

You need Python 3.11 or newer, a microphone, and a Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey).

```sh
pip install "voice-addon[gemini,audio,aec]"
export GEMINI_API_KEY=...
voice-addon --agent "npx -y @agentclientprotocol/codex-acp" --cwd path/to/your/project
```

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

voice-addon is also a Python SDK. Give it the command that starts your agent and the
key, however your harness keeps its keys:

```python
from voice_addon import VoiceAddon

addon = VoiceAddon(
    "npx -y @agentclientprotocol/codex-acp",
    api_key=my_settings.gemini_key,
    cwd="path/to/project",
)
addon.run()  # until the user says "turn off this chat"; addon.stop() ends it too
```

In async code, `await addon.run_async()`. Without `api_key` it reads `GEMINI_API_KEY`
from the environment. The key is for the voice only: `GEMINI_API_KEY` and
`GOOGLE_API_KEY` are taken out of the agent's environment. For an agent that uses the
same key itself, pass `share_key_with_agent=True` (`--share-key` on the command line). The other arguments match the options below (`model`, `voice`, `language`,
`transcriber`, `echo_cancel`, `input_device`, `output_device`, `agent_log`,
`agent_auth`, `share_key_with_agent`), and
`on_log` gets every line of what is going on.

## Options

| Option | What it does |
|---|---|
| `--cwd` | the folder the agent works in (default: the current folder) |
| `--model` | voice model (default: `gemini-4-live`) |
| `--voice`, `--language` | voice name and language code (for example `en-US`) |
| `--transcriber` | live transcription model for turn-taking (default: `gemini-transcribe-live-1`; `none` turns it off) |
| `--echo-cancel auto\|on\|off` | echo cancellation (default: on when the `aec` extra is installed) |
| `--input-device`, `--output-device` | microphone and speaker, by name or number; `--list-devices` lists them |
| `--agent-log` | file for the agent's own messages (default: `~/.cache/voice-addon/agent.log`; `-` shows them in the terminal, `none` drops them) |
| `--agent-auth` | the login method the agent should use, by the id it offers over ACP |
| `--share-key` | let the agent see `GEMINI_API_KEY` too |
| `--text` | type instead of talking |

## Good to know

- **Your voice goes to Google.** The audio and the conversation are sent to the
  Gemini API. Task results are read to the voice model so it can tell you about them.
- **The agent works with your permissions** in the `--cwd` folder. voice-addon only
  passes on what you ask for; what the agent may do is up to the agent and its own
  settings.
- **Agent text is treated as data.** A task result cannot start, change or cancel work
  by itself: that needs your own words.
- The extras: `gemini` for the voice, `audio` for the microphone and speaker,
  `aec` for echo cancellation (it brings the WebRTC audio module from the `livekit`
  package).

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
