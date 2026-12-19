# voice-addon

A natural voice for any agent harness.

voice-addon runs next to your agent and lets you talk to it like to a person. It
knows when you are done talking, lets you cut in, answers small things itself and
hands real work to your agent. It talks to agents over the
[Agent Client Protocol](https://agentclientprotocol.com), so any ACP agent works
without extra code.

**Status:** early. You can talk to any ACP agent through Gemini Live:

```sh
pip install "voice-addon[gemini,audio,aec]"
export GEMINI_API_KEY=...
voice-addon --agent "gemini --acp"
```

With the `aec` extra the assistant's voice is taken out of the microphone, so
speakers work. Without it, use headphones. To type instead of talking, add `--text`.
Say "turn off this chat" to end.

## Development

```sh
uv sync
uv run pytest
```

## License

MIT
