# voice-addon

A natural voice for any agent harness.

voice-addon runs next to your agent and lets you talk to it like to a person. It
knows when you are done talking, lets you cut in, answers small things itself and
hands real work to your agent. It talks to agents over the
[Agent Client Protocol](https://agentclientprotocol.com), so any ACP agent works
without extra code.

**Status:** early. You can talk to any ACP agent through Gemini Live:

```sh
pip install "voice-addon[gemini,audio]"
export GEMINI_API_KEY=...
voice-addon --agent "gemini --acp"
```

Use headphones for now: there is no echo cancellation yet. To type instead of
talking, add `--text`.

## Development

```sh
uv sync
uv run pytest
```

## License

MIT
