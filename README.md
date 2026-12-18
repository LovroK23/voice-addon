# voice-addon

A natural voice for any agent harness.

voice-addon runs next to your agent and lets you talk to it like to a person. It
knows when you are done talking, lets you cut in, answers small things itself and
hands real work to your agent. It talks to agents over the
[Agent Client Protocol](https://agentclientprotocol.com), so any ACP agent works
without extra code.

**Status:** early. The turn-taking logic and the ACP client exist. The voice loop
does not yet, so for now you type instead of talking:

```sh
voice-addon --agent "gemini --acp" --text
```

## Development

```sh
uv sync
uv run pytest
```

## License

MIT
