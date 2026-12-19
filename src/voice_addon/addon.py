"""The SDK: a voice for any ACP agent, in a few lines.

    from voice_addon import VoiceAddon

    VoiceAddon("npx -y @agentclientprotocol/codex-acp", api_key=key).run()

The harness passes the key however it keeps its keys. ``run`` blocks until the user
ends the call ("turn off this chat"), ``stop()`` is called, or Ctrl+C. In async code,
``await addon.run_async()`` instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
from collections.abc import Callable, Sequence
from pathlib import Path

from voice_addon.text import safe

KEY_VARIABLES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


class VoiceAddon:
    """Talk to an ACP agent: the microphone, the speaker, the voice model and the agent.

    - ``agent``: the command that starts the agent, as a string or a list.
    - ``api_key``: the Gemini API key. Without it, ``GEMINI_API_KEY`` (or
      ``GOOGLE_API_KEY``) from the environment. It is used for the voice only: those
      variables are taken out of the agent's environment.
    - ``share_key_with_agent``: leave them in, for an agent that uses the same key
      itself (Gemini CLI with an API key).
    - ``agent_auth``: the login method the agent should use, by the id it offers
      over ACP, for example ``"gemini-api-key"`` for Gemini CLI.
    - ``cwd``: the folder the agent works in (default: the current folder).
    - ``transcriber``: the live transcription model for turn-taking; ``None`` turns it
      off (turns then end on pauses alone).
    - ``echo_cancel``: ``True``, ``False``, or ``None`` for "when the aec extra is
      installed".
    - ``agent_log``: where the agent's own messages (its stderr) go, so they do not
      mix with the conversation: ``True`` for ``~/.cache/voice-addon/agent.log``, a
      path for another file, ``"terminal"`` for the terminal, ``False`` for nowhere.
    - ``on_log``: gets every line of what is going on (what was said, tasks, status).
      The lines are safe to print. ``None`` keeps it quiet.
    """

    def __init__(
        self,
        agent: str | Sequence[str],
        *,
        api_key: str | None = None,
        cwd: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        transcriber: str | None = "gemini-transcribe-live-1",
        echo_cancel: bool | None = None,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        on_log: Callable[[str], None] | None = print,
        share_key_with_agent: bool = False,
        agent_log: bool | str | os.PathLike | None = True,
        agent_auth: str | None = None,
    ) -> None:
        self.command = shlex.split(agent) if isinstance(agent, str) else list(agent)
        if not self.command:
            raise ValueError("agent is empty: give the command that starts the ACP agent.")
        self.api_key = api_key or next(
            (os.environ[name] for name in KEY_VARIABLES if os.environ.get(name)), None
        )
        if not self.api_key:
            raise ValueError("No API key: pass api_key, or set GEMINI_API_KEY.")
        self.cwd = cwd
        self.model = model
        self.voice = voice
        self.language = language
        self.transcriber = transcriber
        self.echo_cancel = echo_cancel
        self.input_device = input_device
        self.output_device = output_device
        self.on_log = on_log
        self.share_key_with_agent = share_key_with_agent
        self.agent_log = agent_log
        self.agent_auth = agent_auth
        self._stop: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_early = False

    def agent_env(self) -> dict[str, str]:
        """The environment the agent starts with: ours, without the voice key."""
        if self.share_key_with_agent:
            return dict(os.environ)
        return {k: v for k, v in os.environ.items() if k not in KEY_VARIABLES}

    def agent_log_path(self) -> Path | None:
        """The log file, or None when the messages go to the terminal or nowhere."""
        if self.agent_log is True:
            return _cache_dir() / "agent.log"
        if not self.agent_log or self.agent_log == "terminal":
            return None
        return Path(self.agent_log)

    def _log(self, line: str) -> None:
        if self.on_log is not None:
            self.on_log(safe(line))

    def run(self) -> str:
        """Talk until the call ends. Returns why it ended, such as "ended by the user"."""
        try:
            return asyncio.run(self.run_async())
        except KeyboardInterrupt:
            return "stopped"

    def stop(self) -> None:
        """End the call. Safe to call from any thread."""
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        else:
            self._stop_early = True

    async def run_async(self) -> str:
        """Like ``run``, inside a running event loop."""
        from voice_addon import echo
        from voice_addon.audio_io import Microphone, Speaker
        from voice_addon.conversation import Conversation, ConversationConfig
        from voice_addon.gemini import DEFAULT_MODEL, GeminiLive, GeminiTranscriber
        from voice_addon.harness import AcpHarness

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        if self._stop_early:
            self._stop.set()
        engine = GeminiLive(
            model=self.model or DEFAULT_MODEL,
            voice=self.voice,
            language=self.language,
            api_key=self.api_key,
        )
        transcriber = (
            GeminiTranscriber(self.transcriber, api_key=self.api_key) if self.transcriber else None
        )
        canceller = None
        if self.echo_cancel or (self.echo_cancel is None and echo.available()):
            canceller = echo.EchoCanceller(engine.input_rate, engine.output_rate)
        log_path = self.agent_log_path()
        log_file = _open_log(log_path) if log_path is not None else None
        if log_file is not None:
            stderr = log_file
        elif self.agent_log == "terminal":
            stderr = None
        else:
            stderr = asyncio.subprocess.DEVNULL
        harness = AcpHarness(
            self.command,
            cwd=self.cwd,
            env=self.agent_env(),
            stderr=stderr,
            auth_method=self.agent_auth,
        )
        speaker = Speaker(engine.output_rate, device=self.output_device)
        config = ConversationConfig()
        if canceller is not None:
            speaker.on_output = canceller.played
            # Little echo is left, so the user need not shout over the assistant.
            config.barge_in_boost = 1.5
        talk = Conversation(
            engine,
            harness,
            speaker,
            config=config,
            log=self._log,
            backchannel_sound=await _backchannel(engine),
            transcriber=transcriber,
        )
        frames: asyncio.Queue[bytes] = asyncio.Queue()
        mic = Microphone(
            engine.input_rate,
            frames.put_nowait,
            device=self.input_device,
            process=canceller.clean if canceller is not None else None,
        )

        async def ticker() -> None:
            while True:
                await talk.tick()
                await asyncio.sleep(0.05)

        ticking = None
        try:
            try:
                await harness.start()
            except Exception as exc:
                where = f" Its messages are in {log_path}." if log_path else ""
                raise RuntimeError(f"The agent did not start: {exc}.{where}") from exc
            if log_path is not None:
                self._log(f"Agent messages go to {log_path}")
            await talk.start()
            speaker.start()
            mic.start()
            ticking = asyncio.create_task(ticker())
            self._log(f"Agent works in {harness.cwd}")
            if canceller is not None:
                # From a block being played to its echo being heard: both device
                # latencies and one mic block. The canceller finds the exact delay itself.
                canceller.set_delay((speaker.latency + mic.latency) * 1000 + 20)
                self._log("Listening. Echo cancellation is on.")
            else:
                self._log(
                    "Listening. Use headphones: echo cancellation is off "
                    '(pip install "voice-addon[aec]").'
                )
            while talk.closed is None and not self._stop.is_set():
                try:
                    pcm = await asyncio.wait_for(frames.get(), timeout=0.5)
                except TimeoutError:
                    continue
                await talk.mic_frame(pcm)
            return talk.closed or "stopped"
        finally:
            mic.stop()
            speaker.stop()
            if ticking is not None:
                ticking.cancel()
            await engine.close()
            if transcriber is not None:
                await transcriber.close()
            await harness.close()
            if log_file is not None:
                log_file.close()
            self._loop = None


def _open_log(path: Path):
    """A fresh log file for this call, readable by the user only; the caller closes it.

    The agent may print file contents or other private things, so the folder is 0700
    and the file 0600, and a symlink in its place is refused.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with contextlib.suppress(OSError, AttributeError):  # an old file keeps its mode otherwise
        os.fchmod(fd, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "voice-addon"


async def _backchannel(engine) -> bytes:
    """The "mm-hm" in the model's own voice, made once and kept; a hum otherwise."""
    from voice_addon.audio_io import hum, soften
    from voice_addon.gemini import make_backchannel

    name = re.sub(r"[^\w.-]+", "_", f"mmhm-{engine.model}-{engine.voice or 'default'}")
    path = _cache_dir() / f"{name}.pcm"
    with contextlib.suppress(OSError):
        if path.stat().st_size > 0:
            return path.read_bytes()
    pcm = await make_backchannel(engine)
    if not pcm:
        return hum(engine.output_rate)
    sound = soften(pcm, engine.output_rate)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sound)
    return sound or hum(engine.output_rate)
