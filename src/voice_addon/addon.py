"""The SDK: a voice for any ACP agent, in a few lines.

    from voice_addon import VoiceAddon
    from voice_addon.gemini import Gemini

    VoiceAddon("npx -y @agentclientprotocol/codex-acp", provider=Gemini(api_key=key)).run()

The agent may also be an ACP agent object in the same process
(``VoiceAddon(MyAgent(), ...)``), and the audio may come from somewhere else, such as
a browser (``audio=RemoteAudio(...)``, see ``remote.py``).

The harness passes the key however it keeps its keys. Any voice provider works the
same way (``voice.Provider``). ``run`` blocks until the user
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
from typing import TYPE_CHECKING, Any

from voice_addon import providers
from voice_addon.text import safe
from voice_addon.voice import Provider

if TYPE_CHECKING:
    from voice_addon.remote import RemoteAudio


class VoiceAddon:
    """Talk to an ACP agent: the microphone, the speaker, the voice model and the agent.

    - ``agent``: the command that starts the agent, as a string or a list, or an ACP
      agent object (``acp.Agent``) that lives in this process.
    - ``audio``: where the user's audio comes from and goes, for a user who is not at
      this machine (``RemoteAudio``). Without it: this machine's microphone and
      speaker.
    - ``provider``: the voice, as a provider object such as ``Gemini(api_key=key)``,
      or a provider's name (its key then comes from the environment). Without it, the
      only installed provider is used.
    - ``share_key_with_agent``: the provider's key variables are taken out of the
      agent's environment; this leaves them in, for an agent that uses the same key
      itself (Gemini CLI with an API key).
    - ``agent_auth``: the login method the agent should use, by the id it offers
      over ACP, for example ``"gemini-api-key"`` for Gemini CLI.
    - ``cwd``: the folder the agent works in (default: the current folder).
    - ``echo_cancel``: ``True``, ``False``, or ``None`` for "when echo cancellation is
      installed".
    - ``agent_log``: where the agent's own messages (its stderr) go, so they do not
      mix with the conversation: ``True`` for ``~/.cache/voice-addon/agent.log``, a
      path for another file, ``"terminal"`` for the terminal, ``False`` for nowhere.
    - ``context``: what the voice should know about the agent it speaks for: its name,
      what it can do, the language to speak. It goes into the voice model's
      instructions, after the rules.
    - ``on_log``: gets every line of what is going on (what was said, tasks, status).
      The lines are safe to print. ``None`` keeps it quiet.
    """

    def __init__(
        self,
        agent: str | Sequence[str] | Any,
        *,
        provider: Provider | str | None = None,
        audio: RemoteAudio | None = None,
        cwd: str | None = None,
        echo_cancel: bool | None = None,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        on_log: Callable[[str], None] | None = print,
        share_key_with_agent: bool = False,
        agent_log: bool | str | os.PathLike | None = True,
        agent_auth: str | None = None,
        context: str | None = None,
    ) -> None:
        self.agent = None if isinstance(agent, (str, list, tuple)) else agent
        if self.agent is not None:
            self.command: list[str] = []
        else:
            self.command = shlex.split(agent) if isinstance(agent, str) else list(agent)
            if not self.command:
                raise ValueError("agent is empty: give the command that starts the ACP agent.")
        self.audio = audio
        self.context = context
        if provider is None or isinstance(provider, str):
            provider = providers.make(provider)
        self.provider = provider
        self.cwd = cwd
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
        hidden = set(getattr(self.provider, "key_variables", ()))
        return {k: v for k, v in os.environ.items() if k not in hidden}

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
        from voice_addon.harness import AcpHarness

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        if self._stop_early:
            self._stop.set()
        engine = self.provider.engine()
        # An engine made with its own transcriber (a voice made of parts) keeps it.
        transcriber = getattr(engine, "own_transcriber", None)
        make_transcriber = getattr(self.provider, "transcriber", None)
        if transcriber is None and callable(make_transcriber):
            transcriber = make_transcriber()
        remote = self.audio
        canceller = None
        # The far end of a remote call cancels its own echo; it cannot be done here.
        wants_echo_cancel = self.echo_cancel or (self.echo_cancel is None and echo.available())
        if remote is None and wants_echo_cancel:
            canceller = echo.EchoCanceller(engine.input_rate, engine.output_rate)
        log_file = None
        log_path = None
        if self.agent is not None:
            harness = AcpHarness(agent=self.agent, cwd=self.cwd, auth_method=self.agent_auth)
        else:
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
        config = ConversationConfig()
        mic = None
        if remote is not None:
            speaker = remote.bind(engine.input_rate, engine.output_rate)
            frames = remote.frames
            if remote.echo_cancelled:
                config.barge_in_boost = 1.5
        else:
            speaker = Speaker(engine.output_rate, device=self.output_device)
            if canceller is not None:
                speaker.on_output = canceller.played
                # Little echo is left, so the user need not shout over the assistant.
                config.barge_in_boost = 1.5
            frames = asyncio.Queue()
            mic = Microphone(
                engine.input_rate,
                frames.put_nowait,
                device=self.input_device,
                process=canceller.clean if canceller is not None else None,
            )
        talk = Conversation(
            engine,
            harness,
            speaker,
            config=config,
            log=self._log,
            backchannel_sound=await _backchannel(self.provider, engine),
            transcriber=transcriber,
            context=self.context,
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
            if talk.context is None:
                talk.context = agent_context(harness)
            await talk.start()
            speaker.start()
            if mic is not None:
                mic.start()
            ticking = asyncio.create_task(ticker())
            if self.agent is None:
                self._log(f"Agent works in {harness.cwd}")
            if remote is not None:
                self._log("Listening.")
            elif canceller is not None:
                # From a block being played to its echo being heard: both device
                # latencies and one mic block. The canceller finds the exact delay itself.
                canceller.set_delay((speaker.latency + mic.latency) * 1000 + 20)
                self._log("Listening. Echo cancellation is on.")
            else:
                self._log("Listening. Use headphones: echo cancellation is off.")
            while talk.closed is None and not self._stop.is_set():
                try:
                    pcm = await asyncio.wait_for(frames.get(), timeout=0.5)
                except TimeoutError:
                    continue
                await talk.mic_frame(pcm)
            return talk.closed or "stopped"
        finally:
            self._log(talk.summary())
            if mic is not None:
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


async def _backchannel(provider: Provider, engine) -> bytes:
    """The "mm-hm" in the model's own voice, made once and kept; a hum otherwise."""
    from voice_addon.audio_io import hum, soften

    make = getattr(provider, "backchannel", None)
    if not callable(make):
        return hum(engine.output_rate)
    voice_id = getattr(provider, "voice_id", None) or provider.name
    name = re.sub(r"[^\w.-]+", "_", f"mmhm-{voice_id}")
    path = _cache_dir() / f"{name}.pcm"
    with contextlib.suppress(OSError):
        if path.stat().st_size > 0:
            return path.read_bytes()
    try:
        pcm = await make(engine)
    except Exception:  # noqa: BLE001 - a provider's failure costs only the sound
        pcm = None
    if not pcm:
        return hum(engine.output_rate)
    sound = soften(pcm, engine.output_rate)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sound)
    return sound or hum(engine.output_rate)


def agent_context(harness: Any) -> str | None:
    """What the voice should know about its agent when the caller said nothing.

    The agent's own name (from ACP), and for an agent run as a program the folder it
    works in, so a question about "this project" goes to the agent.
    """
    from voice_addon.conversation import untrusted

    info = getattr(harness, "agent_info", None)
    name = untrusted(getattr(info, "title", None) or getattr(info, "name", None) or "", 60)
    parts = [f"The agent is {name}."] if name else []
    if getattr(harness, "command", None) is not None:
        folder = untrusted(Path(harness.cwd).name, 60)
        parts.append(
            f'It works on the user\'s computer, in the folder "{folder}". Questions about '
            "that folder, its project, code or files are work for the agent."
        )
    return " ".join(parts) or None
