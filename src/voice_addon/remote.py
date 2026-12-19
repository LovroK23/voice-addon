"""The audio of a call that is not on this machine: a browser, a phone line, an app.

``VoiceAddon`` normally owns this machine's microphone and speaker. A server that puts
a voice on its agent for someone elsewhere gives it a ``RemoteAudio`` instead:

    audio = RemoteAudio(send=websocket_send_bytes, control=websocket_send_text)
    addon = VoiceAddon(agent, provider=provider, audio=audio)
    call = asyncio.create_task(addon.run_async())
    async for pcm in websocket:           # the far end's microphone
        audio.mic(pcm)
    addon.stop()                          # the far end hung up

Audio is 16-bit mono PCM both ways, at ``rate`` and ``out_rate``; it is converted to
and from the voice model's own rates here.

The voice is sent as fast as it would be played, with ``lead_ms`` of it ahead, so the
far end never runs dry and an interruption still cuts it off quickly. From the time it
went out, the loop knows how much the user has heard. ``control`` tells the far end
what to do with the audio it holds:

- ``"pause"``: stop playing and keep it (the user may only be saying "mm-hm"),
- ``"resume"``: go on where it stopped,
- ``"clear"``: drop it (a real interruption).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import Callable
from typing import Any

from voice_addon.audio_io import FRAME_MS, Resampler

Send = Callable[[bytes], Any]
Control = Callable[[str], Any]


class RemoteAudio:
    """Microphone and speaker of a call whose user is somewhere else.

    - ``send(pcm)``: gets the voice, in 20 ms pieces, at ``out_rate``. May be async.
    - ``control(word)``: gets ``"pause"``, ``"resume"`` or ``"clear"``. May be async.
    - ``rate``: the sample rate of what ``mic()`` is given.
    - ``out_rate``: the sample rate ``send`` gets.
    - ``lead_ms``: how far the voice is sent ahead of what is being played.
    - ``echo_cancelled``: the far end takes the voice out of its microphone itself, as a
      browser does. Without that the user should wear headphones.
    """

    def __init__(
        self,
        send: Send,
        control: Control | None = None,
        *,
        rate: int = 16000,
        out_rate: int = 24000,
        lead_ms: int = 200,
        echo_cancelled: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.send = send
        self.control = control
        self.rate = rate
        self.out_rate = out_rate
        self.lead_ms = lead_ms
        self.echo_cancelled = echo_cancelled
        self.clock = clock or time.monotonic
        self.frames: asyncio.Queue[bytes] = asyncio.Queue()
        self._to_engine: Resampler | None = None
        self.speaker: RemoteSpeaker | None = None

    def mic(self, pcm: bytes) -> None:
        """One piece of the far end's microphone, at ``rate``. Call it on the event loop."""
        if self._to_engine is not None:
            pcm = self._to_engine(pcm)
        if pcm:
            self.frames.put_nowait(pcm)

    def bind(self, input_rate: int, output_rate: int) -> RemoteSpeaker:
        """Set up for a voice engine's rates; returns the speaker the loop plays on."""
        self._to_engine = Resampler(self.rate, input_rate) if self.rate != input_rate else None
        self.speaker = RemoteSpeaker(
            self.send,
            self.control,
            rate=output_rate,
            out_rate=self.out_rate,
            lead_ms=self.lead_ms,
            clock=self.clock,
        )
        return self.speaker


class RemoteSpeaker:
    """The speaker side of ``RemoteAudio``: plays by sending, paced by the clock.

    ``played`` counts what the far end has had time to play since the last ``clear``,
    in bytes at the engine's rate, as the conversation expects of a speaker.
    """

    def __init__(
        self,
        send: Send,
        control: Control | None,
        *,
        rate: int,
        out_rate: int,
        lead_ms: int,
        clock: Callable[[], float],
    ) -> None:
        self._send = send
        self._control = control
        self.rate = rate
        self.clock = clock
        self._to_far_end = Resampler(rate, out_rate) if rate != out_rate else None
        self._frame = rate * FRAME_MS // 1000 * 2  # bytes in one 20 ms piece
        self._lead = rate * lead_ms // 1000 * 2
        self._buffer = bytearray()  # not sent yet
        self._ahead = 0  # sent, not played yet
        self._paused = False
        self._last = self.clock()
        self._owed = 0.0  # samples played that are not counted yet (a part of one)
        self._pump: asyncio.Task | None = None
        self._sender: asyncio.Task | None = None
        self._outbox: asyncio.Queue = asyncio.Queue()  # async callbacks, run in order
        self.played = 0
        self.latency = lead_ms / 1000

    # ---- used by the conversation ----

    def play(self, pcm: bytes) -> None:
        self._buffer.extend(pcm)

    def pause(self) -> None:
        if not self._paused:
            self.tick()
            self._paused = True
            self._call(self._control, "pause")

    def resume(self) -> None:
        if self._paused:
            self._last = self.clock()
            self._paused = False
            self._call(self._control, "resume")

    def clear(self) -> None:
        self._buffer.clear()
        self._ahead = 0
        self.played = 0
        self._paused = False
        self._call(self._control, "clear")

    @property
    def busy(self) -> bool:
        return bool(self._buffer) or self._ahead > 0

    @property
    def queued(self) -> int:
        return len(self._buffer) + self._ahead

    # ---- pacing ----

    def tick(self) -> None:
        """Count what was played since the last tick, then send up to the lead."""
        now = self.clock()
        if not self._paused:
            self._owed += (now - self._last) * self.rate
            due = int(self._owed + 1e-6)  # a clock's float error is not a lost sample
            self._owed -= due
            due *= 2
            done = min(self._ahead, due)
            self._ahead -= done
            self.played += done
            while self._buffer and self._ahead < self._lead:
                piece = bytes(self._buffer[: self._frame])
                del self._buffer[: self._frame]
                self._ahead += len(piece)
                if self._to_far_end is not None:
                    piece = self._to_far_end(piece)
                self._call(self._send, piece)
        self._last = now

    def start(self) -> None:
        async def pump() -> None:
            while True:
                self.tick()
                await asyncio.sleep(FRAME_MS / 1000)

        async def sender() -> None:
            while True:
                pending = await self._outbox.get()
                # A far end that has gone away ends the call through the host, not here.
                with contextlib.suppress(Exception):
                    await pending

        loop = asyncio.get_running_loop()
        self._last = self.clock()
        self._pump = loop.create_task(pump())
        self._sender = loop.create_task(sender())

    def stop(self) -> None:
        for task in (self._pump, self._sender):
            if task is not None:
                task.cancel()
        self._pump = self._sender = None
        while not self._outbox.empty():
            pending = self._outbox.get_nowait()
            if inspect.iscoroutine(pending):
                pending.close()

    def _call(self, fn: Callable | None, arg: Any) -> None:
        """Run a callback. An async one is awaited in order, so pieces never swap."""
        if fn is None:
            return
        result = fn(arg)
        if inspect.isawaitable(result):
            self._outbox.put_nowait(result)
