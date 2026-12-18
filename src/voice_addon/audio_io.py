"""Microphone and speaker, through sounddevice (PortAudio).

Install with ``pip install "voice-addon[audio]"``. Use headphones for now: there
is no echo cancellation yet, so the assistant can hear itself from speakers.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable

FRAME_MS = 20


def _sounddevice():
    try:
        import sounddevice
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError('Audio needs the extra: pip install "voice-addon[audio]"') from exc
    return sounddevice


class Microphone:
    """Calls ``on_frame(pcm)`` on the event loop for every 20 ms frame."""

    def __init__(self, rate: int, on_frame: Callable[[bytes], None], device=None) -> None:
        self.rate = rate
        self.on_frame = on_frame
        self.device = device
        self._stream = None

    def start(self) -> None:
        sd = _sounddevice()
        loop = asyncio.get_running_loop()

        def callback(indata, frames, time, status) -> None:
            loop.call_soon_threadsafe(self.on_frame, bytes(indata))

        self._stream = sd.RawInputStream(
            samplerate=self.rate,
            channels=1,
            dtype="int16",
            blocksize=self.rate * FRAME_MS // 1000,
            device=self.device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class Speaker:
    """Plays queued audio. It can pause (and resume where it stopped) or be cleared."""

    def __init__(self, rate: int, device=None) -> None:
        self.rate = rate
        self.device = device
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._paused = False
        self._stream = None
        self.played = 0  # bytes played since the last clear()

    # ---- used by the conversation ----

    def play(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self.played = 0
        self._paused = False

    @property
    def busy(self) -> bool:
        """Is there audio still to play (playing or paused)?"""
        return bool(self._buffer)

    @property
    def queued(self) -> int:
        return len(self._buffer)

    # ---- device ----

    def start(self) -> None:
        sd = _sounddevice()

        def callback(outdata, frames, time, status) -> None:
            want = len(outdata)
            with self._lock:
                take = 0 if self._paused else min(want, len(self._buffer))
                outdata[:take] = self._buffer[:take]
                del self._buffer[:take]
                self.played += take
            if take < want:
                outdata[take:] = b"\x00" * (want - take)

        self._stream = sd.RawOutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="int16",
            blocksize=self.rate * FRAME_MS // 1000,
            device=self.device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


def hum(rate: int, ms: int = 260) -> bytes:
    """A short, soft "mm-hm" hum, made here so no audio file is needed."""
    import math
    from array import array

    n = rate * ms // 1000
    out = array("h")
    for i in range(n):
        t = i / rate
        # two notes, the second a little higher, like "mm-HM"
        f = 170.0 if i < n * 0.45 else 205.0
        env = math.sin(math.pi * i / n) ** 2
        out.append(int(2500 * env * math.sin(2 * math.pi * f * t)))
    return out.tobytes()
