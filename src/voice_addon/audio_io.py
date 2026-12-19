"""Microphone and speaker, through sounddevice (PortAudio).

Uses sounddevice. Without echo cancellation (see ``echo.py``) use headphones, or the
assistant hears itself.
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
        raise RuntimeError("Audio needs sounddevice: pip install sounddevice") from exc
    return sounddevice


class Microphone:
    """Calls ``on_frame(pcm)`` on the event loop for every 20 ms frame."""

    def __init__(
        self,
        rate: int,
        on_frame: Callable[[bytes], None],
        device=None,
        process: Callable[[bytes], bytes] | None = None,
    ) -> None:
        self.rate = rate
        self.on_frame = on_frame
        self.device = device
        self.process = process  # runs on the audio thread, e.g. echo cancellation
        self._stream = None

    @property
    def latency(self) -> float:
        return float(self._stream.latency) if self._stream is not None else 0.0

    def start(self) -> None:
        sd = _sounddevice()
        loop = asyncio.get_running_loop()

        def callback(indata, frames, time, status) -> None:
            pcm = bytes(indata)
            if self.process is not None:
                pcm = self.process(pcm)
            loop.call_soon_threadsafe(self.on_frame, pcm)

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
        self.on_output: Callable[[bytes], None] | None = None  # sees every block played

    @property
    def latency(self) -> float:
        return float(self._stream.latency) if self._stream is not None else 0.0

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
            if self.on_output is not None:
                self.on_output(bytes(outdata))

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


def soften(pcm: bytes, rate: int, peak: int = 6000, floor: int = 400, fade_ms: int = 15) -> bytes:
    """Cut the silence around a sound, fade its edges and bring it down to ``peak``.

    Used for the "mm-hm": it should sit under the user's voice, not over it.
    """
    from array import array

    samples = array("h", pcm[: len(pcm) // 2 * 2])
    loud = [i for i, x in enumerate(samples) if abs(x) > floor]
    if not loud:
        return b""
    samples = samples[loud[0] : loud[-1] + 1]
    top = max(abs(x) for x in samples) or 1
    fade = max(1, rate * fade_ms // 1000)
    n = len(samples)
    out = array("h")
    for i, x in enumerate(samples):
        edge = min(1.0, i / fade, (n - 1 - i) / fade)
        out.append(int(x * peak / top * edge))
    return out.tobytes()


class Resampler:
    """Changes the sample rate of a stream of 16-bit mono chunks (linear).

    It keeps its place between chunks, so chunk edges leave no clicks, and a stream
    cut into chunks comes out the same as in one piece. For a voice model that takes
    another rate than the microphone, such as 16 kHz to 24 kHz.
    """

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        from math import gcd

        div = gcd(src_rate, dst_rate)
        self.src, self.dst = src_rate // div, dst_rate // div
        self._pos = 0  # where the next output sample lies, in 1/dst of an input sample
        self._tail: list[int] = []  # the last input sample of the previous chunk

    def __call__(self, pcm: bytes) -> bytes:
        import array

        chunk = array.array("h")
        chunk.frombytes(pcm[: len(pcm) // 2 * 2])
        if self.src == self.dst:
            return chunk.tobytes()
        buf = self._tail + chunk.tolist()
        out = array.array("h")
        pos, end = self._pos, (len(buf) - 1) * self.dst
        while pos < end:
            i, rest = divmod(pos, self.dst)
            out.append(buf[i] + (buf[i + 1] - buf[i]) * rest // self.dst)
            pos += self.src
        if buf:
            self._tail, self._pos = [buf[-1]], pos - end
        return out.tobytes()
