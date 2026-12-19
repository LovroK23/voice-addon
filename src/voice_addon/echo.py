"""Echo cancellation, so the assistant does not hear itself from the speakers.

Install with ``pip install "voice-addon[aec]"``. It uses the WebRTC audio processing
module from the ``livekit`` package (Apache-2.0). The speaker hands it every block it
plays (the far end), the microphone runs every block it hears through it (the near
end), and it takes out what came from the speaker.

Checked 2026-12-19 on a simulated room echo: the echo fell by about 40 dB, and the
live transcriber, which heard only the assistant without it, heard only the user
with it.
"""

from __future__ import annotations

import threading


def _livekit():
    try:
        from livekit import rtc
    except ImportError as exc:
        raise RuntimeError(
            'Echo cancellation needs the extra: pip install "voice-addon[aec]"'
        ) from exc
    return rtc


def available() -> bool:
    try:
        _livekit()
    except RuntimeError:
        return False
    return True


class EchoCanceller:
    """Thread-safe: ``played`` runs on the speaker's thread, ``clean`` on the mic's."""

    def __init__(self, mic_rate: int, speaker_rate: int, delay_ms: float = 0) -> None:
        rtc = _livekit()
        self._frame = rtc.AudioFrame
        self._apm = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        self._lock = threading.Lock()
        self.mic_rate = mic_rate
        self.speaker_rate = speaker_rate
        self._far = bytearray()
        self.set_delay(delay_ms)

    def set_delay(self, ms: float) -> None:
        """A hint: how long from a block being played to its echo being heard."""
        with self._lock:
            self._apm.set_stream_delay_ms(max(0, int(ms)))

    def played(self, pcm: bytes) -> None:
        """Audio the speaker is playing now, any length, 16-bit mono at speaker_rate."""
        step = self.speaker_rate // 100 * 2  # 10 ms, the only size it takes
        with self._lock:
            self._far.extend(pcm)
            while len(self._far) >= step:
                chunk = bytes(self._far[:step])
                del self._far[:step]
                self._apm.process_reverse_stream(
                    self._frame(chunk, self.speaker_rate, 1, step // 2)
                )

    def clean(self, pcm: bytes) -> bytes:
        """Microphone audio with the echo taken out, 16-bit mono at mic_rate."""
        step = self.mic_rate // 100 * 2
        out = bytearray()
        with self._lock:
            whole = len(pcm) // step * step
            for i in range(0, whole, step):
                frame = self._frame(pcm[i : i + step], self.mic_rate, 1, step // 2)
                self._apm.process_stream(frame)
                out += frame.data.tobytes()
        return bytes(out) + pcm[whole:]
