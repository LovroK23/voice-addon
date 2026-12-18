"""A small energy-based voice activity detector for 16-bit mono frames.

It keeps a running noise floor and calls a frame speech when it is clearly louder
than that floor. ``attack_ms`` of loud frames are needed to start (so a click is
not speech) and ``hangover_ms`` of quiet frames to stop (so gaps between words are
not silence). While the assistant is speaking, ``boost`` raises the bar, so its
own voice from the speakers is less likely to count as the user.
"""

from __future__ import annotations

import math
import sys
from array import array
from dataclasses import dataclass, field


def rms(pcm: bytes) -> float:
    """Root mean square of 16-bit little-endian mono samples."""
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


@dataclass
class Vad:
    sensitivity: float = 3.0  # how many times the noise floor counts as speech
    min_level: float = 300.0  # never call anything quieter than this speech
    attack_ms: float = 60
    hangover_ms: float = 180
    floor: float = 200.0

    speaking: bool = field(default=False, init=False)
    loud: bool = field(default=False, init=False)  # was the last frame itself loud?
    _loud_since: float | None = field(default=None, init=False)
    _quiet_since: float | None = field(default=None, init=False)

    def threshold(self, boost: float = 1.0) -> float:
        return max(self.floor * self.sensitivity, self.min_level) * boost

    def process(self, pcm: bytes, now: float, boost: float = 1.0) -> bool:
        """Feed one frame at time ``now`` (ms). Returns whether the user is speaking."""
        level = rms(pcm)
        loud = self.loud = level > self.threshold(boost)
        if not loud and not self.speaking:
            # Learn the floor from quiet frames only, slowly upwards, fast downwards.
            rate = 0.05 if level > self.floor else 0.2
            self.floor += (level - self.floor) * rate
        if loud:
            self._quiet_since = None
            if self._loud_since is None:
                self._loud_since = now
            if not self.speaking and now - self._loud_since >= self.attack_ms:
                self.speaking = True
        else:
            self._loud_since = None
            if self.speaking:
                if self._quiet_since is None:
                    self._quiet_since = now
                if now - self._quiet_since >= self.hangover_ms:
                    self.speaking = False
                    self._quiet_since = None
        return self.speaking
