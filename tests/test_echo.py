import math
import random
from array import array

import pytest

pytest.importorskip("livekit")

from voice_addon.echo import EchoCanceller


def energy_db(samples):
    return 10 * math.log10(sum(x * x for x in samples) / max(1, len(samples)) + 1)


def test_the_speaker_echo_is_taken_out_of_the_microphone():
    rng = random.Random(1)
    seconds = 4
    far = array(
        "h", (int(max(-30000, min(30000, rng.gauss(0, 6000)))) for _ in range(24000 * seconds))
    )
    # what the mic hears: the speaker's sound at 16 kHz, 50 ms late, half as loud
    delay = 800
    near = array("h", [0] * (16000 * seconds))
    for i in range(16000 * seconds - delay):
        near[i + delay] = far[i * 3 // 2] // 2
    aec = EchoCanceller(16000, 24000, delay_ms=50)
    out = array("h")
    for k in range(16000 * seconds // 320):  # 20 ms blocks, as the devices give them
        aec.played(far[k * 480 : (k + 1) * 480].tobytes())
        out.frombytes(aec.clean(near[k * 320 : (k + 1) * 320].tobytes()))
    tail = slice(16000 * 2, None)  # after it has adapted
    assert len(out) == len(near)
    assert energy_db(near[tail]) - energy_db(out[tail]) > 20


def test_odd_lengths_pass_through():
    aec = EchoCanceller(16000, 24000)
    aec.played(b"\x00" * 100)  # less than 10 ms waits for more
    assert len(aec.clean(b"\x01\x00" * 170)) == 340  # the 10 ms past a block is kept as is
