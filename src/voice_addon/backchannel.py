"""The "mm-hm" in the voice model's own voice, for any voice engine.

A provider's ``backchannel`` hands a fresh engine (not the one of the call) to
``ask_for_backchannel``. It asks for one listening sound, and keeps it only if the
transcript is a listening sound and nothing else, and it lasts 0.2 to 1.5 s.
"""

from __future__ import annotations

import asyncio
import re

from voice_addon.voice import EngineEvent, VoiceEngine

LISTENING_SOUND = re.compile(r"\W*(m+-?h*m+|mhm|uh-?huh|hm+)\W*", re.IGNORECASE)


async def ask_for_backchannel(engine: VoiceEngine, timeout: float = 10.0) -> bytes | None:
    """One "mm-hm" from ``engine``, which is closed afterwards. None if it said more."""
    pcm = bytearray()
    text: list[str] = []
    done = asyncio.Event()

    def on_event(event: EngineEvent) -> None:
        if event["type"] == "audio":
            pcm.extend(event["pcm"])
        elif event["type"] == "reply_transcript":
            text.append(event["text"])
        elif event["type"] in ("reply_done", "closed"):
            done.set()

    try:
        await asyncio.wait_for(
            engine.connect(
                "You make one short listening sound and nothing else. Never speak words.",
                [],
                on_event,
            ),
            timeout,
        )
        await engine.say(
            "Make one short, soft, friendly listening sound, the kind people make while "
            'someone else is talking: "mm-hm". Only that sound.'
        )
        await asyncio.wait_for(done.wait(), timeout)
    except Exception:  # noqa: BLE001 - a hum is used instead
        return None
    finally:
        await engine.close()
    seconds = len(pcm) / 2 / engine.output_rate
    if not LISTENING_SOUND.fullmatch("".join(text).strip()) or not 0.2 <= seconds <= 1.5:
        return None
    return bytes(pcm)
