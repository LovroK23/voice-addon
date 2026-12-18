"""The voice engine connector.

A voice engine is the fast speech model the user talks to. Every engine adapter
(Gemini Live first) implements ``VoiceEngine``, so the core never imports a
provider SDK.

Events the engine reports through ``on_event``, each a dict with ``type``:

- ``audio``: ``pcm`` (bytes, 16-bit mono at ``output_rate``) to play
- ``user_transcript``: ``text``, a piece of what the user said this turn
- ``reply_transcript``: ``text``, a piece of what the engine is saying
- ``tool_call``: ``call`` (``ToolCall``), the engine wants a tool run
- ``interrupted``: the engine dropped the rest of its reply
- ``reply_done``: the engine finished its reply
- ``closed``: ``reason``, the connection ended
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

EngineEvent = dict[str, Any]
When = Literal["now", "when_idle", "silent"]


@dataclass
class ToolSpec:
    """A tool the engine may call. ``parameters`` is a JSON schema object."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


class VoiceEngine(Protocol):
    input_rate: int  # sample rate the engine wants from the microphone
    output_rate: int  # sample rate of the audio it sends back

    async def connect(
        self,
        instructions: str,
        tools: list[ToolSpec],
        on_event: Callable[[EngineEvent], Any],
    ) -> None: ...

    async def send_audio(self, pcm: bytes) -> None:
        """Microphone audio, 16-bit mono at ``input_rate``."""

    async def start_user_turn(self) -> None:
        """The user started talking. Also cuts off a reply in progress."""

    async def end_user_turn(self) -> None:
        """The user is done talking: the engine may answer."""

    async def say(self, text: str) -> None:
        """Give the engine a note to speak about now, such as a finished task."""

    async def deliver_result(
        self, call: ToolCall, result: dict[str, Any], when: When = "silent"
    ) -> None:
        """Answer a tool call."""

    async def close(self) -> None: ...


class Transcriber(Protocol):
    """A streaming transcriber beside the voice engine, for turn-taking only.

    ``on_text(text, final)`` gets the words of the current stretch of speech so far,
    a few times a second, and ``final=True`` once that stretch is done.
    """

    input_rate: int

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None: ...

    async def send_audio(self, pcm: bytes) -> None: ...

    async def close(self) -> None: ...
