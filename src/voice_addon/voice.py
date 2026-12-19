"""The voice side's connectors: what a voice provider gives the core.

A voice engine is the fast speech model the user talks to. Every provider adapter
(Gemini first) turns its own API into these interfaces, so the core never imports a
provider SDK:

- ``VoiceEngine``: the voice model itself (required).
- ``Transcriber``: live words while the user talks, for turn-taking (optional).
- ``Provider``: one object that makes both and says which environment variables
  hold its keys. ``voice_addon.providers`` finds providers by name.

A voice can also be put together from parts (``voice_addon.cascade``): speech to text
(a ``SpeechToText`` that makes ``Transcriber`` streams), a text model that decides what
to say (``ChatModel``) and text to speech (``TextToSpeech``). Each part comes from an
adapter, so any mix of providers works.

Events the engine reports through ``on_event``, each a dict with ``type``:

- ``audio``: ``pcm`` (bytes, 16-bit mono at ``output_rate``) to play
- ``user_transcript``: ``text``, a piece of what the user said this turn
- ``reply_transcript``: ``text``, a piece of what the engine is saying
- ``tool_call``: ``call`` (``ToolCall``), the engine wants a tool run
- ``interrupted``: the engine dropped the rest of its reply
- ``reply_done``: the engine finished its reply
- ``closed``: ``reason``, the connection ended
- ``error``: ``message``, something went wrong but the call goes on
- ``reconnected``: the engine moved to a new connection
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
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

    # Optional:
    #
    # async def reply_heard(self, ms: int) -> None:
    #     """The user cut the reply off after hearing ``ms`` of its audio. Called just
    #     before ``start_user_turn``. For engines whose server keeps the whole reply,
    #     so its memory matches what the user heard (Gemini does that itself)."""


class Transcriber(Protocol):
    """A streaming transcriber beside the voice engine, for turn-taking only.

    ``on_text(text, final)`` gets the words of the current stretch of speech so far,
    a few times a second, and ``final=True`` once that stretch is done.
    """

    input_rate: int

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None: ...

    async def send_audio(self, pcm: bytes) -> None: ...

    async def close(self) -> None: ...


class Provider(Protocol):
    """One voice provider, everything provider-specific behind one object.

    To add a provider, write a class with these members and register it under the
    ``voice_addon.providers`` entry point group (see ``voice_addon.providers``). Its
    constructor takes keyword arguments only, all optional: ``api_key``, ``model``,
    ``voice``, ``language`` and ``transcriber`` (a model name, or ``None`` for none);
    it may ignore those it has no use for, and raises ``ValueError`` when a key is
    missing.

    Optional members: ``transcriber()`` (without it, turns end on pauses alone; an
    engine that has an ``own_transcriber``, made for its call, uses that instead),
    ``backchannel(engine)`` (the "mm-hm" in the engine's own voice, 16-bit mono at
    ``engine.output_rate``, or ``None``; without it, a hum made in code is used), and
    a static ``available()`` that says whether its packages are installed.
    """

    name: str  # short and lowercase, as given to --provider
    key_variables: tuple[str, ...]  # its key variables, kept out of the agent's environment
    voice_id: str  # model and voice, so the "mm-hm" is kept per voice

    def engine(self) -> VoiceEngine: ...


class SpeechToText(Protocol):
    """Speech to text for a voice made of parts: makes the live transcriber of a call.

    The transcriber's words are the user's turn. It may also have ``language``, the
    code of the language it last heard (``None`` until it knows), and
    ``finish(timeout)``, which closes the current stretch at once and returns its
    final words (or ``None`` if they do not come in time). The engine calls it when a
    turn ends, since the last words are often still a guess then.
    """

    name: str
    key_variables: tuple[str, ...]

    def transcriber(self) -> Transcriber: ...


class ChatModel(Protocol):
    """The text model of a voice made of parts: what to say, and which tool to call.

    ``reply`` streams one answer to the conversation so far, as events: ``{"type":
    "text", "text": ...}`` pieces of what to say, and ``{"type": "tool_call", "call":
    ToolCall}``. ``messages`` are plain dicts, oldest first:

    - ``{"role": "user", "text": ...}``: what the user said, or a note from the system
    - ``{"role": "assistant", "text": ..., "calls": [ToolCall, ...]}``
    - ``{"role": "tool", "call": ToolCall, "result": dict}``: right after its call
    """

    name: str
    key_variables: tuple[str, ...]
    model: str

    def reply(
        self, instructions: str, messages: list[dict[str, Any]], tools: list[ToolSpec]
    ) -> AsyncIterator[dict[str, Any]]: ...


class Speech(Protocol):
    """One connection to a text-to-speech service, for the length of a call."""

    async def connect(self) -> None: ...

    async def speak(
        self,
        text: AsyncIterator[str],
        on_audio: Callable[[bytes], Any],
        language: str | None = None,
    ) -> None:
        """Say ``text`` as it streams in, handing audio (16-bit mono at the output
        rate) to ``on_audio``. Returns once all of it was made; cancelling the task
        stops it at once."""

    async def close(self) -> None: ...


class TextToSpeech(Protocol):
    """Text to speech for a voice made of parts."""

    name: str
    key_variables: tuple[str, ...]
    voice_id: str  # model and voice, so the "mm-hm" is kept per voice
    output_rate: int

    def speech(self) -> Speech: ...
