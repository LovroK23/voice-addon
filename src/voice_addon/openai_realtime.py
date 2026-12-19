"""The OpenAI provider: the Realtime API as the voice engine, and live transcription.

Install with ``pip install "voice-addon[openai]"``. ``OpenAI`` is the provider object
(``voice.Provider``); the key is passed in or read from ``OPENAI_API_KEY``.

- Server turn detection is off. Our turn-taking commits the user's audio and asks for
  a response; a barge-in cancels the response and trims it to what was heard.
- The API takes and gives 16-bit PCM at 24 kHz only. The microphone stays at 16 kHz
  (echo cancellation works there) and is resampled here.
- Tool calls are answered at once (our tools return straight away); the model speaks
  about a result when it is asked to, which waits for a response in progress.
- A session lasts at most 60 minutes and cannot be resumed (docs read 2026-12-19).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import json
import os
from collections.abc import Callable
from typing import Any

from voice_addon.audio_io import Resampler
from voice_addon.backchannel import ask_for_backchannel
from voice_addon.vad import Vad
from voice_addon.voice import EngineEvent, ToolCall, ToolSpec, When

DEFAULT_MODEL = "gpt-realtime-2.1"
DEFAULT_TRANSCRIBER = "gpt-live-transcribe"
DEFAULT_VOICE = "marin"
API_RATE = 24000  # the only PCM rate the Realtime API takes
_HARMLESS = {"response_cancel_not_active", "input_audio_buffer_commit_empty"}


class OpenAI:
    """The OpenAI provider, registered as ``openai``.

    - ``api_key``: without it, ``OPENAI_API_KEY``.
    - ``model``, ``voice``: the Realtime model and its voice (default ``marin``).
    - ``language``: a language code such as ``en-US``; it guides transcription.
    - ``transcriber``: the transcription model for live words, ``None`` for none.
    - ``reasoning``: the model's reasoning effort, such as ``"low"`` (default: the
      model's own).
    """

    name = "openai"
    key_variables = ("OPENAI_API_KEY",)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        transcriber: str | None = DEFAULT_TRANSCRIBER,
        reasoning: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("No OpenAI API key: pass api_key, or set OPENAI_API_KEY.")
        self.model = model or DEFAULT_MODEL
        self.voice = voice or DEFAULT_VOICE
        self.language = language
        self.transcriber_model = transcriber
        self.reasoning = reasoning

    @staticmethod
    def available() -> bool:
        try:
            return importlib.util.find_spec("openai") is not None
        except ImportError:
            return False

    @property
    def voice_id(self) -> str:
        return f"openai-{self.model}-{self.voice}"

    def engine(self) -> OpenAIRealtime:
        return OpenAIRealtime(
            self.model,
            self.voice,
            self.language,
            self.api_key,
            transcription=self.transcriber_model,
            reasoning=self.reasoning,
        )

    def transcriber(self) -> OpenAITranscriber | None:
        if not self.transcriber_model:
            return None
        return OpenAITranscriber(self.transcriber_model, self.language, api_key=self.api_key)

    async def backchannel(self, engine: OpenAIRealtime) -> bytes | None:
        return await ask_for_backchannel(self.engine())


def _openai():
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError("OpenAI needs openai: pip install 'openai[realtime]'") from exc
    return openai


def _language(code: str | None) -> str | None:
    """ "en-US" -> "en": transcription takes the language alone."""
    return code.split("-")[0].lower() if code else None


def _transcription(model: str | None, language: str | None) -> dict[str, Any] | None:
    if not model:
        return None
    config: dict[str, Any] = {"model": model}
    if _language(language):
        key = "languages" if model == "gpt-live-transcribe" else "language"
        config[key] = [_language(language)] if key == "languages" else _language(language)
    return config


def _audio_format() -> dict[str, Any]:
    return {"type": "audio/pcm", "rate": API_RATE}


def session_config(
    instructions: str,
    tools: list[ToolSpec],
    voice: str,
    language: str | None,
    transcription: str | None,
    reasoning: str | None = None,
) -> dict[str, Any]:
    """The ``session.update`` body: our turns, audio both ways, our tools."""
    audio_in: dict[str, Any] = {"format": _audio_format(), "turn_detection": None}
    if _transcription(transcription, language):
        audio_in["transcription"] = _transcription(transcription, language)
    session: dict[str, Any] = {
        "type": "realtime",
        "instructions": instructions,
        "output_modalities": ["audio"],
        "audio": {"input": audio_in, "output": {"format": _audio_format(), "voice": voice}},
        "tools": [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in tools
        ],
        "tool_choice": "auto",
    }
    if reasoning:
        session["reasoning"] = {"effort": reasoning}
    return session


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class OpenAIRealtime:
    """The voice model, over one Realtime WebSocket session."""

    input_rate = 16000  # the microphone; sent on at 24 kHz
    output_rate = API_RATE

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        language: str | None = None,
        api_key: str | None = None,
        transcription: str | None = DEFAULT_TRANSCRIBER,
        reasoning: str | None = None,
    ) -> None:
        self.model = model
        self.voice = voice
        self.language = language
        self.api_key = api_key
        self.transcription = transcription
        self.reasoning = reasoning
        self._manager = None
        self._conn = None
        self._reader: asyncio.Task | None = None
        self._on_event: Callable[[EngineEvent], Any] | None = None
        self._up = Resampler(self.input_rate, API_RATE)
        self._active: str | None = None  # the response being made
        self._creating = False  # response.create sent, response.created not yet
        self._want_response = False  # a response waits for the current one to end
        self._cancelled: set[str] = set()
        self._audio_item: tuple[str, int] | None = None  # the latest reply audio
        self._audio_ms: dict[str, float] = {}  # how much audio each item has
        self._transcribed: set[str] = set()  # input items that sent words as deltas
        self._closing = False

    # ---------- connection ----------

    async def connect(
        self,
        instructions: str,
        tools: list[ToolSpec],
        on_event: Callable[[EngineEvent], Any],
    ) -> None:
        self._on_event = on_event
        client = _openai().AsyncOpenAI(api_key=self.api_key)
        self._manager = client.realtime.connect(model=self.model)
        self._conn = await self._manager.__aenter__()
        config = session_config(
            instructions, tools, self.voice, self.language, self.transcription, self.reasoning
        )
        await self._send({"type": "session.update", "session": config})
        self._reader = asyncio.create_task(self._read())

    async def _send(self, event: dict[str, Any]) -> None:
        await self._conn.send(event)

    async def _emit(self, event: EngineEvent) -> None:
        result = self._on_event(event) if self._on_event else None
        if asyncio.iscoroutine(result):
            await result

    async def _read(self) -> None:
        reason = "connection ended"
        try:
            async for event in self._conn:
                await self.handle(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the conversation
            reason = f"{type(exc).__name__}: {exc}"
        if not self._closing:
            await self._emit({"type": "closed", "reason": reason})

    # ---------- server events ----------

    async def handle(self, event: Any) -> None:
        """One server event, as the SDK's object or a plain dict."""
        kind = _get(event, "type")
        response_id = _get(event, "response_id")
        if kind == "response.created":
            self._creating = False
            self._active = _get(_get(event, "response"), "id")
        elif kind == "response.output_audio.delta":
            if response_id in self._cancelled:
                return
            pcm = base64.b64decode(_get(event, "delta") or "")
            item = _get(event, "item_id")
            self._audio_item = (item, _get(event, "content_index", 0) or 0)
            self._audio_ms[item] = self._audio_ms.get(item, 0.0) + len(pcm) / 2 / API_RATE * 1000
            await self._emit({"type": "audio", "pcm": pcm})
        elif kind == "response.output_audio_transcript.delta":
            if response_id not in self._cancelled:
                await self._emit({"type": "reply_transcript", "text": _get(event, "delta", "")})
        elif kind == "response.output_item.done":
            item = _get(event, "item")
            if _get(item, "type") == "function_call":
                try:
                    args = json.loads(_get(item, "arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                call = ToolCall(id=_get(item, "call_id"), name=_get(item, "name"), args=args)
                await self._emit({"type": "tool_call", "call": call})
        elif kind == "conversation.item.input_audio_transcription.delta":
            if _get(event, "delta"):
                self._transcribed.add(_get(event, "item_id"))
                await self._emit({"type": "user_transcript", "text": _get(event, "delta")})
        elif kind == "conversation.item.input_audio_transcription.completed":
            item = _get(event, "item_id")
            if item not in self._transcribed and _get(event, "transcript"):
                await self._emit({"type": "user_transcript", "text": _get(event, "transcript")})
            self._transcribed.discard(item)
        elif kind == "response.done":
            done_id = _get(_get(event, "response"), "id")
            self._active, self._creating = None, False
            if done_id in self._cancelled:
                self._cancelled.discard(done_id)
            else:
                await self._emit({"type": "reply_done"})
            if self._want_response:
                await self._create_response()
        elif kind == "error":
            error = _get(event, "error")
            code = _get(error, "code") or _get(error, "type") or "error"
            if code == "conversation_already_has_active_response":
                self._creating, self._want_response = False, True  # try again after it
            elif code not in _HARMLESS:
                await self._emit({"type": "error", "message": f"{code}: {_get(error, 'message')}"})

    # ---------- what the conversation sends ----------

    async def send_audio(self, pcm: bytes) -> None:
        audio = base64.b64encode(self._up(pcm)).decode()
        await self._send({"type": "input_audio_buffer.append", "audio": audio})

    async def _cancel(self) -> None:
        if self._active is not None and self._active not in self._cancelled:
            self._cancelled.add(self._active)
            await self._send({"type": "response.cancel", "response_id": self._active})

    async def reply_heard(self, ms: int) -> None:
        await self._cancel()
        if self._audio_item is None:
            return
        item, index = self._audio_item
        end = int(min(ms, self._audio_ms.get(item, ms)))
        await self._send(
            {
                "type": "conversation.item.truncate",
                "item_id": item,
                "content_index": index,
                "audio_end_ms": end,
            }
        )
        self._audio_item = None

    async def start_user_turn(self) -> None:
        await self._cancel()
        self._want_response = False
        await self._send({"type": "input_audio_buffer.clear"})

    async def end_user_turn(self) -> None:
        await self._send({"type": "input_audio_buffer.commit"})
        await self._request_response()

    async def say(self, text: str) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        await self._request_response()

    async def deliver_result(
        self, call: ToolCall, result: dict[str, Any], when: When = "silent"
    ) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call.id,
                    "output": json.dumps(result),
                },
            }
        )
        if when != "silent":
            await self._request_response()

    async def _request_response(self) -> None:
        if self._active is not None or self._creating:
            self._want_response = True  # after the one in progress
        else:
            await self._create_response()

    async def _create_response(self) -> None:
        self._want_response = False
        self._creating = True
        await self._send({"type": "response.create"})

    async def close(self) -> None:
        self._closing = True
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._manager is not None:
            with contextlib.suppress(Exception):
                await self._manager.__aexit__(None, None, None)
            self._manager = self._conn = None


class OpenAITranscriber:
    """Live words while the user talks, from a Realtime transcription session.

    Turn detection is off there too, so the stretch of speech is closed here: after
    0.6 s of quiet the audio is committed, which ends the text of that stretch.
    """

    input_rate = 16000
    quiet_ms = 600

    def __init__(
        self,
        model: str = DEFAULT_TRANSCRIBER,
        language: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.language = language
        self.api_key = api_key
        self._manager = None
        self._conn = None
        self._reader: asyncio.Task | None = None
        self._on_text: Callable[[str, bool], Any] | None = None
        self._up = Resampler(self.input_rate, API_RATE)
        self._vad = Vad()
        self._ms = 0.0
        self._heard_since: float | None = None  # speech in the buffer, not committed
        self._quiet_since: float | None = None
        self._text: dict[str, str] = {}
        self._closing = False
        self.alive = False

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None:
        self._on_text = on_text
        client = _openai().AsyncOpenAI(api_key=self.api_key)
        self._manager = client.realtime.connect(extra_query={"intent": "transcription"})
        self._conn = await self._manager.__aenter__()
        audio_in = {
            "format": _audio_format(),
            "transcription": _transcription(self.model, self.language),
            "turn_detection": None,
        }
        await self._conn.send(
            {
                "type": "session.update",
                "session": {"type": "transcription", "audio": {"input": audio_in}},
            }
        )
        self.alive = True
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        with contextlib.suppress(Exception):  # turns fall back to pauses alone
            async for event in self._conn:
                await self.handle(event)
        self.alive = False

    async def handle(self, event: Any) -> None:
        kind = _get(event, "type")
        item = _get(event, "item_id")
        if kind == "conversation.item.input_audio_transcription.delta":
            self._text[item] = self._text.get(item, "") + (_get(event, "delta") or "")
            await self._say(self._text[item], False)
        elif kind == "conversation.item.input_audio_transcription.completed":
            text = _get(event, "transcript") or self._text.get(item, "")
            self._text.pop(item, None)
            await self._say(text, True)

    async def _say(self, text: str, final: bool) -> None:
        result = self._on_text(text, final) if self._on_text else None
        if asyncio.iscoroutine(result):
            await result

    async def send_audio(self, pcm: bytes) -> None:
        if not self.alive:
            return
        audio = base64.b64encode(self._up(pcm)).decode()
        await self._conn.send({"type": "input_audio_buffer.append", "audio": audio})
        self._ms += len(pcm) / 2 / self.input_rate * 1000
        if self._vad.process(pcm, self._ms):
            self._heard_since = self._heard_since or self._ms
            self._quiet_since = None
        elif self._heard_since is not None:
            self._quiet_since = self._quiet_since or self._ms
            if self._ms - self._quiet_since >= self.quiet_ms:
                self._heard_since = self._quiet_since = None
                await self._conn.send({"type": "input_audio_buffer.commit"})

    async def close(self) -> None:
        self._closing = True
        self.alive = False
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._manager is not None:
            with contextlib.suppress(Exception):
                await self._manager.__aexit__(None, None, None)
            self._manager = self._conn = None
