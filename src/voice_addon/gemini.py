"""Gemini Live as the voice engine.

Install with ``pip install "voice-addon[gemini]"`` and set ``GEMINI_API_KEY``.

- Gemini's own activity detection is off. Our turn-taking sends
  ``activity_start`` / ``activity_end``, and ``activity_start`` cuts off a reply.
- Input and output transcription are on.
- Tools are declared ``NON_BLOCKING``, so the model keeps talking while a task runs.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any

from voice_addon.voice import EngineEvent, ToolCall, ToolSpec, When

DEFAULT_TRANSCRIBER = "gemini-transcribe-live-1"
DEFAULT_MODEL = "gemini-4-live"  # GA, async tools; gemini-live-1 is not open to every key

_SCHEDULING = {"now": "INTERRUPT", "when_idle": "WHEN_IDLE", "silent": "SILENT"}


def _genai():
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError('Gemini needs the extra: pip install "voice-addon[gemini]"') from exc
    return genai, types


def build_config(instructions: str, tools: list[ToolSpec], voice: str | None, language: str | None):
    _, types = _genai()
    speech = None
    if voice or language:
        speech = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
            if voice
            else None,
            language_code=language,
        )
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=instructions,
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t.name,
                        description=t.description,
                        parameters_json_schema=t.parameters,
                        behavior=types.Behavior.NON_BLOCKING,
                    )
                    for t in tools
                ]
            )
        ],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
        ),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        speech_config=speech,
    )


def translate(message: Any) -> list[EngineEvent]:
    """Turn one Gemini Live server message into our engine events."""
    events: list[EngineEvent] = []
    content = getattr(message, "server_content", None)
    if content is not None:
        if content.input_transcription and content.input_transcription.text:
            events.append({"type": "user_transcript", "text": content.input_transcription.text})
        if content.model_turn and content.model_turn.parts:
            for part in content.model_turn.parts:
                if part.inline_data and part.inline_data.data:
                    events.append({"type": "audio", "pcm": part.inline_data.data})
        if content.output_transcription and content.output_transcription.text:
            events.append({"type": "reply_transcript", "text": content.output_transcription.text})
        if content.interrupted:
            events.append({"type": "interrupted"})
        if content.turn_complete:
            events.append({"type": "reply_done"})
    tool_call = getattr(message, "tool_call", None)
    if tool_call is not None and tool_call.function_calls:
        for fc in tool_call.function_calls:
            events.append(
                {
                    "type": "tool_call",
                    "call": ToolCall(id=fc.id or "", name=fc.name or "", args=dict(fc.args or {})),
                }
            )
    go_away = getattr(message, "go_away", None)
    if go_away is not None:
        events.append({"type": "closed", "reason": f"server is closing ({go_away.time_left})"})
    return events


class GeminiLive:
    input_rate = 16000
    output_rate = 24000

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        voice: str | None = None,
        language: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.voice = voice
        self.language = language
        self.api_key = api_key
        self._session = None
        self._context = None
        self._reader: asyncio.Task | None = None

    async def connect(
        self,
        instructions: str,
        tools: list[ToolSpec],
        on_event: Callable[[EngineEvent], Any],
    ) -> None:
        client = _client(self.api_key)
        config = build_config(instructions, tools, self.voice, self.language)
        self._context = client.aio.live.connect(model=self.model, config=config)
        self._session = await self._context.__aenter__()
        self._reader = asyncio.create_task(self._read(on_event))

    async def _read(self, on_event: Callable[[EngineEvent], Any]) -> None:
        reason = "connection ended"
        try:
            while True:
                # receive() ends after each model turn, so it is called again.
                async for message in self._session.receive():
                    for event in translate(message):
                        result = on_event(event)
                        if asyncio.iscoroutine(result):
                            await result
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the conversation
            reason = f"{type(exc).__name__}: {exc}"
        result = on_event({"type": "closed", "reason": reason})
        if asyncio.iscoroutine(result):
            await result

    async def send_audio(self, pcm: bytes) -> None:
        _, types = _genai()
        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={self.input_rate}")
        )

    async def start_user_turn(self) -> None:
        _, types = _genai()
        await self._session.send_realtime_input(activity_start=types.ActivityStart())

    async def end_user_turn(self) -> None:
        _, types = _genai()
        await self._session.send_realtime_input(activity_end=types.ActivityEnd())

    async def say(self, text: str) -> None:
        await self._session.send_client_content(
            turns={"role": "user", "parts": [{"text": text}]}, turn_complete=True
        )

    async def deliver_result(
        self, call: ToolCall, result: dict[str, Any], when: When = "silent"
    ) -> None:
        _, types = _genai()
        await self._session.send_tool_response(
            function_responses=[
                types.FunctionResponse(
                    id=call.id,
                    name=call.name,
                    response=result,
                    scheduling=types.FunctionResponseScheduling(_SCHEDULING[when]),
                )
            ]
        )

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.__aexit__(None, None, None)
            self._context = None


def _client(api_key: str | None):
    genai, _ = _genai()
    # The Live API is served on v1beta; the SDK's default version gives HTTP 404.
    options = {"api_version": "v1beta"}
    return (
        genai.Client(api_key=api_key, http_options=options)
        if api_key
        else genai.Client(http_options=options)
    )


def translate_transcript(message: Any) -> tuple[str, bool] | None:
    """A transcriber message as (text so far, final), or None."""
    content = getattr(message, "server_content", None)
    if content is None:
        return None
    if content.input_transcription and content.input_transcription.text:
        return content.input_transcription.text, True
    interim = content.interim_input_transcription
    if interim and interim.text:
        return interim.text, False
    return None


class GeminiTranscriber:
    """Streaming transcription with a second Live session (checked 2026-12-18).

    ``gemini-transcribe-live-1`` sends the whole text of the current stretch of speech
    about every 250 ms, 0.3 to 0.5 s behind the voice, and a final text about a second
    after the speech stops. The voice engine itself only transcribes after the turn.
    """

    input_rate = 16000

    def __init__(self, model: str = DEFAULT_TRANSCRIBER, api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self._session = None
        self._context = None
        self._reader: asyncio.Task | None = None
        self.alive = False

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None:
        client = _client(self.api_key)
        self._context = client.aio.live.connect(
            model=self.model, config={"input_audio_transcription": {}}
        )
        self._session = await self._context.__aenter__()
        self.alive = True
        self._reader = asyncio.create_task(self._read(on_text))

    async def _read(self, on_text: Callable[[str, bool], Any]) -> None:
        try:
            while True:
                async for message in self._session.receive():
                    found = translate_transcript(message)
                    if found:
                        result = on_text(*found)
                        if asyncio.iscoroutine(result):
                            await result
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - turn-taking falls back to pauses alone
            self.alive = False

    async def send_audio(self, pcm: bytes) -> None:
        _, types = _genai()
        try:
            await self._session.send_realtime_input(
                audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={self.input_rate}")
            )
        except Exception:  # noqa: BLE001 - a dead transcriber must not stop the call
            self.alive = False

    async def close(self) -> None:
        self.alive = False
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.__aexit__(None, None, None)
            self._context = None
