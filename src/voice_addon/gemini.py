"""The Gemini provider: Gemini Live as the voice engine, and live transcription.

Install with ``pip install "voice-addon[gemini]"``. ``Gemini`` is the provider object
(``voice.Provider``); the key is passed in or read from ``GEMINI_API_KEY``.

- Gemini's own activity detection is off. Our turn-taking sends
  ``activity_start`` / ``activity_end``, and ``activity_start`` cuts off a reply.
- Input and output transcription are on.
- Tools are declared ``NON_BLOCKING``, so the model keeps talking while a task runs.
- Context window compression and session resumption keep a call going past the
  limits of one connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import uuid
from collections.abc import Callable
from typing import Any

from voice_addon.backchannel import ask_for_backchannel
from voice_addon.voice import EngineEvent, ToolCall, ToolSpec, When

DEFAULT_TRANSCRIBER = "gemini-transcribe-live-1"
DEFAULT_MODEL = "gemini-4-live"  # GA, async tools; gemini-live-1 is not open to every key

_SCHEDULING = {"now": "INTERRUPT", "when_idle": "WHEN_IDLE", "silent": "SILENT"}


class Gemini:
    """The Gemini provider, registered as ``gemini``.

    - ``api_key``: without it, ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
    - ``model``, ``voice``, ``language``: the Live model, its voice and language code.
    - ``transcriber``: the live transcription model for turn-taking, ``None`` for none.
    """

    name = "gemini"
    key_variables = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        transcriber: str | None = DEFAULT_TRANSCRIBER,
    ) -> None:
        self.api_key = api_key or next(
            (os.environ[name] for name in self.key_variables if os.environ.get(name)), None
        )
        if not self.api_key:
            raise ValueError("No Gemini API key: pass api_key, or set GEMINI_API_KEY.")
        self.model = model or DEFAULT_MODEL
        self.voice = voice
        self.language = language
        self.transcriber_model = transcriber

    @staticmethod
    def available() -> bool:
        try:
            return importlib.util.find_spec("google.genai") is not None
        except ImportError:
            return False

    @property
    def voice_id(self) -> str:
        return f"gemini-{self.model}-{self.voice or 'default'}"

    def engine(self) -> GeminiLive:
        return GeminiLive(self.model, self.voice, self.language, self.api_key)

    def transcriber(self) -> GeminiTranscriber | None:
        if not self.transcriber_model:
            return None
        return GeminiTranscriber(self.transcriber_model, api_key=self.api_key)

    async def backchannel(self, engine: GeminiLive) -> bytes | None:
        return await ask_for_backchannel(self.engine())


def _genai():
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError("Gemini needs google-genai: pip install google-genai") from exc
    return genai, types


def build_config(
    instructions: str,
    tools: list[ToolSpec],
    voice: str | None,
    language: str | None,
    handle: str | None = None,
):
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
        # Lets the session go on over a new connection (see GeminiLive).
        session_resumption=types.SessionResumptionConfig(handle=handle),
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
    return events


class GeminiLive:
    """The voice model, over one Live session that survives reconnects.

    A Live connection lasts about ten minutes. Before it ends the server sends
    ``go_away``; the session lives on and is picked up again on a new connection with
    the latest resumption handle. That is done between replies, so no reply is cut.
    """

    input_rate = 16000
    output_rate = 24000
    max_retries = 3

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
        self._on_event: Callable[[EngineEvent], Any] | None = None
        self._setup: tuple[str, list[ToolSpec]] = ("", [])
        self._handle: str | None = None  # the latest session resumption handle
        self._in_activity = False  # activity_start sent, activity_end not yet
        self._mid_reply = False  # the model is sending a reply
        self._switch_by: float | None = None  # go_away came: switch before this time
        self._switching = False
        self._ready = asyncio.Event()  # not switching connections
        self._ready.set()
        self._closing = False

    async def connect(
        self,
        instructions: str,
        tools: list[ToolSpec],
        on_event: Callable[[EngineEvent], Any],
    ) -> None:
        self._on_event = on_event
        self._setup = (instructions, tools)
        self._context, self._session = await self._open(None)
        self._reader = asyncio.create_task(self._read(self._session))

    async def _open(self, handle: str | None) -> tuple[Any, Any]:
        client = _client(self.api_key)
        config = build_config(*self._setup, self.voice, self.language, handle=handle)
        context = client.aio.live.connect(model=self.model, config=config)
        return context, await context.__aenter__()

    async def _emit(self, event: EngineEvent) -> None:
        result = self._on_event(event) if self._on_event else None
        if asyncio.iscoroutine(result):
            await result

    async def _read(self, session: Any) -> None:
        reason = "connection ended"
        try:
            while True:
                # receive() ends after each model turn, so it is called again.
                async for message in session.receive():
                    await self._handle_message(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the conversation
            reason = f"{type(exc).__name__}: {exc}"
        if session is not self._session or self._closing:
            return  # an old connection after a switch
        if self._handle and await self._switch():
            return
        await self._emit({"type": "closed", "reason": reason})

    async def _handle_message(self, message: Any) -> None:
        update = getattr(message, "session_resumption_update", None)
        if update is not None and update.resumable and update.new_handle:
            self._handle = update.new_handle
        go_away = getattr(message, "go_away", None)
        if go_away is not None:
            left = _seconds(go_away.time_left, default=5.0)
            self._switch_by = asyncio.get_running_loop().time() + max(left - 1.0, 0.0)
        for event in translate(message):
            if event["type"] == "audio":
                self._mid_reply = True
            elif event["type"] in ("reply_done", "interrupted"):
                self._mid_reply = False
            await self._emit(event)
        if self._switch_by is not None and self._should_switch():
            asyncio.create_task(self._switch())

    def _should_switch(self) -> bool:
        late = asyncio.get_running_loop().time() >= (self._switch_by or 0)
        return not self._switching and (not self._mid_reply or late)

    async def _switch(self) -> bool:
        """Move the session to a new connection. True if it worked.

        The server refuses to resume a session that is still connected, so the old
        connection is closed first. Audio in the gap is dropped; notes and tool results
        wait for the new connection.
        """
        if self._switching or self._closing:
            return True
        self._switching = True
        self._ready.clear()
        try:
            old_context, old_reader = self._context, self._reader
            if old_reader is not None and old_reader is not asyncio.current_task():
                old_reader.cancel()
            if old_context is not None:
                with contextlib.suppress(Exception):
                    await old_context.__aexit__(None, None, None)
            for attempt in range(self.max_retries):
                try:
                    self._context, self._session = await self._open(self._handle)
                    break
                except Exception:  # noqa: BLE001 - try again, then give up
                    await asyncio.sleep(0.5 * (attempt + 1))
            else:
                return False
            self._switch_by = None
            self._mid_reply = False
            self._reader = asyncio.create_task(self._read(self._session))
            self._switching = False
            self._ready.set()
            if self._in_activity:  # the user is talking: open the turn again here
                await self.start_user_turn()
            await self._emit({"type": "reconnected"})
            return True
        finally:
            self._switching = False
            self._ready.set()

    async def _send(self, **kw: Any) -> None:
        try:
            await self._session.send_realtime_input(**kw)
        except Exception:  # while switching, a frame or two may be lost
            if not self._switching:
                raise

    async def send_audio(self, pcm: bytes) -> None:
        _, types = _genai()
        if self._switch_by is not None and self._should_switch():
            asyncio.create_task(self._switch())
        await self._send(audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={self.input_rate}"))

    async def start_user_turn(self) -> None:
        _, types = _genai()
        self._in_activity = True
        await self._send(activity_start=types.ActivityStart())

    async def end_user_turn(self) -> None:
        _, types = _genai()
        self._in_activity = False
        await self._send(activity_end=types.ActivityEnd())

    async def say(self, text: str) -> None:
        await self._ready.wait()
        await self._session.send_client_content(
            turns={"role": "user", "parts": [{"text": text}]}, turn_complete=True
        )

    async def deliver_result(
        self, call: ToolCall, result: dict[str, Any], when: When = "silent"
    ) -> None:
        _, types = _genai()
        await self._ready.wait()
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
        self._closing = True
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.__aexit__(None, None, None)
            self._context = None


def _seconds(value: Any, default: float) -> float:
    """A duration from the API ("12s", "1.5s", a timedelta or a number) in seconds."""
    if value is None:
        return default
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    try:
        return float(str(value).rstrip("s"))
    except ValueError:
        return default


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
    max_retries = 3

    def __init__(self, model: str = DEFAULT_TRANSCRIBER, api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self._session = None
        self._context = None
        self._reader: asyncio.Task | None = None
        self._on_text: Callable[[str, bool], Any] | None = None
        self._reconnecting = False
        self._closing = False
        self.alive = False

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None:
        self._on_text = on_text
        self._context, self._session = await self._open()
        self.alive = True
        self._reader = asyncio.create_task(self._read(self._session))

    async def _open(self) -> tuple[Any, Any]:
        client = _client(self.api_key)
        context = client.aio.live.connect(
            model=self.model, config={"input_audio_transcription": {}}
        )
        return context, await context.__aenter__()

    async def _read(self, session: Any) -> None:
        try:
            while True:
                async for message in session.receive():
                    if getattr(message, "go_away", None) is not None:
                        asyncio.create_task(self._reconnect())  # nothing to carry over
                    found = translate_transcript(message)
                    if found and self._on_text is not None:
                        result = self._on_text(*found)
                        if asyncio.iscoroutine(result):
                            await result
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001, S110 - reconnect below, or fall back to pauses
            pass
        if session is self._session and not self._closing:
            await self._reconnect()

    async def _reconnect(self) -> None:
        if self._reconnecting or self._closing:
            return
        self._reconnecting = True
        try:
            for attempt in range(self.max_retries):
                try:
                    context, session = await self._open()
                    break
                except Exception:  # noqa: BLE001 - try again, then give up
                    await asyncio.sleep(0.5 * (attempt + 1))
            else:
                self.alive = False  # turn-taking falls back to pauses alone
                return
            old_context, old_reader = self._context, self._reader
            self._context, self._session = context, session
            self._reader = asyncio.create_task(self._read(session))
            if old_reader is not None and old_reader is not asyncio.current_task():
                old_reader.cancel()
            if old_context is not None:
                with contextlib.suppress(Exception):
                    await old_context.__aexit__(None, None, None)
        finally:
            self._reconnecting = False

    async def send_audio(self, pcm: bytes) -> None:
        if self._reconnecting:
            return  # a moment of audio is lost while the connection is renewed
        _, types = _genai()
        try:
            await self._session.send_realtime_input(
                audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={self.input_rate}")
            )
        except Exception:  # noqa: BLE001 - a broken connection must not stop the call
            asyncio.create_task(self._reconnect())

    async def close(self) -> None:
        self._closing = True
        self.alive = False
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.__aexit__(None, None, None)
            self._context = None


# ---------- the text model of a voice made of parts ----------

DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"


class GeminiChat:
    """A Gemini text model for a voice made of parts (``voice.ChatModel``).

    - ``api_key``: without it, ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
    - ``model``: a fast text model (default ``gemini-3.5-flash-lite``).
    - ``thinking``: the thinking level, such as ``"minimal"`` (default) or ``"low"``;
      ``None`` for the model's own.
    """

    name = "gemini"
    key_variables = Gemini.key_variables

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        thinking: str | None = "minimal",
    ) -> None:
        self.api_key = api_key or next(
            (os.environ[name] for name in self.key_variables if os.environ.get(name)), None
        )
        if not self.api_key:
            raise ValueError("No Gemini API key: pass api_key, or set GEMINI_API_KEY.")
        self.model = model or DEFAULT_CHAT_MODEL
        self.thinking = thinking
        self._client = None
        # Gemini wants each function call back with the signature it came with.
        self._signatures: dict[str, bytes] = {}

    available = staticmethod(Gemini.available)

    def _get_client(self):
        if self._client is None:
            genai, _ = _genai()
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def config(self, instructions: str, tools: list[ToolSpec]):
        _, types = _genai()
        options: dict[str, Any] = {"system_instruction": instructions}
        if tools:
            options["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            options["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        if self.thinking:
            options["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking)
        return types.GenerateContentConfig(**options)

    def contents(self, messages: list[dict[str, Any]]) -> list:
        """Our messages as Gemini contents; tool results go back as the user's turn."""
        _, types = _genai()
        contents: list = []

        def add(role: str, part) -> None:
            if contents and contents[-1].role == role:
                contents[-1].parts.append(part)
            else:
                contents.append(types.Content(role=role, parts=[part]))

        for message in messages:
            role = message["role"]
            if role == "user":
                add("user", types.Part(text=message["text"]))
            elif role == "assistant":
                if message.get("text"):
                    add("model", types.Part(text=message["text"]))
                for call in message.get("calls") or []:
                    add(
                        "model",
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call.id, name=call.name, args=call.args
                            ),
                            thought_signature=self._signatures.get(call.id),
                        ),
                    )
            elif role == "tool":
                call = message["call"]
                add(
                    "user",
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=message["result"]
                        )
                    ),
                )
        return contents

    async def reply(self, instructions: str, messages: list[dict[str, Any]], tools: list[ToolSpec]):
        stream = await self._get_client().aio.models.generate_content_stream(
            model=self.model,
            contents=self.contents(messages),
            config=self.config(instructions, tools),
        )
        async for chunk in stream:
            for event in self.events(chunk):
                yield event

    def events(self, chunk: Any) -> list[dict[str, Any]]:
        """One streamed chunk as our chat events."""
        events: list[dict[str, Any]] = []
        for candidate in getattr(chunk, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "thought", False):
                    continue
                if part.function_call is not None:
                    fc = part.function_call
                    call = ToolCall(
                        id=fc.id or f"call-{uuid.uuid4().hex[:12]}",
                        name=fc.name or "",
                        args=dict(fc.args or {}),
                    )
                    if getattr(part, "thought_signature", None):
                        self._signatures[call.id] = part.thought_signature
                    events.append({"type": "tool_call", "call": call})
                elif part.text:
                    events.append({"type": "text", "text": part.text})
        return events
