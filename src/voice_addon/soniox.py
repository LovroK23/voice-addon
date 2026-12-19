"""Soniox: speech to text and text to speech, for a voice made of parts.

Install with ``pip install "voice-addon[soniox]"``. Both talk to Soniox's real-time
WebSocket APIs (docs read 2026-12-19); the key is passed in or read from
``SONIOX_API_KEY``, and sent with the connection, never in a message.

- ``SonioxSTT``: the live transcriber of a call (``stt-rt-v6``). Our turn-taking
  decides when a turn ends, so Soniox's endpoint detection stays off; when a turn
  ends the stretch is closed with ``finalize``, which makes its words final at once.
  It also notes the language it hears, so the voice answers in it.
- ``SonioxTTS``: the voice (``tts-rt-v2``). One connection per call, one stream per
  answer, text sent as the text model writes it.

``region``: ``"eu"``, ``"jp"`` or ``"in"`` for a project in that region (default:
the United States). A key works only in its project's region.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import json
import os
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

DEFAULT_STT_MODEL = "stt-rt-v6"
DEFAULT_TTS_MODEL = "tts-rt-v2"
DEFAULT_VOICE = "Adrian"
KEY_VARIABLES = ("SONIOX_API_KEY",)
KEEPALIVE_S = 15  # both APIs close a connection that is quiet for 20 to 40 s


def _key(api_key: str | None) -> str:
    key = api_key or os.environ.get("SONIOX_API_KEY")
    if not key:
        raise ValueError("No Soniox API key: pass api_key, or set SONIOX_API_KEY.")
    return key


def _host(service: str, region: str | None) -> str:
    region = (region or "").lower().strip()
    if region in ("", "us"):
        return f"{service}.soniox.com"
    if region not in ("eu", "jp", "in"):
        raise ValueError(f"Unknown Soniox region {region!r}: use eu, jp or in, or none.")
    return f"{service}.{region}.soniox.com"


def _language(code: str | None) -> str | None:
    """ "sl-SI" -> "sl": Soniox takes the language alone."""
    return code.split("-")[0].lower() if code else None


def _available() -> bool:
    try:
        return importlib.util.find_spec("websockets") is not None
    except ImportError:
        return False


async def _connect(url: str, key: str):
    try:
        from websockets.asyncio.client import connect
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError('Soniox needs websockets: pip install "voice-addon[soniox]"') from exc
    return await connect(url, additional_headers={"Authorization": f"Bearer {key}"})


def _error(message: dict[str, Any]) -> str | None:
    if message.get("error_code") or message.get("error_type"):
        kind = message.get("error_type") or message.get("error_code")
        return f"{kind}: {message.get('error_message', '')}".strip()
    return None


# ---------- speech to text ----------


class SonioxSTT:
    """Soniox speech to text (``voice.SpeechToText``).

    - ``language``: the language the user most likely speaks, such as ``sl-SI``; a hint,
      the user may speak another.
    - ``model``, ``region``, ``context``: the model, the project's region, and words
      or a short description of the subject, to recognise names and terms.
    """

    name = "soniox"
    key_variables = KEY_VARIABLES

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        language: str | None = None,
        region: str | None = None,
        context: str | None = None,
    ) -> None:
        self.api_key = _key(api_key)
        self.model = model or DEFAULT_STT_MODEL
        self.language = language
        self.region = region
        self.context = context
        _host("stt-rt", region)  # an unknown region says so now

    available = staticmethod(_available)

    def transcriber(self) -> SonioxTranscriber:
        return SonioxTranscriber(
            self.api_key, self.model, self.language, self.region, context=self.context
        )


def stt_config(
    model: str, language: str | None, context: str | None = None, rate: int = 16000
) -> dict[str, Any]:
    """The start request of a transcription stream."""
    config: dict[str, Any] = {
        "model": model,
        "audio_format": "pcm_s16le",
        "sample_rate": rate,
        "num_channels": 1,
        "enable_language_identification": True,
    }
    if _language(language):
        config["language_hints"] = [_language(language)]
    if context:
        config["context"] = {"text": context}
    return config


class SonioxTranscriber:
    """Live words from one Soniox stream (``voice.Transcriber``).

    ``on_text(text, final)`` gets the words of the current stretch: final ones and the
    guess that follows them, and ``final=True`` once ``finalize`` closed the stretch.
    """

    input_rate = 16000
    max_retries = 3
    retry_wait = 0.25  # seconds before the first new stream, doubled after each

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_STT_MODEL,
        language: str | None = None,
        region: str | None = None,
        context: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.hint = language
        self.region = region
        self.context = context
        self.language: str | None = None  # the language it last heard
        self.alive = True
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._on_text: Callable[[str, bool], Any] | None = None
        self._final = ""  # the final words of the current stretch
        self._guess = ""  # the words after them, not final yet
        self._sent = ""
        self._fatal = False  # a refused key or request: no use trying again
        self._waiting: list[asyncio.Future] = []  # finish() calls waiting for a stretch
        self._last_sent = 0.0

    async def connect(self, on_text: Callable[[str, bool], Any]) -> None:
        self._on_text = on_text
        await self._open()
        self._reader = asyncio.create_task(self._run())

    async def _open(self) -> None:
        url = f"wss://{_host('stt-rt', self.region)}/transcribe-websocket"
        self._ws = await _connect(url, self.api_key)
        await self._ws.send(json.dumps(stt_config(self.model, self.hint, self.context)))
        self._last_sent = asyncio.get_running_loop().time()

    async def send_audio(self, pcm: bytes) -> None:
        if self._ws is None or not self.alive or not pcm:
            return
        with contextlib.suppress(Exception):  # a lost connection is opened again
            await self._ws.send(pcm)
            self._last_sent = asyncio.get_running_loop().time()

    async def finalize(self) -> None:
        """Close the current stretch: its words come back final, then ``final=True``."""
        if self._ws is not None and self.alive:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"type": "finalize"}))

    async def finish(self, timeout: float = 0.8) -> str | None:
        """Close the current stretch and return its final words; None if they are late.

        The last word or two of a stretch are only a guess until it is closed, so a
        turn's words are read here, not from the guess.
        """
        closed = asyncio.get_running_loop().create_future()
        self._waiting.append(closed)
        await self.finalize()
        try:
            return await asyncio.wait_for(closed, timeout)
        except TimeoutError:
            return None
        finally:
            if closed in self._waiting:
                self._waiting.remove(closed)

    async def _run(self) -> None:
        """Read the stream; open a new one if it drops, up to ``max_retries`` in a row."""
        failures = 0
        while self.alive:
            keepalive = asyncio.create_task(self._keep_alive())
            heard = await self._read()
            keepalive.cancel()
            if not self.alive or self._fatal:
                break
            failures = 0 if heard else failures + 1
            if failures > self.max_retries:
                break
            await asyncio.sleep(min(2.0, self.retry_wait * 2**failures))
            try:
                self._final = self._guess = self._sent = ""
                await self._open()
            except Exception:  # noqa: BLE001 - tried again, or given up
                failures += 1
                if failures > self.max_retries:
                    break
        self.alive = False

    async def _keep_alive(self) -> None:
        """Soniox closes a stream that gets nothing for 20 s."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(1)
            if loop.time() - self._last_sent >= KEEPALIVE_S:
                with contextlib.suppress(Exception):
                    await self._ws.send(json.dumps({"type": "keepalive"}))
                    self._last_sent = loop.time()

    async def _read(self) -> bool:
        """Read one connection until it ends; whether it brought any words."""
        heard = False
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                message = json.loads(raw)
                heard = heard or bool(message.get("tokens"))
                await self.handle(message)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001, S110 - opened again by the caller
            pass
        return heard

    async def handle(self, message: dict[str, Any]) -> None:
        """One response of the stream."""
        if _error(message):
            # The server closes the stream after an error; a bad key or request stays bad.
            self._fatal = message.get("error_code") in (400, 401, 402, 403)
            return
        guess = ""
        closed = False
        for token in message.get("tokens") or []:
            text = token.get("text", "")
            if text in ("<fin>", "<end>"):
                closed = closed or token.get("is_final", True)
                continue
            if token.get("is_final"):
                self._final += text
                if token.get("language"):
                    self.language = token["language"]
            else:
                guess += text
        self._guess = guess
        if closed:
            text, self._final, self._guess, self._sent = self._final.strip(), "", "", ""
            waiting, self._waiting = self._waiting, []
            for future in waiting:
                if not future.done():
                    future.set_result(text)
            await self._say(text, True)
            return
        text = (self._final + self._guess).strip()
        if text and text != self._sent:
            self._sent = text
            await self._say(text, False)

    async def _say(self, text: str, final: bool) -> None:
        result = self._on_text(text, final) if self._on_text else None
        if asyncio.iscoroutine(result):
            await result

    async def close(self) -> None:
        self.alive = False
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None


# ---------- text to speech ----------


class SonioxTTS:
    """Soniox text to speech (``voice.TextToSpeech``).

    - ``voice``: a Soniox voice name or the id of a cloned voice (default ``Adrian``).
      Every voice speaks every language.
    - ``model``, ``region``, ``speed`` (0.7 to 1.3).
    """

    name = "soniox"
    key_variables = KEY_VARIABLES
    output_rate = 24000

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        region: str | None = None,
        speed: float | None = None,
    ) -> None:
        self.api_key = _key(api_key)
        self.model = model or DEFAULT_TTS_MODEL
        self.voice = voice or DEFAULT_VOICE
        self.region = region
        self.speed = speed
        _host("tts-rt", region)

    available = staticmethod(_available)

    @property
    def voice_id(self) -> str:
        return f"soniox-{self.model}-{self.voice}"

    def speech(self) -> SonioxSpeech:
        return SonioxSpeech(
            self.api_key, self.model, self.voice, self.region, self.output_rate, self.speed
        )


def tts_config(
    stream_id: str,
    model: str,
    voice: str,
    language: str | None,
    rate: int = 24000,
    speed: float | None = None,
) -> dict[str, Any]:
    """The configuration message that starts one stream."""
    config: dict[str, Any] = {
        "stream_id": stream_id,
        "model": model,
        "voice": voice,
        "language": _language(language) or "en",
        "audio_format": "pcm_s16le",
        "sample_rate": rate,
    }
    if speed:
        config["speed"] = speed
    return config


class SonioxSpeech:
    """One Soniox TTS connection for a call (``voice.Speech``); a stream per answer."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_TTS_MODEL,
        voice: str = DEFAULT_VOICE,
        region: str | None = None,
        rate: int = 24000,
        speed: float | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.region = region
        self.rate = rate
        self.speed = speed
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._keepalive: asyncio.Task | None = None
        self._streams: dict[str, asyncio.Queue[dict[str, Any] | None]] = {}

    async def connect(self) -> None:
        url = f"wss://{_host('tts-rt', self.region)}/tts-websocket"
        self._ws = await _connect(url, self.api_key)
        self._reader = asyncio.create_task(self._read())
        self._keepalive = asyncio.create_task(self._keep_alive())

    async def _reconnect(self) -> None:
        if self._keepalive is not None:
            self._keepalive.cancel()
        with contextlib.suppress(Exception):
            await self._ws.close()
        await self.connect()

    async def _keep_alive(self) -> None:
        while True:
            await asyncio.sleep(KEEPALIVE_S)
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"keep_alive": True}))

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                self.route(json.loads(raw))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001, S110 - every waiting stream learns it below
            pass
        for queue in self._streams.values():
            queue.put_nowait(None)

    def route(self, message: dict[str, Any]) -> None:
        """A server message to the stream it belongs to."""
        queue = self._streams.get(message.get("stream_id", ""))
        if queue is not None:
            queue.put_nowait(message)

    async def speak(
        self,
        text: AsyncIterator[str],
        on_audio: Callable[[bytes], Any],
        language: str | None = None,
    ) -> None:
        if self._ws is None:
            raise RuntimeError("Soniox TTS is not connected.")
        if self._reader is not None and self._reader.done():
            await self._reconnect()  # the connection dropped after the last answer
        stream_id = uuid.uuid4().hex
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        started = asyncio.Event()

        async def send() -> None:
            async for piece in text:
                if not piece:
                    continue
                if not started.is_set():
                    self._streams[stream_id] = queue
                    config = tts_config(
                        stream_id, self.model, self.voice, language, self.rate, self.speed
                    )
                    await self._ws.send(json.dumps(config))
                    started.set()
                await self._ws.send(
                    json.dumps({"stream_id": stream_id, "text": piece, "text_end": False})
                )
            if started.is_set():
                await self._ws.send(
                    json.dumps({"stream_id": stream_id, "text": "", "text_end": True})
                )

        def sent(task: asyncio.Task) -> None:
            if not task.cancelled() and task.exception() is not None:
                queue.put_nowait(
                    {"error_type": "send_failed", "error_message": str(task.exception())}
                )

        sender = asyncio.create_task(send())
        sender.add_done_callback(sent)
        try:
            # Audio is read while the text still streams in.
            waiting = asyncio.create_task(started.wait())
            await asyncio.wait({waiting, sender}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            if not started.is_set():
                await sender  # nothing to say, or the send failed
                return
            while True:
                message = await queue.get()
                if message is None:
                    raise RuntimeError("The Soniox TTS connection ended.")
                if _error(message):
                    raise RuntimeError(_error(message))
                if message.get("audio"):
                    result = on_audio(base64.b64decode(message["audio"]))
                    if asyncio.iscoroutine(result):
                        await result
                if message.get("terminated"):
                    return
        except asyncio.CancelledError:
            sender.cancel()
            if started.is_set():
                with contextlib.suppress(Exception):
                    await self._ws.send(json.dumps({"stream_id": stream_id, "cancel": True}))
            raise
        finally:
            sender.cancel()
            self._streams.pop(stream_id, None)

    async def close(self) -> None:
        for task in (self._keepalive, self._reader):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
