"""A voice made of parts: speech to text, a text model, and text to speech.

``Cascade`` is a provider (``voice.Provider``) put together from three adapters, so
any mix works, for example one company's speech recognition, another's text model and
a third one's voice:

    Cascade(stt=SomeSTT(api_key=...), chat=SomeChat(api_key=...), tts=SomeTTS(api_key=...))

How it fits the core, which owns the conversation either way:

- The speech-to-text stream is the call's live transcriber. Turn-taking already reads
  its words; when a turn ends, the conversation hands the turn's words to the engine
  (``takes_turn_text``), which closes the transcriber's stretch (``finish``) and
  answers its final words, since the last word or two are often still a guess.
- The engine (``CascadeEngine``) keeps the conversation as text. On each turn, note or
  tool result it asks the text model for an answer, streams the answer's text into
  text to speech as it comes, and reports audio, words and tool calls as any voice
  engine does. One answer at a time; a request during one waits for it.
- A barge-in cancels the answer and keeps only the part of it the user heard.

No provider is named here: the parts come from their adapters.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from voice_addon.voice import (
    ChatModel,
    EngineEvent,
    SpeechToText,
    TextToSpeech,
    ToolCall,
    ToolSpec,
    Transcriber,
    When,
)

MAX_MESSAGES = 80  # the conversation kept for the text model, newest last
FINISH_WAIT_S = 0.8  # how long a turn waits for the transcriber's final words
BACKCHANNEL_TEXT = "Mhm."


class Cascade:
    """A provider made of parts: ``stt``, ``chat`` and ``tts``.

    - ``language``: a language code such as ``sl-SI``, for speech when the transcriber
      has not heard one yet (default: English).
    """

    def __init__(
        self,
        *,
        stt: SpeechToText,
        chat: ChatModel,
        tts: TextToSpeech,
        language: str | None = None,
    ) -> None:
        self.stt = stt
        self.chat = chat
        self.tts = tts
        self.language = language
        self.name = f"{stt.name}+{chat.name}+{tts.name}"
        variables = (*stt.key_variables, *chat.key_variables, *tts.key_variables)
        self.key_variables = tuple(dict.fromkeys(variables))

    @property
    def voice_id(self) -> str:
        return f"cascade-{self.tts.voice_id}"

    def transcriber(self) -> Transcriber:
        """A transcriber of its own; a call uses the one its engine was made with."""
        return self.stt.transcriber()

    def engine(self) -> CascadeEngine:
        """A call's engine, with the call's own transcriber (``own_transcriber``).

        The pair is made together so that two calls on one ``Cascade`` never read each
        other's words.
        """
        return CascadeEngine(
            self.chat, self.tts, transcriber=self.stt.transcriber(), language=self.language
        )

    async def backchannel(self, engine: CascadeEngine) -> bytes | None:
        """The "mm-hm", said by the call's own voice."""
        speech = self.tts.speech()
        audio = bytearray()
        try:
            await speech.connect()
            await asyncio.wait_for(
                speech.speak(_text([BACKCHANNEL_TEXT]), audio.extend, engine.speech_language()), 10
            )
        finally:
            await speech.close()
        return bytes(audio) or None


def _unheard(message: dict[str, Any]) -> bool:
    return message["role"] == "assistant" and not message["text"] and not message["calls"]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


async def _text(pieces: list[str]) -> AsyncIterator[str]:
    for piece in pieces:
        yield piece


async def _until_none(queue: asyncio.Queue[str | None]) -> AsyncIterator[str]:
    while (piece := await queue.get()) is not None:
        yield piece


class CascadeEngine:
    """The voice engine of a voice made of parts (``voice.VoiceEngine``)."""

    takes_turn_text = True
    input_rate = 16000

    def __init__(
        self,
        chat: ChatModel,
        tts: TextToSpeech,
        transcriber: Transcriber | None = None,
        language: str | None = None,
    ) -> None:
        self.chat = chat
        self.own_transcriber = transcriber
        self.tts = tts
        self.output_rate = tts.output_rate
        self.language = language
        self.speech = tts.speech()
        self.messages: list[dict[str, Any]] = []  # the conversation, as the text model gets it
        self.results: dict[str, dict[str, Any]] = {}  # tool results by call id
        self._instructions = ""
        self._tools: list[ToolSpec] = []
        self._on_event: Callable[[EngineEvent], Any] | None = None
        self._task: asyncio.Task | None = None
        self._wanted = False  # an answer is asked for
        self._reply: dict[str, Any] | None = None  # the answer being made
        self._last: dict[str, Any] | None = None  # the latest answer, still playing maybe
        self._said: str | None = None  # the user's words, reported with the next answer

    # ---------- VoiceEngine ----------

    async def connect(
        self,
        instructions: str,
        tools: list[ToolSpec],
        on_event: Callable[[EngineEvent], Any],
    ) -> None:
        self._instructions = instructions
        self._tools = tools
        self._on_event = on_event
        await self.speech.connect()

    async def send_audio(self, pcm: bytes) -> None:
        """Not needed: the words come from the transcriber."""

    async def start_user_turn(self) -> None:
        reply = self._reply
        await self._stop()
        if reply is not None and not reply["audio_ms"]:
            reply["text"] = ""  # cut off before a word of it was heard

    async def end_user_turn(self, text: str = "") -> None:
        text = await self._final_words(text.strip())
        if not text:
            # Nothing was heard: there is nothing to answer.
            await self._emit({"type": "reply_done"})
            return
        self._add_turn(text)
        self._said = text
        self._ask()

    def _add_turn(self, text: str) -> None:
        """A turn, or the rest of one whose answer was dropped before it was heard.

        An early answer is asked for at a pause; if the user goes on, the answer is
        dropped and the whole turn comes again, from its start.
        """
        messages = self.messages
        last = len(messages) - 1
        if last >= 0 and _unheard(messages[last]):
            last -= 1
        if last >= 0 and messages[last]["role"] == "user" and messages[last].get("turn"):
            before = _words(messages[last]["text"])
            if before and _words(text)[: len(before)] == before:
                del messages[last:]
        self._add({"role": "user", "text": text, "turn": True})

    async def _final_words(self, guess: str) -> str:
        """The turn's words once the transcriber has made them final.

        The guess may end a word or two early ("what is two plus"). The final words are
        those of the transcriber's whole stretch, which may also hold a word said over
        the assistant before the turn began, so they are taken only when they hold the
        guess's start.
        """
        finish = getattr(self.own_transcriber, "finish", None)
        if not callable(finish):
            return guess
        final = ((await finish(FINISH_WAIT_S)) or "").strip()
        if not final:
            return guess
        if not guess or _words(guess)[:2] == _words(final)[:2]:
            return final
        start = _words(guess)[0]
        words = final.split()
        for i, word in enumerate(words):
            if _words(word)[:1] == [start]:
                return " ".join(words[i:])
        return guess

    async def say(self, text: str) -> None:
        self._add({"role": "user", "text": text})
        self._ask()

    async def deliver_result(
        self, call: ToolCall, result: dict[str, Any], when: When = "silent"
    ) -> None:
        self.results[call.id] = result
        if when != "silent":
            self._ask()

    async def reply_heard(self, ms: int) -> None:
        """The user cut the answer off after ``ms`` of it: keep only that much.

        Speech is made faster than it is played, so the answer may be done here while
        the user still hears it.
        """
        reply = self._last
        await self._stop()
        if reply is None or not reply.get("audio_ms"):
            return
        heard = max(0.0, min(1.0, ms / reply["audio_ms"]))
        if heard >= 1:
            return
        text = reply["text"][: int(len(reply["text"]) * heard)].rstrip()
        reply["text"] = f"{text}…" if text else ""

    async def close(self) -> None:
        await self._stop()
        await self.speech.close()

    def speech_language(self) -> str | None:
        """The language the transcriber last heard, else the one it was given."""
        return getattr(self.own_transcriber, "language", None) or self.language

    # ---------- answers ----------

    def _add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        excess = len(self.messages) - MAX_MESSAGES
        if excess > 0:
            del self.messages[:excess]
            while self.messages and self.messages[0]["role"] != "user":
                del self.messages[0]  # never start on an answer without its question

    def history(self) -> list[dict[str, Any]]:
        """The conversation for the text model: each tool's result right after its call.

        A result that has not come yet reads as pending, so the text model never sees
        a call without an answer.
        """
        out: list[dict[str, Any]] = []
        for message in self.messages:
            if message["role"] == "user":
                out.append({"role": "user", "text": message["text"]})
                continue
            if message["role"] != "assistant":
                out.append(message)
                continue
            if not message["text"] and not message["calls"]:
                continue
            out.append({"role": "assistant", "text": message["text"], "calls": message["calls"]})
            for call in message["calls"]:
                result = self.results.get(call.id, {"status": "pending"})
                out.append({"role": "tool", "call": call, "result": result})
        return out

    def _ask(self) -> None:
        self._wanted = True
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._answers())

    async def _answers(self) -> None:
        while self._wanted:
            self._wanted = False
            await asyncio.sleep(0)  # results of several calls go into one answer
            await self._answer()

    async def _answer(self) -> None:
        reply: dict[str, Any] = {"role": "assistant", "text": "", "calls": [], "audio_ms": 0.0}
        self._reply = self._last = reply
        self._add(reply)
        if self._said is not None:
            said, self._said = self._said, None
            await self._emit({"type": "user_transcript", "text": said, "whole": True})
        pieces: asyncio.Queue[str | None] = asyncio.Queue()

        async def audio(pcm: bytes) -> None:
            reply["audio_ms"] += len(pcm) / 2 / self.output_rate * 1000
            await self._emit({"type": "audio", "pcm": pcm})

        speaking = asyncio.create_task(
            self.speech.speak(_until_none(pieces), audio, self.speech_language())
        )
        try:
            history = self.history()
            async for event in self.chat.reply(self._instructions, history, self._tools):
                if event["type"] == "text" and event.get("text"):
                    reply["text"] += event["text"]
                    pieces.put_nowait(event["text"])
                    await self._emit({"type": "reply_transcript", "text": event["text"]})
                elif event["type"] == "tool_call":
                    reply["calls"].append(event["call"])
                    await self._emit({"type": "tool_call", "call": event["call"]})
            pieces.put_nowait(None)
            await speaking
        except asyncio.CancelledError:
            speaking.cancel()
            raise
        except Exception as exc:  # noqa: BLE001 - reported, the call goes on
            speaking.cancel()
            await self._emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await speaking
            if self._reply is reply:
                self._reply = None
            # A cancelled answer ends too, or the next one would be added to it.
            await self._emit({"type": "reply_done"})

    async def _stop(self) -> None:
        """Drop the answer being made, and any that was asked for."""
        self._wanted = False
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _emit(self, event: EngineEvent) -> None:
        result = self._on_event(event) if self._on_event else None
        if asyncio.iscoroutine(result):
            await result
