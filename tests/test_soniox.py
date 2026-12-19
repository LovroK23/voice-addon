import asyncio
import base64
import json

import pytest

from voice_addon import soniox
from voice_addon.soniox import (
    SonioxSpeech,
    SonioxSTT,
    SonioxTranscriber,
    SonioxTTS,
    stt_config,
    tts_config,
)


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=10))


def test_keys_come_from_the_caller_or_the_environment(monkeypatch):
    monkeypatch.delenv("SONIOX_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SONIOX_API_KEY"):
        SonioxSTT()
    monkeypatch.setenv("SONIOX_API_KEY", "from-env")
    assert SonioxTTS().api_key == "from-env"
    assert SonioxSTT(api_key="given").api_key == "given"


def test_regions_pick_the_host():
    assert soniox._host("stt-rt", None) == "stt-rt.soniox.com"
    assert soniox._host("tts-rt", "EU") == "tts-rt.eu.soniox.com"
    with pytest.raises(ValueError, match="region"):
        SonioxSTT(api_key="k", region="mars")


def test_the_stt_start_request():
    config = stt_config("stt-rt-v6", "sl-SI", context="Invoices and orders")
    assert config == {
        "model": "stt-rt-v6",
        "audio_format": "pcm_s16le",
        "sample_rate": 16000,
        "num_channels": 1,
        "enable_language_identification": True,
        "language_hints": ["sl"],
        "context": {"text": "Invoices and orders"},
    }
    assert "language_hints" not in stt_config("stt-rt-v6", None)


def test_the_tts_stream_config():
    config = tts_config("s1", "tts-rt-v2", "Adrian", "sl-SI", 24000, speed=1.1)
    assert config == {
        "stream_id": "s1",
        "model": "tts-rt-v2",
        "voice": "Adrian",
        "language": "sl",
        "audio_format": "pcm_s16le",
        "sample_rate": 24000,
        "speed": 1.1,
    }
    assert tts_config("s1", "m", "v", None)["language"] == "en"


def tokens(*pieces):
    return {"tokens": [{"text": t, "is_final": f, **extra} for t, f, extra in pieces]}


def test_the_transcriber_reports_the_stretch_so_far_and_its_end():
    async def go():
        heard = []
        t = SonioxTranscriber("k")
        t._on_text = lambda text, final: heard.append((text, final))
        await t.handle(tokens(("Kaj", False, {})))
        await t.handle(tokens(("Kaj", True, {"language": "sl"}), (" je", False, {})))
        await t.handle(tokens((" je", True, {}), (" novega", False, {})))
        await t.handle(tokens((" je", False, {})))  # a guess taken back
        await t.handle(tokens((" novega?", True, {}), ("<fin>", True, {})))
        await t.handle(tokens(("Hvala", False, {})))
        assert heard == [
            ("Kaj", False),
            ("Kaj je", False),
            ("Kaj je novega", False),
            ("Kaj je je", False),
            ("Kaj je novega?", True),
            ("Hvala", False),
        ]
        assert t.language == "sl"

    run(go())


def test_finish_returns_the_closed_stretch():
    async def go():
        t = SonioxTranscriber("k")
        t._on_text = lambda text, final: None
        sent = []
        t._ws = type("WS", (), {"send": staticmethod(_record(sent))})()
        await t.handle(tokens(("Koliko je dve plus", True, {}), (" dve", False, {})))
        waiting = asyncio.create_task(t.finish(1))
        await asyncio.sleep(0)
        assert json.loads(sent[-1]) == {"type": "finalize"}
        await t.handle(tokens((" dve?", True, {}), ("<fin>", True, {})))
        assert await waiting == "Koliko je dve plus dve?"
        assert await t.finish(0.01) is None  # nothing came back in time

    run(go())


def _record(sent):
    async def send(data):
        sent.append(data)

    return send


def test_the_transcriber_does_not_repeat_itself_and_gives_up_on_a_bad_key():
    async def go():
        heard = []
        t = SonioxTranscriber("k")
        t._on_text = lambda text, final: heard.append(text)
        await t.handle(tokens(("Hi", False, {})))
        await t.handle(tokens(("Hi", False, {})))
        assert heard == ["Hi"] and t.alive
        await t.handle({"tokens": [], "error_code": 408, "error_type": "request_timeout"})
        assert not t._fatal  # a timeout is tried again
        await t.handle({"error_code": 401, "error_type": "unauthenticated"})
        assert t._fatal

    run(go())


class FakeSocket:
    """A TTS connection that answers each finished stream with two audio chunks."""

    def __init__(self, fail_with=None):
        self.sent = []
        self.speech = None
        self.fail_with = fail_with

    async def send(self, raw):
        message = json.loads(raw)
        self.sent.append(message)
        if message.get("text_end"):
            sid = message["stream_id"]
            asyncio.get_running_loop().call_soon(self._answer, sid)

    def _answer(self, sid):
        if self.fail_with:
            self.speech.route({"stream_id": sid, "error_type": self.fail_with})
            self.speech.route({"stream_id": sid, "terminated": True})
            return
        for chunk in (b"\x01\x00", b"\x02\x00"):
            audio = base64.b64encode(chunk).decode()
            self.speech.route({"stream_id": sid, "audio": audio, "audio_end": chunk == b"\x02\x00"})
        self.speech.route({"stream_id": sid, "terminated": True})

    async def close(self):
        pass


async def pieces(*texts, wait=None):
    for text in texts:
        if wait is not None:
            await wait.wait()
        yield text


def connected(socket):
    speech = SonioxSpeech("k", voice="Adrian")
    speech._ws = socket
    socket.speech = speech
    return speech


def test_speech_streams_the_text_and_returns_the_audio():
    async def go():
        socket = FakeSocket()
        speech = connected(socket)
        audio = bytearray()
        await speech.speak(pieces("Dober ", "dan."), audio.extend, "sl-SI")
        assert bytes(audio) == b"\x01\x00\x02\x00"
        config, *texts = socket.sent
        assert config["voice"] == "Adrian" and config["language"] == "sl"
        assert [m["text"] for m in texts] == ["Dober ", "dan.", ""]
        assert texts[-1]["text_end"] is True
        assert {m["stream_id"] for m in socket.sent} == {config["stream_id"]}
        assert speech._streams == {}

    run(go())


def test_speech_with_nothing_to_say_opens_no_stream():
    async def go():
        socket = FakeSocket()
        await connected(socket).speak(pieces("", ""), lambda pcm: None)
        assert socket.sent == []

    run(go())


def test_a_stream_error_is_raised():
    async def go():
        speech = connected(FakeSocket(fail_with="invalid_request"))
        with pytest.raises(RuntimeError, match="invalid_request"):
            await speech.speak(pieces("Hi."), lambda pcm: None)

    run(go())


def test_cancelling_speech_cancels_the_stream():
    async def go():
        socket = FakeSocket()
        speech = connected(socket)
        never = asyncio.Event()

        async def text():
            yield "A long "
            await never.wait()
            yield "answer."

        task = asyncio.create_task(speech.speak(text(), lambda pcm: None))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert socket.sent[-1] == {"stream_id": socket.sent[0]["stream_id"], "cancel": True}

    run(go())


def test_a_lost_connection_ends_waiting_speech():
    async def go():
        socket = FakeSocket()
        socket._answer = lambda sid: socket.speech._streams[sid].put_nowait(None)
        with pytest.raises(RuntimeError, match="ended"):
            await connected(socket).speak(pieces("Hi."), lambda pcm: None)

    run(go())


def test_speech_opens_a_new_connection_after_a_drop(monkeypatch):
    async def go():
        sockets = []

        async def fake_connect(url, key):
            sockets.append(FakeSocket())
            return sockets[-1]

        monkeypatch.setattr(soniox, "_connect", fake_connect)
        speech = SonioxSpeech("k")
        await speech.connect()
        sockets[-1].speech = speech
        await asyncio.sleep(0)
        assert speech._reader.done()  # this fake connection ends at once
        audio = bytearray()

        async def reconnect():
            await SonioxSpeech.connect(speech)
            sockets[-1].speech = speech

        speech.connect = reconnect
        speech._read = _wait_forever
        await speech.speak(pieces("Hi."), audio.extend)
        assert len(sockets) == 2 and audio == b"\x01\x00\x02\x00"
        await speech.close()

    run(go())


async def _wait_forever():
    await asyncio.Event().wait()


def test_the_parts_name_themselves():
    stt = SonioxSTT(api_key="k", language="sl-SI", region="eu")
    transcriber = stt.transcriber()
    assert transcriber.hint == "sl-SI" and transcriber.region == "eu"
    tts = SonioxTTS(api_key="k", voice="Nina")
    assert tts.voice_id == "soniox-tts-rt-v2-Nina"
    assert tts.speech().voice == "Nina"


class FakeStream:
    """A transcription connection: it yields what it was given, then ends."""

    def __init__(self, messages=()):
        self.messages = [json.dumps(m) for m in messages]
        self.sent = []

    async def send(self, data):
        self.sent.append(data)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.messages:
            raise StopAsyncIteration
        await asyncio.sleep(0)
        return self.messages.pop(0)

    async def close(self):
        pass


def test_a_dropped_stream_is_opened_again(monkeypatch):
    async def go():
        streams = [
            FakeStream([tokens(("Hello", True, {}))]),
            FakeStream([tokens((" again", False, {}))]),
        ]
        opened = []

        async def fake_connect(url, key):
            opened.append(streams.pop(0) if streams else FakeStream())
            return opened[-1]

        monkeypatch.setattr(soniox, "_connect", fake_connect)
        heard = []
        t = SonioxTranscriber("k", language="sl-SI")
        t.max_retries, t.retry_wait = 1, 0
        await t.connect(lambda text, final: heard.append(text))
        await asyncio.wait_for(t._reader, 5)
        assert heard == ["Hello", "again"]  # a new stream starts a new stretch
        assert not t.alive  # given up after streams that brought no words
        assert len(opened) == 4
        assert all(json.loads(s.sent[0])["language_hints"] == ["sl"] for s in opened)

    run(go())


def test_a_refused_key_is_not_tried_again(monkeypatch):
    async def go():
        opened = []

        async def fake_connect(url, key):
            opened.append(FakeStream([{"error_code": 401, "error_type": "unauthenticated"}]))
            return opened[-1]

        monkeypatch.setattr(soniox, "_connect", fake_connect)
        t = SonioxTranscriber("bad")
        t.retry_wait = 0
        await t.connect(lambda text, final: None)
        await asyncio.wait_for(t._reader, 5)
        assert len(opened) == 1 and not t.alive

    run(go())
