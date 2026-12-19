"""The OpenAI provider against a fake Realtime connection (no network)."""

import array
import asyncio
import base64
import json
import math

import pytest

from voice_addon import openai_realtime as oa
from voice_addon.audio_io import Resampler
from voice_addon.voice import ToolCall, ToolSpec


class FakeConn:
    def __init__(self):
        self.sent = []
        self.incoming = asyncio.Queue()

    async def send(self, event):
        self.sent.append(event)

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.incoming.get()
        if event is None:
            raise StopAsyncIteration
        return event

    def types(self):
        return [e["type"] for e in self.sent]


class FakeManager:
    def __init__(self, conn, **kwargs):
        self.conn, self.kwargs = conn, kwargs

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def conn(monkeypatch):
    connection = FakeConn()
    opened = []

    class Realtime:
        def connect(self, **kwargs):
            opened.append(kwargs)
            return FakeManager(connection, **kwargs)

    class Client:
        def __init__(self, api_key=None):
            self.api_key = api_key
            self.realtime = Realtime()

    class Module:
        AsyncOpenAI = Client

    monkeypatch.setattr(oa, "_openai", lambda: Module)
    connection.opened = opened
    return connection


async def started(conn):
    events = []
    engine = oa.OpenAIRealtime(api_key="k")
    await engine.connect("be brief", [ToolSpec("start_task", "start work")], events.append)
    return engine, events


def audio_delta(response="r1", item="i1", ms=100):
    pcm = bytes(int(oa.API_RATE * ms / 1000) * 2)
    return {
        "type": "response.output_audio.delta",
        "response_id": response,
        "item_id": item,
        "content_index": 0,
        "delta": base64.b64encode(pcm).decode(),
    }


def test_the_session_is_ours_to_turn_and_speaks_at_24_khz():
    config = oa.session_config("hi", [ToolSpec("t", "d")], "marin", "en-US", "gpt-live-transcribe")
    audio = config["audio"]
    assert audio["input"]["turn_detection"] is None
    assert audio["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio["output"] == {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}
    assert audio["input"]["transcription"] == {"model": "gpt-live-transcribe", "languages": ["en"]}
    assert config["tools"][0]["type"] == "function" and config["tools"][0]["name"] == "t"
    assert "reasoning" not in config
    assert oa.session_config("hi", [], "v", None, None, "low")["reasoning"] == {"effort": "low"}
    assert "transcription" not in oa.session_config("hi", [], "v", None, None)["audio"]["input"]


def test_a_turn_is_committed_then_answered(conn):
    async def go():
        engine, _ = await started(conn)
        assert conn.sent[0]["type"] == "session.update"
        assert conn.opened == [{"model": "gpt-realtime-2.1"}]
        await engine.start_user_turn()
        await engine.send_audio(bytes(640))  # 20 ms at 16 kHz
        await engine.end_user_turn()
        assert conn.types()[1:] == [
            "input_audio_buffer.clear",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "response.create",
        ]
        sent = base64.b64decode(conn.sent[2]["audio"])
        assert 900 <= len(sent) <= 960  # 20 ms at 24 kHz

    asyncio.run(go())


def test_the_reply_becomes_engine_events(conn):
    async def go():
        engine, events = await started(conn)
        await engine.handle({"type": "response.created", "response": {"id": "r1"}})
        await engine.handle(audio_delta())
        await engine.handle(
            {"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "Hi"}
        )
        call = {
            "type": "function_call",
            "call_id": "c1",
            "name": "start_task",
            "arguments": '{"task": "read the readme"}',
        }
        await engine.handle({"type": "response.output_item.done", "item": call})
        await engine.handle({"type": "response.done", "response": {"id": "r1"}})
        kinds = [e["type"] for e in events]
        assert kinds == ["audio", "reply_transcript", "tool_call", "reply_done"]
        assert len(events[0]["pcm"]) == 4800
        assert events[2]["call"] == ToolCall("c1", "start_task", {"task": "read the readme"})

    asyncio.run(go())


def test_one_response_at_a_time(conn):
    async def go():
        engine, _ = await started(conn)
        await engine.end_user_turn()
        await engine.say("task 1 is done")  # while the answer is still coming
        assert conn.types().count("response.create") == 1
        await engine.handle({"type": "response.created", "response": {"id": "r1"}})
        await engine.handle({"type": "response.done", "response": {"id": "r1"}})
        assert conn.types().count("response.create") == 2
        note = next(e for e in conn.sent if e["type"] == "conversation.item.create")
        assert note["item"]["content"] == [{"type": "input_text", "text": "task 1 is done"}]

    asyncio.run(go())


def test_tool_results_go_back_and_are_spoken_about_unless_silent(conn):
    async def go():
        engine, _ = await started(conn)
        await engine.deliver_result(ToolCall("c1", "t", {}), {"ok": True}, "silent")
        assert conn.types()[-1] == "conversation.item.create"
        output = conn.sent[-1]["item"]
        assert output == {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'}
        await engine.deliver_result(ToolCall("c2", "t", {}), {"ok": True}, "when_idle")
        assert conn.types()[-1] == "response.create"
        assert json.loads(conn.sent[-2]["item"]["output"]) == {"ok": True}

    asyncio.run(go())


def test_a_barge_in_cancels_and_trims_to_what_was_heard(conn):
    async def go():
        engine, events = await started(conn)
        await engine.handle({"type": "response.created", "response": {"id": "r1"}})
        await engine.handle(audio_delta(ms=500))
        await engine.reply_heard(300)
        await engine.start_user_turn()
        assert conn.types()[1:4] == [
            "response.cancel",
            "conversation.item.truncate",
            "input_audio_buffer.clear",
        ]
        truncate = conn.sent[2]
        assert (truncate["item_id"], truncate["audio_end_ms"]) == ("i1", 300)
        await engine.handle(audio_delta(ms=100))  # late audio of the cut reply
        await engine.handle({"type": "response.done", "response": {"id": "r1"}})
        assert [e["type"] for e in events] == ["audio"]  # nothing from the cut reply

    asyncio.run(go())


def test_trimming_never_asks_for_more_audio_than_there_was(conn):
    async def go():
        engine, _ = await started(conn)
        await engine.handle({"type": "response.created", "response": {"id": "r1"}})
        await engine.handle(audio_delta(ms=200))
        await engine.reply_heard(5000)
        assert conn.sent[-1]["audio_end_ms"] == 200

    asyncio.run(go())


def test_errors_are_reported_and_a_busy_line_is_tried_again(conn):
    async def go():
        engine, events = await started(conn)
        await engine.handle({"type": "error", "error": {"code": "invalid_value", "message": "x"}})
        await engine.handle({"type": "error", "error": {"code": "response_cancel_not_active"}})
        assert events == [{"type": "error", "message": "invalid_value: x"}]
        await engine.end_user_turn()
        await engine.handle(
            {"type": "error", "error": {"code": "conversation_already_has_active_response"}}
        )
        await engine.handle({"type": "response.done", "response": {"id": "other"}})
        assert conn.types().count("response.create") == 2

    asyncio.run(go())


def test_the_users_words_come_once(conn):
    async def go():
        engine, events = await started(conn)
        delta = "conversation.item.input_audio_transcription.delta"
        done = "conversation.item.input_audio_transcription.completed"
        await engine.handle({"type": delta, "item_id": "u1", "delta": "Hi "})
        await engine.handle({"type": delta, "item_id": "u1", "delta": "there"})
        await engine.handle({"type": done, "item_id": "u1", "transcript": "Hi there"})
        await engine.handle({"type": done, "item_id": "u2", "transcript": "Only at the end"})
        assert [e["text"] for e in events] == ["Hi ", "there", "Only at the end"]

    asyncio.run(go())


def test_the_connection_ending_closes_the_call(conn):
    async def go():
        engine, events = await started(conn)
        await conn.incoming.put(None)
        await asyncio.sleep(0.01)
        assert events[-1]["type"] == "closed"
        await engine.close()

    asyncio.run(go())


def tone(ms, rate=16000, level=6000):
    samples = array.array("h", (int(level * math.sin(i / 5)) for i in range(rate * ms // 1000)))
    return samples.tobytes()


def test_the_transcriber_streams_words_and_closes_a_stretch_after_quiet(conn):
    async def go():
        texts = []
        tr = oa.OpenAITranscriber(api_key="k", language="en-US")
        await tr.connect(lambda text, final: texts.append((text, final)))
        assert conn.opened == [{"extra_query": {"intent": "transcription"}}]
        session = conn.sent[0]["session"]
        assert session["type"] == "transcription"
        assert session["audio"]["input"]["turn_detection"] is None
        for _ in range(10):  # 200 ms of speech
            await tr.send_audio(tone(20))
        delta = "conversation.item.input_audio_transcription.delta"
        await tr.handle({"type": delta, "item_id": "a", "delta": "look at"})
        await tr.handle({"type": delta, "item_id": "a", "delta": " the readme"})
        assert "input_audio_buffer.commit" not in conn.types()
        for _ in range(50):  # a second of quiet
            await tr.send_audio(bytes(640))
        assert conn.types().count("input_audio_buffer.commit") == 1
        done = "conversation.item.input_audio_transcription.completed"
        await tr.handle({"type": done, "item_id": "a", "transcript": "Look at the readme."})
        assert texts == [
            ("look at", False),
            ("look at the readme", False),
            ("Look at the readme.", True),
        ]
        await tr.close()

    asyncio.run(go())


def test_the_provider_takes_its_key_and_is_registered(monkeypatch):
    from voice_addon import VoiceAddon, providers

    assert providers.load("openai") is oa.OpenAI
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OpenAI API key"):
        oa.OpenAI()
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    provider = oa.OpenAI(transcriber=None)
    assert provider.api_key == "secret" and provider.transcriber() is None
    assert provider.voice_id == "openai-gpt-realtime-2.1-marin"
    assert provider.engine().output_rate == 24000
    assert "OPENAI_API_KEY" not in VoiceAddon("agent", provider=provider).agent_env()


def test_the_resampler_keeps_its_place_between_chunks():
    up = Resampler(16000, 24000)
    wave = tone(200)
    whole = Resampler(16000, 24000)(wave)
    pieces = b"".join(up(wave[i : i + 640]) for i in range(0, len(wave), 640))
    assert pieces == whole
    assert abs(len(whole) / len(wave) - 1.5) < 0.01
    assert Resampler(24000, 24000)(wave) == wave
