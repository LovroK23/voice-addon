import asyncio
import math
from array import array

from google.genai import types

from voice_addon.conversation import TOOLS
from voice_addon.gemini import GeminiLive, build_config, translate
from voice_addon.vad import Vad, rms
from voice_addon.voice import ToolCall


def frame(level, n=320):
    return array("h", (int(level * math.sin(i / 3)) for i in range(n))).tobytes()


# ---------- VAD ----------


def test_rms():
    assert rms(b"") == 0
    assert rms(frame(0)) == 0
    assert 3000 < rms(frame(5000)) < 4000


def test_vad_needs_attack_and_holds_through_short_gaps():
    vad = Vad()
    t = 0
    for _ in range(20):
        t += 20
        assert not vad.process(frame(0), t)
    assert not vad.process(frame(6000), t + 20)  # a click is not speech
    assert vad.process(frame(6000), t + 80)
    assert vad.process(frame(0), t + 100)  # hangover
    assert vad.process(frame(0), t + 200)
    assert not vad.process(frame(0), t + 300)


def test_vad_boost_raises_the_bar():
    vad = Vad()
    level = vad.threshold() * 1.5 * math.sqrt(2)
    assert not vad.process(frame(level), 0, boost=2.0)
    assert not vad.process(frame(level), 100, boost=2.0)
    vad2 = Vad()
    vad2.process(frame(level), 0)
    assert vad2.process(frame(level), 100)


# ---------- Gemini adapter ----------


def test_config_turns_off_gemini_activity_detection_and_declares_async_tools():
    config = build_config("be brief", TOOLS, voice="Puck", language="en-US")
    assert config.realtime_input_config.automatic_activity_detection.disabled is True
    decls = config.tools[0].function_declarations
    assert {d.name for d in decls} == {t.name for t in TOOLS}
    assert all(d.behavior == types.Behavior.NON_BLOCKING for d in decls)
    assert config.input_audio_transcription is not None
    assert config.output_audio_transcription is not None
    assert config.speech_config.language_code == "en-US"
    assert config.speech_config.voice_config.prebuilt_voice_config.voice_name == "Puck"


def test_translate_server_messages():
    msg = types.LiveServerMessage(
        server_content=types.LiveServerContent(
            input_transcription=types.Transcription(text="hello"),
            model_turn=types.Content(
                parts=[types.Part(inline_data=types.Blob(data=b"\x01\x02", mime_type="audio/pcm"))]
            ),
            output_transcription=types.Transcription(text="hi"),
            turn_complete=True,
        )
    )
    assert translate(msg) == [
        {"type": "user_transcript", "text": "hello"},
        {"type": "audio", "pcm": b"\x01\x02"},
        {"type": "reply_transcript", "text": "hi"},
        {"type": "reply_done"},
    ]
    assert translate(
        types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
    ) == [{"type": "interrupted"}]
    call = types.LiveServerMessage(
        tool_call=types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="c1", name="start_task", args={"request": "x"})]
        )
    )
    assert translate(call) == [
        {"type": "tool_call", "call": ToolCall(id="c1", name="start_task", args={"request": "x"})}
    ]


class FakeSession:
    def __init__(self):
        self.sent = []

    async def send_realtime_input(self, **kw):
        self.sent.append(("realtime", kw))

    async def send_client_content(self, **kw):
        self.sent.append(("content", kw))

    async def send_tool_response(self, **kw):
        self.sent.append(("tool", kw))


def test_engine_calls_map_to_the_live_api():
    async def go():
        engine = GeminiLive()
        engine._session = session = FakeSession()
        await engine.start_user_turn()
        await engine.send_audio(b"\x00\x00")
        await engine.end_user_turn()
        await engine.say("[Task 1 is done.]")
        await engine.deliver_result(ToolCall("c1", "start_task", {}), {"task": 1}, "when_idle")
        kinds = [next(iter(kw)) if k == "realtime" else k for k, kw in session.sent]
        assert kinds == ["activity_start", "audio", "activity_end", "content", "tool"]
        assert session.sent[1][1]["audio"].mime_type == "audio/pcm;rate=16000"
        response = session.sent[4][1]["function_responses"][0]
        assert response.id == "c1" and response.response == {"task": 1}
        assert response.scheduling == types.FunctionResponseScheduling.WHEN_IDLE

    asyncio.run(go())
