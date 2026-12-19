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


class ScriptedSession(FakeSession):
    """A Live session that plays back server messages, then waits or drops."""

    def __init__(self, messages, then="wait"):
        super().__init__()
        self.messages = list(messages)
        self.then = then

    async def receive(self):
        while self.messages:
            yield self.messages.pop(0)
            await asyncio.sleep(0)
        if self.then == "drop":
            raise ConnectionError("gone")
        await asyncio.sleep(3600)


class FakeContext:
    def __init__(self):
        self.closed = False

    async def __aexit__(self, *exc):
        self.closed = True


def handle_msg(handle):
    return types.LiveServerMessage(
        session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle=handle, resumable=True
        )
    )


def scripted_engine(sessions):
    engine = GeminiLive()
    opened = []

    async def fake_open(handle):
        opened.append(handle)
        return FakeContext(), sessions[len(opened) - 1]

    engine._open = fake_open
    return engine, opened


def test_go_away_moves_the_session_to_a_new_connection():
    async def go():
        events = []
        audio = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(
                    parts=[types.Part(inline_data=types.Blob(data=b"\x01", mime_type="x"))]
                )
            )
        )
        done = types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))
        first = ScriptedSession(
            [
                handle_msg("h1"),
                audio,
                types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="30s")),
                done,
            ]
        )
        second = ScriptedSession([])
        engine, opened = scripted_engine([first, second])
        await engine.connect("hi", [], events.append)
        await engine.start_user_turn()  # the user is talking during the switch
        for _ in range(20):
            await asyncio.sleep(0)
        assert opened == [None, "h1"]
        assert engine._session is second
        assert [e["type"] for e in events] == ["audio", "reply_done", "reconnected"]
        assert "activity_start" in second.sent[0][1]  # the open turn goes on there
        await engine.close()

    asyncio.run(go())


def test_a_dropped_connection_resumes_or_closes():
    async def go():
        events = []
        engine, opened = scripted_engine(
            [ScriptedSession([handle_msg("h1")], then="drop"), ScriptedSession([])]
        )
        await engine.connect("hi", [], events.append)
        for _ in range(20):
            await asyncio.sleep(0)
        assert opened == [None, "h1"] and events == [{"type": "reconnected"}]
        await engine.close()

        events = []
        engine, opened = scripted_engine([ScriptedSession([], then="drop")])
        await engine.connect("hi", [], events.append)
        for _ in range(20):
            await asyncio.sleep(0)
        assert opened == [None]  # no handle yet: nothing to resume
        assert events[0]["type"] == "closed"

    asyncio.run(go())


def test_config_asks_for_resumption():
    config = build_config("hi", [], None, None, handle="h7")
    assert config.session_resumption.handle == "h7"


def test_soften_trims_fades_and_lowers():
    from array import array

    from voice_addon.audio_io import soften

    loud = array("h", [0] * 100 + [20000, -20000] * 500 + [0] * 100).tobytes()
    out = array("h", soften(loud, 24000, peak=6000))
    assert len(out) == 1000  # the silence is gone
    assert max(abs(x) for x in out) <= 6000
    assert out[0] == 0 and out[-1] == 0  # faded edges
    assert soften(bytes(200), 24000) == b""


def test_backchannel_text_check():
    from voice_addon.backchannel import LISTENING_SOUND as _BACKCHANNEL_TEXT

    for ok in ("Mm-hm.", "mhm", "Uh-huh!", "Hmm."):
        assert _BACKCHANNEL_TEXT.fullmatch(ok)
    for bad in ("Okay, I'm listening.", "Sure"):
        assert not _BACKCHANNEL_TEXT.fullmatch(bad)
