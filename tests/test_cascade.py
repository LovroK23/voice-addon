import asyncio

from test_conversation import LOUD, QUIET, Driver, FakeTranscriber, live, run

from voice_addon.cascade import Cascade, CascadeEngine
from voice_addon.voice import ToolCall, ToolSpec

PCM = bytes(24000 * 2 // 10)  # 100 ms at 24 kHz


class FakeChat:
    """Answers from a script: one list of events per answer."""

    name = "fakechat"
    key_variables = ("CHAT_KEY",)
    model = "fake-1"

    def __init__(self, *answers, gate=None, gate_from=0):
        self.answers = list(answers)
        self.seen = []  # the history each answer was asked with
        self.gate = gate  # an Event the answer waits on, to cut it off mid-way
        self.gate_from = gate_from  # the first event that waits

    async def reply(self, instructions, messages, tools):
        self.seen.append([dict(m) for m in messages])
        events = self.answers.pop(0) if self.answers else [{"type": "text", "text": "Okay."}]
        for i, event in enumerate(events):
            if self.gate is not None and i >= self.gate_from:
                await self.gate.wait()
            yield event


class FakeSpeech:
    def __init__(self):
        self.said = []
        self.languages = []
        self.cancelled = 0
        self.connected = False

    async def connect(self):
        self.connected = True

    async def speak(self, text, on_audio, language=None):
        self.languages.append(language)
        words = ""
        try:
            async for piece in text:
                words += piece
                result = on_audio(PCM)
                if asyncio.iscoroutine(result):
                    await result
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if words:
            self.said.append(words)

    async def close(self):
        self.connected = False


class FakeTTS:
    name = "faketts"
    key_variables = ("TTS_KEY", "CHAT_KEY")
    voice_id = "faketts-v1-anna"
    output_rate = 24000

    def __init__(self):
        self.made = []

    def speech(self):
        self.made.append(FakeSpeech())
        return self.made[-1]


class FakeSTT:
    name = "fakestt"
    key_variables = ("STT_KEY",)

    def __init__(self, language=None):
        self.language = language

    def transcriber(self):
        transcriber = FakeTranscriber()
        transcriber.language = self.language
        return transcriber


async def started(chat, tts=None):
    engine = CascadeEngine(chat, tts or FakeTTS(), language="sl")
    events = []
    await engine.connect("Be brief.", [ToolSpec("start_task", "Start work.")], events.append)
    return engine, events


async def settle(engine):
    for _ in range(20):
        await asyncio.sleep(0)
        if engine._task is not None:
            await asyncio.wait({engine._task}, timeout=1)


def kinds(events):
    return [e["type"] for e in events if e["type"] != "audio"]


def test_a_turn_is_answered_in_the_voice():
    async def go():
        chat = FakeChat(
            [{"type": "text", "text": "Two plus "}, {"type": "text", "text": "two is four."}]
        )
        engine, events = await started(chat)
        await engine.end_user_turn("  what is two plus two?  ")
        await settle(engine)
        assert chat.seen[0] == [{"role": "user", "text": "what is two plus two?"}]
        assert kinds(events) == [
            "user_transcript",
            "reply_transcript",
            "reply_transcript",
            "reply_done",
        ]
        assert events[0]["text"] == "what is two plus two?"
        assert sum(1 for e in events if e["type"] == "audio") == 2
        assert engine.speech.said == ["Two plus two is four."]
        assert engine.speech.languages == ["sl"]

    run(go())


def test_a_turn_without_words_is_not_answered():
    async def go():
        chat = FakeChat()
        engine, events = await started(chat)
        await engine.end_user_turn("   ")
        await settle(engine)
        assert chat.seen == [] and kinds(events) == ["reply_done"]

    run(go())


def test_a_tool_result_goes_right_after_its_call():
    async def go():
        call = ToolCall("c1", "start_task", {"request": "look at the bills"})
        chat = FakeChat([{"type": "tool_call", "call": call}], [{"type": "text", "text": "On it."}])
        engine, events = await started(chat)
        await engine.end_user_turn("look at my bills")
        await settle(engine)
        assert [e["call"] for e in events if e["type"] == "tool_call"] == [call]
        # Asked again before the result came: the call reads as pending.
        assert engine.history()[-1] == {
            "role": "tool",
            "call": call,
            "result": {"status": "pending"},
        }
        await engine.deliver_result(call, {"task": 1, "status": "started"}, "when_idle")
        await settle(engine)
        assert chat.seen[1] == [
            {"role": "user", "text": "look at my bills"},
            {"role": "assistant", "text": "", "calls": [call]},
            {"role": "tool", "call": call, "result": {"task": 1, "status": "started"}},
        ]
        assert engine.speech.said == ["On it."]

    run(go())


def test_a_silent_result_is_not_answered():
    async def go():
        chat = FakeChat()
        engine, _ = await started(chat)
        await engine.deliver_result(ToolCall("c1", "list_tasks", {}), {"tasks": []}, "silent")
        await settle(engine)
        assert chat.seen == []

    run(go())


def test_a_note_is_spoken_about():
    async def go():
        chat = FakeChat([{"type": "text", "text": "Your task is done."}])
        engine, events = await started(chat)
        await engine.say("[Task 1 finished]")
        await settle(engine)
        assert chat.seen[0] == [{"role": "user", "text": "[Task 1 finished]"}]
        assert "user_transcript" not in kinds(events)

    run(go())


def test_a_barge_in_keeps_only_what_was_heard():
    async def go():
        gate = asyncio.Event()
        chat = FakeChat(
            [{"type": "text", "text": "One two "}, {"type": "text", "text": "three four."}],
            gate=gate,
            gate_from=1,  # the second piece waits: the answer is still going
        )
        engine, events = await started(chat)
        await engine.end_user_turn("count")
        await asyncio.sleep(0.01)
        await engine.reply_heard(50)  # 50 ms of the 100 ms made
        await engine.start_user_turn()
        reply = next(m for m in engine.messages if m["role"] == "assistant")
        assert reply["text"].startswith("One") and reply["text"].endswith("…")
        assert len(reply["text"]) < len("One two three four.")
        assert engine.speech.cancelled == 1
        assert kinds(events)[-1] == "reply_done"  # a cut answer ends too

    run(go())


def test_a_barge_in_after_the_answer_was_made_still_trims_it():
    async def go():
        chat = FakeChat(
            [{"type": "text", "text": "One two "}, {"type": "text", "text": "three four."}]
        )
        engine, _ = await started(chat)
        await engine.end_user_turn("count")
        await settle(engine)  # all made, still playing
        await engine.reply_heard(100)  # half of the 200 ms made
        reply = next(m for m in engine.messages if m["role"] == "assistant")
        assert reply["text"] == "One two t…"
        await engine.reply_heard(0)  # heard nothing at all
        assert reply["text"] == ""

    run(go())


def test_an_answer_cut_before_any_sound_is_forgotten():
    async def go():
        gate = asyncio.Event()
        chat = FakeChat([{"type": "text", "text": "Long answer."}], gate=gate)
        engine, _ = await started(chat)
        await engine.end_user_turn("tell me a story")
        await asyncio.sleep(0)
        await engine.start_user_turn()
        await engine.end_user_turn("never mind")
        gate.set()
        await settle(engine)
        assert chat.seen[-1] == [
            {"role": "user", "text": "tell me a story"},
            {"role": "user", "text": "never mind"},
        ]

    run(go())


def test_a_failing_text_model_is_reported_and_the_call_goes_on():
    class Broken(FakeChat):
        async def reply(self, instructions, messages, tools):
            raise RuntimeError("model down")
            yield  # pragma: no cover

    async def go():
        engine, events = await started(Broken())
        await engine.end_user_turn("hello")
        await settle(engine)
        assert kinds(events)[-2:] == ["error", "reply_done"]
        assert "model down" in events[-2]["message"]

    run(go())


def test_old_messages_are_dropped_without_splitting_a_turn():
    async def go():
        engine, _ = await started(FakeChat())
        for i in range(60):
            engine._add({"role": "user", "text": f"q{i}"})
            engine._add({"role": "assistant", "text": f"a{i}", "calls": [], "audio_ms": 0})
        assert len(engine.messages) <= 80
        assert engine.messages[0]["role"] == "user"
        assert engine.messages[-1]["text"] == "a59"

    run(go())


def test_the_cascade_provider_joins_its_parts():
    async def go():
        stt, chat, tts = FakeSTT(language="hr"), FakeChat(), FakeTTS()
        voice = Cascade(stt=stt, chat=chat, tts=tts, language="sl-SI")
        assert voice.name == "fakestt+fakechat+faketts"
        assert voice.key_variables == ("STT_KEY", "CHAT_KEY", "TTS_KEY")
        assert voice.voice_id == "cascade-faketts-v1-anna"
        engine = voice.engine()
        assert engine.output_rate == 24000
        engine.own_transcriber.language = None
        assert engine.speech_language() == "sl-SI"  # nothing heard yet
        engine.own_transcriber.language = "hr"
        assert engine.speech_language() == "hr"  # the language the transcriber heard
        assert await voice.backchannel(engine) == PCM
        assert tts.made[-1].languages == ["hr"]
        assert tts.made[-1].said == ["Mhm."] and not tts.made[-1].connected

    run(go())


def test_two_calls_on_one_cascade_keep_their_own_words():
    voice = Cascade(stt=FakeSTT(), chat=FakeChat(), tts=FakeTTS())
    first, second = voice.engine(), voice.engine()
    assert first.own_transcriber is not second.own_transcriber
    voice.transcriber()  # a transcriber asked for later is nobody's
    assert first.own_transcriber is not None and second.own_transcriber is not None


def test_the_conversation_hands_a_cascade_the_turns_words():
    class Finishing(FakeTranscriber):
        def __init__(self):
            super().__init__()
            self.finished = 0

        async def finish(self, timeout):
            self.finished += 1
            return "Hello there, friend."  # the last word was still a guess

    async def go():
        transcriber = Finishing()
        d = Driver(transcriber=transcriber)
        chat = FakeChat([{"type": "text", "text": "Hi."}])
        engine = CascadeEngine(chat, FakeTTS(), transcriber=transcriber)
        d.engine = engine
        d.talk.engine = engine
        await d.talk.start()
        await d.run(QUIET, 400)
        await d.run(LOUD, 600)
        await live(d, "hello there")
        await d.run(QUIET, 500)
        await live(d, "hello there")
        await d.run(QUIET, 300)
        await settle(engine)
        assert transcriber.finished == 1
        assert chat.seen[0] == [{"role": "user", "text": "Hello there, friend."}]
        assert d.talk.memory[0] == {"role": "user", "text": "Hello there, friend."}

    run(go())


def test_final_words_are_taken_only_when_they_are_the_turns():
    class Stretch:
        def __init__(self, final):
            self.final = final

        async def finish(self, timeout):
            return self.final

    async def final(guess, said):
        engine = CascadeEngine(FakeChat(), FakeTTS(), transcriber=Stretch(said))
        return await engine._final_words(guess)

    async def go():
        assert await final("what is two plus", "What is two plus two?") == "What is two plus two?"
        # "yeah" over the assistant opened the stretch before the turn began
        assert (
            await final("what is two plus", "Yeah. What is two plus two?")
            == "What is two plus two?"
        )
        assert await final("stop there", "Something else entirely.") == "stop there"
        assert await final("too late", None) == "too late"  # not in time
        assert await final("", "Hello.") == "Hello."

    run(go())


def test_an_early_answer_dropped_unheard_leaves_one_whole_turn():
    async def go():
        transcriber = FakeTranscriber()
        d = Driver(transcriber=transcriber)
        gate = asyncio.Event()  # the early answer is still being made when the user goes on
        chat = FakeChat(
            [{"type": "text", "text": "Sure."}],
            [{"type": "text", "text": "Both, then."}],
            gate=gate,
        )
        engine = CascadeEngine(chat, FakeTTS(), transcriber=transcriber)
        d.engine = engine
        d.talk.engine = engine
        await d.talk.start()
        await d.run(QUIET, 400)
        await d.run(LOUD, 600)
        await live(d, "look at the readme")
        await d.run(QUIET, 300)  # a pause that sounds finished: an early answer
        assert d.talk.stats["early"] == 1
        await d.run(LOUD, 400)  # "...and the tests"
        assert d.talk.stats["taken_back"] == 1
        await live(d, "look at the readme and the tests")
        await d.run(QUIET, 500)
        await live(d, "look at the readme and the tests")
        await d.run(QUIET, 400)
        gate.set()
        await settle(engine)
        assert chat.seen[-1] == [{"role": "user", "text": "look at the readme and the tests"}]
        users = [m for m in d.talk.memory if m["role"] == "user"]
        assert users == [{"role": "user", "text": "look at the readme and the tests"}]
        assert len(engine.speech.said) == 1  # the dropped answer was never spoken

    run(go())


def test_a_new_turn_that_does_not_repeat_the_last_is_kept_apart():
    async def go():
        engine, _ = await started(FakeChat(gate=asyncio.Event()))
        await engine.end_user_turn("tell me a story")
        await asyncio.sleep(0)
        await engine.start_user_turn()  # cut before a word was heard
        await engine.end_user_turn("never mind")
        assert [m["text"] for m in engine.messages if m["role"] == "user"] == [
            "tell me a story",
            "never mind",
        ]
        await engine.close()

    run(go())
