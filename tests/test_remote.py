import asyncio

from voice_addon import RemoteAudio, VoiceAddon
from voice_addon.remote import RemoteSpeaker

RATE = 24000
FRAME = RATE * 20 // 1000 * 2  # bytes in 20 ms


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def speaker(sent, controls, clock, lead_ms=200, out_rate=RATE):
    return RemoteSpeaker(
        sent.append, controls.append, rate=RATE, out_rate=out_rate, lead_ms=lead_ms, clock=clock
    )


def test_the_voice_goes_out_only_a_lead_ahead_of_what_was_played():
    sent, controls, clock = [], [], Clock()
    s = speaker(sent, controls, clock)
    s.play(b"\x01\x00" * (RATE * 1))  # one second
    s.tick()
    assert sum(map(len, sent)) == FRAME * 10  # 200 ms ahead, in 20 ms pieces
    assert all(len(piece) == FRAME for piece in sent)
    assert s.played == 0 and s.busy
    clock.now = 0.5
    s.tick()
    assert s.played == FRAME * 10  # all that was out has had time to play
    assert sum(map(len, sent)) == FRAME * 20
    for _ in range(100):  # the pump ticks every 20 ms
        clock.now += 0.02
        s.tick()
    assert s.played == RATE * 2 and not s.busy
    assert sum(map(len, sent)) == RATE * 2


def test_pause_holds_the_count_and_tells_the_far_end():
    sent, controls, clock = [], [], Clock()
    s = speaker(sent, controls, clock)
    s.play(b"\x00\x00" * RATE)
    s.tick()
    clock.now = 0.1
    s.pause()
    played = s.played
    assert controls == ["pause"]
    clock.now = 5.0
    s.tick()
    assert s.played == played  # nothing plays while paused
    s.resume()
    assert controls == ["pause", "resume"]
    clock.now = 5.1
    s.tick()
    assert s.played == played + RATE * 2 // 10


def test_clear_drops_everything_and_tells_the_far_end():
    sent, controls, clock = [], [], Clock()
    s = speaker(sent, controls, clock)
    s.play(b"\x00\x00" * RATE)
    s.tick()
    clock.now = 0.1
    s.tick()
    s.clear()
    assert controls == ["clear"]
    assert s.played == 0 and s.queued == 0 and not s.busy


def test_queued_counts_what_is_out_and_not_played():
    sent, controls, clock = [], [], Clock()
    s = speaker(sent, controls, clock)
    s.play(b"\x00\x00" * RATE)
    s.tick()
    assert s.queued == RATE * 2  # nothing played yet: all of it is still to come


def test_the_far_end_gets_its_own_rate():
    sent, controls, clock = [], [], Clock()
    s = speaker(sent, controls, clock, out_rate=48000)
    s.play(b"\x00\x00" * (RATE // 10))
    s.tick()
    assert abs(sum(map(len, sent)) - 48000 // 10 * 2) <= 8  # the resampler keeps a sample


def test_the_microphone_is_brought_to_the_engine_rate():
    audio = RemoteAudio(lambda pcm: None, rate=48000)
    audio.bind(16000, 24000)
    audio.mic(b"\x00\x00" * 960)  # 20 ms at 48 kHz
    assert len(audio.frames.get_nowait()) == 320 * 2  # 20 ms at 16 kHz


def test_async_callbacks_keep_their_order():
    async def go():
        got = []

        async def send(pcm):
            await asyncio.sleep(0.001 * (len(got) % 3))
            got.append(("audio", len(pcm)))

        async def control(word):
            got.append(("control", word))

        s = RemoteSpeaker(send, control, rate=RATE, out_rate=RATE, lead_ms=60, clock=Clock())
        s.start()
        s.play(b"\x00\x00" * (RATE // 10))
        s.tick()
        s.pause()
        await asyncio.sleep(0.05)
        s.stop()
        assert got[:3] == [("audio", FRAME)] * 3
        assert got[3] == ("control", "pause")

    asyncio.run(go())


def speech(samples):
    import math
    from array import array

    wave = (int(9000 * math.sin(2 * math.pi * 220 * i / 16000)) for i in range(samples))
    return array("h", wave).tobytes()


class Engine:
    input_rate, output_rate = 16000, 24000

    def __init__(self):
        self.audio = []

    async def connect(self, instructions, tools, on_event):
        self.on_event = on_event

    async def send_audio(self, pcm):
        self.audio.append(pcm)

    async def start_user_turn(self):
        pass

    async def end_user_turn(self):
        pass

    async def say(self, text):
        pass

    async def deliver_result(self, call, result, when="silent"):
        pass

    async def close(self):
        pass


class Provider:
    name = "fake"
    key_variables = ()
    voice_id = "fake"

    def __init__(self):
        self.made = Engine()

    def engine(self):
        return self.made


def test_a_remote_call_with_an_agent_in_this_process(monkeypatch, tmp_path):
    from fake_agent import FakeAgent

    import voice_addon.addon as addon_module

    async def no_sound(provider, engine):
        return b""

    monkeypatch.setattr(addon_module, "_backchannel", no_sound)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    async def go():
        sent, controls = [], []
        audio = RemoteAudio(sent.append, controls.append)
        provider = Provider()
        addon = VoiceAddon(FakeAgent(), provider=provider, audio=audio, on_log=None)
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.1)
        await provider.made.on_event({"type": "audio", "pcm": b"\x01\x00" * 4800})
        await provider.made.on_event({"type": "reply_done"})
        await asyncio.sleep(0.1)
        assert sent  # the voice went to the far end
        await asyncio.sleep(0.4)  # it has been heard
        for _ in range(20):  # 400 ms of loud speech, as it comes in
            audio.mic(speech(320))
            await asyncio.sleep(0.02)
        assert provider.made.audio  # the far end's microphone reached the engine
        addon.stop()
        assert await asyncio.wait_for(running, 2) == "stopped"

    asyncio.run(go())
