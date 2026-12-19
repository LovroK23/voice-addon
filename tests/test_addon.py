import asyncio

import pytest

import voice_addon.addon as addon_module
from voice_addon import VoiceAddon

made = {}


class FakeEngine:
    input_rate, output_rate = 16000, 24000

    def __init__(self, model=None, voice=None, language=None, api_key=None):
        self.model, self.voice, self.api_key = model, voice, api_key
        self.closed = False
        made["engine"] = self

    async def connect(self, instructions, tools, on_event):
        self.on_event = on_event

    async def send_audio(self, pcm):
        pass

    async def start_user_turn(self):
        pass

    async def end_user_turn(self):
        pass

    async def say(self, text):
        pass

    async def deliver_result(self, call, result, when="silent"):
        pass

    async def close(self):
        self.closed = True


class FakeTranscriber:
    def __init__(self, model, api_key=None):
        self.model, self.api_key = model, api_key
        made["transcriber"] = self

    async def connect(self, on_text):
        pass

    async def send_audio(self, pcm):
        pass

    async def close(self):
        pass


class FakeHarness:
    def __init__(self, command, cwd=None, env=None):
        self.command, self.cwd, self.env = command, cwd or ".", env
        self.on_event = None
        self.closed = False
        made["harness"] = self

    async def start(self):
        pass

    async def close(self):
        self.closed = True

    def tasks(self):
        return []

    def questions(self, task_id=None):
        return []


class FakeDevice:
    latency = 0.01

    def __init__(self, rate, *args, device=None, process=None):
        self.busy, self.queued, self.played, self.on_output = False, 0, 0, None

    def start(self):
        pass

    def stop(self):
        pass


@pytest.fixture
def fakes(monkeypatch):
    from voice_addon import audio_io, gemini, harness

    made.clear()
    monkeypatch.setattr(gemini, "GeminiLive", FakeEngine)
    monkeypatch.setattr(gemini, "GeminiTranscriber", FakeTranscriber)
    monkeypatch.setattr(harness, "AcpHarness", FakeHarness)
    monkeypatch.setattr(audio_io, "Microphone", FakeDevice)
    monkeypatch.setattr(audio_io, "Speaker", FakeDevice)

    async def no_sound(engine):
        return b""

    monkeypatch.setattr(addon_module, "_backchannel", no_sound)
    for name in addon_module.KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_the_key_is_passed_or_read_from_the_environment(fakes, monkeypatch):
    with pytest.raises(ValueError, match="API key"):
        VoiceAddon("agent --acp")
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert VoiceAddon("agent --acp").api_key == "from-env"
    assert VoiceAddon("agent --acp", api_key="given").api_key == "given"
    with pytest.raises(ValueError, match="agent"):
        VoiceAddon("", api_key="k")


def test_run_wires_the_parts_and_stop_ends_it(fakes):
    async def go():
        lines = []
        addon = VoiceAddon(
            "npx -y some-acp-agent", api_key="k", cwd="work", echo_cancel=False, on_log=lines.append
        )
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert made["engine"].api_key == "k" and made["transcriber"].api_key == "k"
        assert made["harness"].command == ["npx", "-y", "some-acp-agent"]
        assert made["harness"].cwd == "work"
        addon.stop()
        assert await asyncio.wait_for(running, 2) == "stopped"
        assert made["engine"].closed and made["harness"].closed
        assert any("Listening" in line for line in lines)

    asyncio.run(go())


def test_the_call_ends_when_the_voice_engine_closes(fakes):
    async def go():
        addon = VoiceAddon(["agent"], api_key="k", transcriber=None, echo_cancel=False, on_log=None)
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert "transcriber" not in made
        await made["engine"].on_event({"type": "closed", "reason": "network gone"})
        assert await asyncio.wait_for(running, 2) == "network gone"

    asyncio.run(go())


def test_the_agent_does_not_get_the_voice_key(fakes, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret2")
    monkeypatch.setenv("OTHER", "kept")
    env = VoiceAddon("agent").agent_env()
    assert "GEMINI_API_KEY" not in env and "GOOGLE_API_KEY" not in env
    assert env["OTHER"] == "kept"
    shared = VoiceAddon("agent", share_key_with_agent=True).agent_env()
    assert shared["GEMINI_API_KEY"] == "secret"


def test_the_agent_process_really_starts_without_the_key(monkeypatch):
    import sys

    from voice_addon.harness import AcpHarness

    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    env = VoiceAddon("agent").agent_env()

    async def go():
        probe = "import os, sys; sys.stdout.write(os.environ.get('GEMINI_API_KEY', 'none'))"
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", probe, stdout=asyncio.subprocess.PIPE, env=env
        )
        out, _ = await proc.communicate()
        return out.decode()

    assert asyncio.run(go()) == "none"
    assert AcpHarness(["agent"], env=env).env is env
