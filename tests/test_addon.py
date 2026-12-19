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
    def __init__(self, command, cwd=None, env=None, stderr=None, auth_method=None):
        self.command, self.cwd, self.env, self.stderr = command, cwd or ".", env, stderr
        self.auth_method = auth_method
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
def fakes(monkeypatch, tmp_path):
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
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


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
            "npx -y some-acp-agent",
            api_key="k",
            cwd="work",
            echo_cancel=False,
            on_log=lines.append,
            agent_auth="gemini-api-key",
        )
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert made["engine"].api_key == "k" and made["transcriber"].api_key == "k"
        assert made["harness"].command == ["npx", "-y", "some-acp-agent"]
        assert made["harness"].cwd == "work"
        assert made["harness"].auth_method == "gemini-api-key"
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


def test_agent_messages_go_to_a_log_file(fakes, tmp_path):
    async def go():
        lines = []
        addon = VoiceAddon("agent", api_key="k", echo_cancel=False, on_log=lines.append)
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        log = made["harness"].stderr
        assert addon.agent_log_path() == tmp_path / "voice-addon" / "agent.log"
        assert addon.agent_log_path().exists() and not log.closed
        addon.stop()
        await asyncio.wait_for(running, 2)
        assert log.closed
        assert any("agent.log" in line for line in lines)

    asyncio.run(go())
    assert VoiceAddon("a", api_key="k", agent_log=False).agent_log_path() is None
    assert VoiceAddon("a", api_key="k", agent_log="terminal").agent_log_path() is None
    assert str(VoiceAddon("a", api_key="k", agent_log="x.log").agent_log_path()) == "x.log"


def test_a_real_agent_writes_its_messages_to_the_file(tmp_path):
    import sys

    from voice_addon.harness import AcpHarness

    async def go(log):
        noisy = "import sys; sys.stderr.write('agent noise'); sys.exit(1)"
        h = AcpHarness([sys.executable, "-c", noisy], stderr=log)
        with pytest.raises(Exception):  # noqa: B017 - it exits before ACP starts
            await h.start()
        await h.close()

    with open(tmp_path / "agent.log", "w") as log:
        asyncio.run(go(log))
    assert "agent noise" in (tmp_path / "agent.log").read_text()


def test_the_agent_log_is_private(tmp_path):
    import os
    import stat
    import sys

    from voice_addon.addon import _open_log

    path = tmp_path / "logs" / "agent.log"
    path.parent.mkdir()
    path.write_text("old")
    path.chmod(0o644)
    with _open_log(path) as log:
        log.write("new")
    assert path.read_text() == "new"
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        link = tmp_path / "link.log"
        os.symlink(tmp_path / "elsewhere", link)
        with pytest.raises(OSError):
            _open_log(link)
        fresh = tmp_path / "new-dir" / "agent.log"
        _open_log(fresh).close()
        assert stat.S_IMODE(fresh.parent.stat().st_mode) == 0o700


def test_agent_messages_can_go_to_the_terminal_or_nowhere(fakes):
    async def stderr_for(agent_log):
        addon = VoiceAddon("a", api_key="k", echo_cancel=False, on_log=None, agent_log=agent_log)
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        addon.stop()
        await asyncio.wait_for(running, 2)
        return made["harness"].stderr

    assert asyncio.run(stderr_for("terminal")) is None
    assert asyncio.run(stderr_for(False)) == asyncio.subprocess.DEVNULL


def test_the_agent_log_option():
    from voice_addon.cli import _agent_log

    assert _agent_log(None) is True
    assert _agent_log("-") == "terminal"
    assert _agent_log("none") is False
    assert _agent_log("my.log") == "my.log"
