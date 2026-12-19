import asyncio

import pytest

import voice_addon.addon as addon_module
from voice_addon import VoiceAddon, providers

made = {}


class FakeEngine:
    input_rate, output_rate = 16000, 24000

    def __init__(self):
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
    input_rate = 16000

    def __init__(self):
        made["transcriber"] = self

    async def connect(self, on_text):
        pass

    async def send_audio(self, pcm):
        pass

    async def close(self):
        pass


class FakeProvider:
    """A voice provider that is not Gemini, to show the core needs nothing else."""

    name = "fake"
    key_variables = ("FAKE_VOICE_KEY",)
    voice_id = "fake-voice"

    def __init__(self, *, api_key=None, model=None, voice=None, language=None, transcriber="t"):
        self.api_key, self.model, self.transcriber_model = api_key, model, transcriber

    def engine(self):
        return FakeEngine()

    def transcriber(self):
        return FakeTranscriber() if self.transcriber_model else None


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


class FakePoint:
    def __init__(self, name, cls):
        self.name, self.cls = name, cls

    def load(self):
        return self.cls


def only_providers(monkeypatch, **classes):
    """Make these the registered providers, as entry points would."""
    points = {name: FakePoint(name, cls) for name, cls in classes.items()}
    monkeypatch.setattr(providers, "_registered", lambda: points)


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    from voice_addon import audio_io, harness

    made.clear()
    only_providers(monkeypatch, fake=FakeProvider)
    monkeypatch.setattr(harness, "AcpHarness", FakeHarness)
    monkeypatch.setattr(audio_io, "Microphone", FakeDevice)
    monkeypatch.setattr(audio_io, "Speaker", FakeDevice)

    async def no_sound(provider, engine):
        return b""

    monkeypatch.setattr(addon_module, "_backchannel", no_sound)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def test_the_provider_is_given_named_or_the_only_one_installed(fakes, monkeypatch):
    given = FakeProvider(api_key="k")
    assert VoiceAddon("agent", provider=given).provider is given
    assert isinstance(VoiceAddon("agent", provider="fake").provider, FakeProvider)
    assert isinstance(VoiceAddon("agent").provider, FakeProvider)
    with pytest.raises(ValueError, match="agent"):
        VoiceAddon("", provider=given)
    with pytest.raises(ValueError, match="Unknown voice provider 'nope'"):
        VoiceAddon("agent", provider="nope")


def test_no_provider_or_several_need_a_word_from_the_user(monkeypatch):
    only_providers(monkeypatch)
    with pytest.raises(ValueError, match=r"voice-addon\[gemini\]"):
        VoiceAddon("agent")
    only_providers(monkeypatch, fake=FakeProvider, other=FakeProvider)
    with pytest.raises(ValueError, match="Several voice providers"):
        VoiceAddon("agent")
    assert isinstance(VoiceAddon("agent", provider="other").provider, FakeProvider)


def test_a_provider_without_its_packages_is_not_offered(monkeypatch):
    class Missing(FakeProvider):
        @staticmethod
        def available():
            return False

    only_providers(monkeypatch, fake=FakeProvider, gemini=Missing)
    assert providers.names() == ["fake", "gemini"]
    assert providers.available() == ["fake"]
    with pytest.raises(ValueError, match=r"not installed: pip install \"voice-addon\[gemini\]\""):
        providers.make("gemini")


def test_gemini_is_registered_and_takes_its_key(monkeypatch):
    from voice_addon.gemini import DEFAULT_MODEL, Gemini

    assert "gemini" in providers.names()
    assert providers.load("gemini") is Gemini
    for name in Gemini.key_variables:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="Gemini API key"):
        Gemini()
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert Gemini().api_key == "from-env"
    given = Gemini(api_key="given", model=None, transcriber=None)
    assert given.api_key == "given" and given.model == DEFAULT_MODEL
    assert given.transcriber() is None


def test_run_wires_the_parts_and_stop_ends_it(fakes):
    async def go():
        lines = []
        addon = VoiceAddon(
            "npx -y some-acp-agent",
            provider=FakeProvider(api_key="k"),
            cwd="work",
            echo_cancel=False,
            on_log=lines.append,
            agent_auth="gemini-api-key",
        )
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert "engine" in made and "transcriber" in made
        assert made["harness"].command == ["npx", "-y", "some-acp-agent"]
        assert made["harness"].cwd == "work"
        assert made["harness"].auth_method == "gemini-api-key"
        addon.stop()
        assert await asyncio.wait_for(running, 2) == "stopped"
        assert made["engine"].closed and made["harness"].closed
        assert any("Listening" in line for line in lines)

    asyncio.run(go())


def test_an_engine_with_its_own_transcriber_keeps_it(fakes):
    class Paired(FakeProvider):
        def engine(self):
            engine = FakeEngine()
            engine.own_transcriber = FakeTranscriber()
            return engine

        def transcriber(self):
            raise AssertionError("the engine's own transcriber is used")

    async def go():
        addon = VoiceAddon(["agent"], provider=Paired(), echo_cancel=False, on_log=None)
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert made["transcriber"] is made["engine"].own_transcriber
        addon.stop()
        await asyncio.wait_for(running, 2)

    asyncio.run(go())


def test_the_call_ends_when_the_voice_engine_closes(fakes):
    async def go():
        addon = VoiceAddon(
            ["agent"], provider=FakeProvider(transcriber=None), echo_cancel=False, on_log=None
        )
        running = asyncio.create_task(addon.run_async())
        await asyncio.sleep(0.05)
        assert "transcriber" not in made
        await made["engine"].on_event({"type": "closed", "reason": "network gone"})
        assert await asyncio.wait_for(running, 2) == "network gone"

    asyncio.run(go())


def test_the_agent_does_not_get_the_voice_key(fakes, monkeypatch):
    monkeypatch.setenv("FAKE_VOICE_KEY", "secret")
    monkeypatch.setenv("OTHER", "kept")
    env = VoiceAddon("agent").agent_env()
    assert "FAKE_VOICE_KEY" not in env
    assert env["OTHER"] == "kept"
    shared = VoiceAddon("agent", share_key_with_agent=True).agent_env()
    assert shared["FAKE_VOICE_KEY"] == "secret"


def test_the_agent_does_not_get_the_gemini_key(monkeypatch):
    from voice_addon.gemini import Gemini

    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret2")
    env = VoiceAddon("agent", provider=Gemini()).agent_env()
    assert "GEMINI_API_KEY" not in env and "GOOGLE_API_KEY" not in env


def test_the_agent_process_really_starts_without_the_key(monkeypatch):
    import sys

    from voice_addon.gemini import Gemini
    from voice_addon.harness import AcpHarness

    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    env = VoiceAddon("agent", provider=Gemini()).agent_env()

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
        addon = VoiceAddon("agent", echo_cancel=False, on_log=lines.append)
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
    assert VoiceAddon("a", agent_log=False).agent_log_path() is None
    assert VoiceAddon("a", agent_log="terminal").agent_log_path() is None
    assert str(VoiceAddon("a", agent_log="x.log").agent_log_path()) == "x.log"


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
        addon = VoiceAddon("a", echo_cancel=False, on_log=None, agent_log=agent_log)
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


def test_the_command_line_passes_only_what_was_given():
    import argparse

    from voice_addon.cli import _provider_options

    def opts(**given):
        base = {"model": None, "voice": None, "language": None, "transcriber": None}
        return _provider_options(argparse.Namespace(**{**base, **given}))

    assert opts() == {}
    assert opts(model="m", voice="v") == {"model": "m", "voice": "v"}
    assert opts(transcriber="none") == {"transcriber": None}
    assert opts(transcriber="t") == {"transcriber": "t"}


def test_the_mm_hm_comes_from_the_provider_and_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    asked = []

    class Voiced(FakeProvider):
        async def backchannel(self, engine):
            import math
            import struct

            asked.append(1)
            wave = (int(8000 * math.sin(i / 12)) for i in range(9600))  # 0.4 s at 24 kHz
            return b"".join(struct.pack("<h", x) for x in wave)

    async def go(provider):
        return await addon_module._backchannel(provider, FakeEngine())

    first = asyncio.run(go(Voiced()))
    assert first and asyncio.run(go(Voiced())) == first and asked == [1]
    assert (tmp_path / "voice-addon" / "mmhm-fake-voice.pcm").exists()
    hum = asyncio.run(go(FakeProvider()))  # no backchannel: a hum made in code
    assert hum and not (tmp_path / "voice-addon" / "mmhm-fake.pcm").exists()


def test_the_core_imports_no_provider_sdk():
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "import voice_addon, voice_addon.addon, voice_addon.cli, voice_addon.conversation\n"
        "import voice_addon.harness, voice_addon.providers, voice_addon.turn_taking\n"
        "import voice_addon.cascade\n"
        "voice_addon.providers.names()\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('google', 'openai')))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_voice_hears_the_agents_name_and_folder():
    from types import SimpleNamespace

    from voice_addon.addon import agent_context

    harness = SimpleNamespace(
        agent_info=SimpleNamespace(title="Claude\x1b Code", name="claude"),
        command=["claude-acp"],
        cwd="/somewhere/my-project",
    )
    context = agent_context(harness)
    assert "Claude Code" in context and '"my-project"' in context and "\x1b" not in context
    harness.command = None  # an agent in this process: no folder of its own
    assert "folder" not in agent_context(harness)
    assert agent_context(SimpleNamespace(agent_info=None, command=None, cwd="/x")) is None
