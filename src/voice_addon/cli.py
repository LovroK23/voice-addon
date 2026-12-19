"""Command line entry point.

voice-addon --agent "gemini --acp"          talk (needs GEMINI_API_KEY)
voice-addon --agent "gemini --acp" --text   type instead of talking
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import re
import shlex
import sys
import unicodedata
from pathlib import Path

from voice_addon import __version__
from voice_addon.harness import AcpHarness

HELP = """Type a task and press Enter. While the agent asks you something, your next line
is the answer. Commands: /tasks, /cancel <n>, /steer <n> <words>, /quit"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice-addon",
        description="Talk to any ACP agent with your voice.",
    )
    parser.add_argument("--agent", help='command that starts the ACP agent, e.g. "gemini --acp"')
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    parser.add_argument("--cwd", default=None, help="folder the agent works in (default: here)")
    parser.add_argument("--model", default=None, help="voice model (default: gemini-4-live)")
    parser.add_argument(
        "--transcriber",
        default=None,
        help="live transcription model for turn-taking (default: gemini-transcribe-live-1; "
        "none turns it off)",
    )
    parser.add_argument(
        "--echo-cancel",
        choices=["auto", "on", "off"],
        default="auto",
        help="take the assistant's voice out of the microphone, so speakers work "
        "(needs voice-addon[aec]; auto: on when it is installed)",
    )
    parser.add_argument("--voice", default=None, help="voice name of the voice model")
    parser.add_argument("--language", default=None, help="language code, e.g. en-US")
    parser.add_argument("--input-device", default=None, help="microphone (name or number)")
    parser.add_argument("--output-device", default=None, help="speaker (name or number)")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices")
    parser.add_argument("--version", action="version", version=f"voice-addon {__version__}")
    args = parser.parse_args(argv)
    if args.list_devices:
        import sounddevice

        print(sounddevice.query_devices())
        return 0
    if not args.agent:
        parser.print_help()
        return 0
    command = shlex.split(args.agent)
    if args.text:
        return asyncio.run(_text_loop(command, args.cwd))
    # A key set in the shell wins; .env is only the fallback.
    shell = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    dotenv = load_env() if not shell else {}
    api_key = shell or dotenv.get("GEMINI_API_KEY") or dotenv.get("GOOGLE_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY (in .env or the shell) to talk, or use --text.", file=sys.stderr)
        return 1
    with contextlib.suppress(KeyboardInterrupt):
        return asyncio.run(_voice_loop(command, args, api_key))
    return 0


# The only variables read from .env. Anything else in the file is ignored, so a .env
# in some other folder cannot change how the agent subprocess runs.
ENV_KEYS = frozenset({"GEMINI_API_KEY", "GOOGLE_API_KEY"})


def load_env(path: str = ".env") -> dict[str, str]:
    """Read the API keys from a .env file.

    They are returned, not put into the environment, so the agent subprocess does
    not inherit them.
    """
    found: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as file:
            lines = file.read().splitlines()
    except OSError:
        return found
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("\"'")
        if key in ENV_KEYS and value:
            found[key] = value
    return found


def _device(value: str | None):
    return int(value) if value and value.isdigit() else value


async def _voice_loop(command: list[str], args: argparse.Namespace, api_key: str) -> int:
    from voice_addon import echo
    from voice_addon.audio_io import Microphone, Speaker
    from voice_addon.conversation import Conversation, ConversationConfig
    from voice_addon.gemini import DEFAULT_MODEL, DEFAULT_TRANSCRIBER, GeminiLive, GeminiTranscriber

    engine = GeminiLive(
        model=args.model or DEFAULT_MODEL,
        voice=args.voice,
        language=args.language,
        api_key=api_key,
    )
    transcriber = None
    if (args.transcriber or "").lower() != "none":
        transcriber = GeminiTranscriber(args.transcriber or DEFAULT_TRANSCRIBER, api_key=api_key)
    canceller = None
    if args.echo_cancel == "on" or (args.echo_cancel == "auto" and echo.available()):
        try:
            canceller = echo.EchoCanceller(engine.input_rate, engine.output_rate)
        except RuntimeError as exc:
            print(safe(exc), file=sys.stderr)
            return 2
    harness = AcpHarness(command, cwd=args.cwd)
    speaker = Speaker(engine.output_rate, device=_device(args.output_device))
    config = ConversationConfig()
    if canceller is not None:
        speaker.on_output = canceller.played
        # Little echo is left, so the user need not shout over the assistant.
        config.barge_in_boost = 1.5
    talk = Conversation(
        engine,
        harness,
        speaker,
        config=config,
        log=lambda line: print(safe(line)),
        backchannel_sound=await _backchannel(engine),
        transcriber=transcriber,
    )
    frames: asyncio.Queue[bytes] = asyncio.Queue()
    mic = Microphone(
        engine.input_rate,
        frames.put_nowait,
        device=_device(args.input_device),
        process=canceller.clean if canceller is not None else None,
    )

    async def ticker() -> None:
        while True:
            await talk.tick()
            await asyncio.sleep(0.05)

    ticking = None
    try:
        await harness.start()
        await talk.start()
        speaker.start()
        mic.start()
        ticking = asyncio.create_task(ticker())
        print(f"Agent works in {harness.cwd}")
        if canceller is not None:
            # From a block being played to its echo being heard: both device latencies
            # and one mic block. The canceller finds the exact delay itself.
            canceller.set_delay((speaker.latency + mic.latency) * 1000 + 20)
            print("Listening. Echo cancellation is on. Press Ctrl+C to stop.")
        else:
            print(
                "Listening. Use headphones: echo cancellation is off "
                '(pip install "voice-addon[aec]"). Press Ctrl+C to stop.'
            )
        while talk.closed is None:
            try:
                pcm = await asyncio.wait_for(frames.get(), timeout=1.0)
            except TimeoutError:
                continue
            await talk.mic_frame(pcm)
        if talk.ended:
            print("Bye.")
            return 0
        return 1
    except (OSError, RuntimeError) as exc:
        print(f"Could not start: {safe(exc)}", file=sys.stderr)
        return 1
    finally:
        mic.stop()
        speaker.stop()
        if ticking is not None:
            ticking.cancel()
        await engine.close()
        if transcriber is not None:
            await transcriber.close()
        await harness.close()


# A line sent this soon after a question was typed before it could be read.
TOO_FAST_S = 1.0


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "voice-addon"


async def _backchannel(engine) -> bytes:
    """The "mm-hm" in the model's own voice, made once and kept; a hum otherwise."""
    from voice_addon.audio_io import hum, soften
    from voice_addon.gemini import make_backchannel

    name = re.sub(r"[^\w.-]+", "_", f"mmhm-{engine.model}-{engine.voice or 'default'}")
    path = _cache_dir() / f"{name}.pcm"
    with contextlib.suppress(OSError):
        if path.stat().st_size > 0:
            return path.read_bytes()
    pcm = await make_backchannel(engine)
    if not pcm:
        return hum(engine.output_rate)
    sound = soften(pcm, engine.output_rate)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sound)
    return sound or hum(engine.output_rate)


def safe(text: object) -> str:
    """One line of agent text, safe to print.

    Drops control and format characters (escape sequences, bidi overrides,
    zero-width characters) and folds newlines and tabs into spaces, so agent text
    cannot move the cursor or fake a line of our own.
    """
    kept = []
    for ch in str(text):
        if ch in "\n\r\t":
            kept.append(" ")
        elif unicodedata.category(ch) not in ("Cc", "Cf"):
            kept.append(ch)
    return re.sub(r" {2,}", " ", "".join(kept)).strip()


def safe_block(text: object, indent: str = "    ") -> str:
    """Several lines of agent text, each made safe and indented under ours."""
    lines = [safe(line) for line in str(text).splitlines()]
    return "\n".join(indent + line for line in lines if line)


async def _text_loop(command: list[str], cwd: str | None = None) -> int:
    # Only one question is on screen at a time, and every answer goes to it by id.
    shown: str | None = None  # id of the question on screen
    shown_at = 0.0  # when it was shown
    numbers: dict[str, int] = {}
    loop = asyncio.get_running_loop()
    harness: AcpHarness

    def number(task_id: str) -> int:
        return numbers.setdefault(task_id, len(numbers) + 1)

    def show_next() -> None:
        """Show the oldest open question, unless it is already on screen."""
        nonlocal shown, shown_at
        open_now = harness.questions()
        if not open_now:
            shown = None
            return
        q = open_now[0]
        if q.id == shown:
            return
        n = number(q.task)
        options = " / ".join(safe(o.name) for o in q.options)
        print(f"\n[{n}] asks: {safe(q.text)}  ({options})\n[{n}] your answer: ", end="")
        shown, shown_at = q.id, loop.time()

    def on_event(event: dict) -> None:
        n = number(event["task"])
        kind = event["type"]
        if kind == "result":
            print(f"\n[{n}] done:\n{safe_block(event['text']) or '    (no text)'}")
        elif kind == "question":
            if shown is None:
                show_next()
            else:
                print(f"\n[{n}] has a question too. It comes after this one.")
        elif kind == "failed":
            print(f"\n[{n}] failed: {safe(event['error'])}")
        # progress stays quiet, as in the design

    harness = AcpHarness(command, on_event=on_event, cwd=cwd)
    try:
        await harness.start()
    except (OSError, ValueError) as exc:
        print(f"Could not start the agent: {exc}", file=sys.stderr)
        return 1
    print(HELP)

    def by_number(n: str) -> str:
        return next(t for t, i in numbers.items() if i == int(n))

    try:
        while True:
            raw = await loop.run_in_executor(None, sys.stdin.readline)
            line = raw.strip()
            if raw == "" or line == "/quit":  # end of input or quit
                break
            if not line:
                continue
            open_ids = {q.id for q in harness.questions()}
            if shown is not None and shown not in open_ids:
                shown = None  # its task was cancelled or finished
            try:
                if line == "/tasks":
                    for task in harness.tasks():
                        print(f"[{number(task.id)}] {task.status:10} {safe(task.name)}")
                elif line.startswith("/cancel "):
                    await harness.cancel(by_number(line.split()[1]))
                elif line.startswith("/steer "):
                    _, n, words = line.split(" ", 2)
                    await harness.steer(by_number(n), words)
                elif line.startswith("/"):
                    print("Unknown command.")
                elif shown is not None and loop.time() - shown_at < TOO_FAST_S:
                    # Too soon after the question appeared: typed before it, not an answer.
                    print("That came before the question.", end="")
                    shown = None  # show it again
                elif shown is not None:
                    question_id, shown = shown, None  # answered, or shown again below
                    try:
                        if not await harness.answer(question_id, line):
                            print("Did not catch that. Say one of the options.", end="")
                    except ValueError:
                        print("That question is no longer open.", end="")
                else:
                    task_id = await harness.submit(line)
                    print(f"[{number(task_id)}] on it")
            except (StopIteration, ValueError, KeyError, IndexError):
                print("No such task.")
            await asyncio.sleep(0)  # let the agent see the answer before the next question
            show_next()
    finally:
        await harness.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
