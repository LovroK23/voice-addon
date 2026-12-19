"""Command line entry point.

voice-addon --agent "npx -y @agentclientprotocol/codex-acp"          talk
voice-addon --agent "npx -y @agentclientprotocol/codex-acp" --text   type instead

A thin wrapper around the SDK (``voice_addon.VoiceAddon``). The voice provider's key
comes from the environment only (for Gemini, ``GEMINI_API_KEY``).
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys

from voice_addon import __version__, providers
from voice_addon.addon import VoiceAddon
from voice_addon.harness import AcpHarness
from voice_addon.text import safe, safe_block

HELP = """Type a task and press Enter. While the agent asks you something, your next line
is the answer. Commands: /tasks, /cancel <n>, /steer <n> <words>, /quit"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice-addon",
        description="Talk to any ACP agent with your voice.",
    )
    parser.add_argument(
        "--agent",
        help='command that starts the ACP agent, e.g. "npx -y @agentclientprotocol/codex-acp"',
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="voice provider, e.g. gemini (default: the only one installed)",
    )
    parser.add_argument(
        "--list-providers", action="store_true", help="list voice providers and exit"
    )
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    parser.add_argument("--cwd", default=None, help="folder the agent works in (default: here)")
    parser.add_argument("--model", default=None, help="voice model (default: the provider's)")
    parser.add_argument(
        "--transcriber",
        default=None,
        help="live transcription model for turn-taking (default: the provider's; "
        "none turns it off)",
    )
    parser.add_argument(
        "--echo-cancel",
        choices=["auto", "on", "off"],
        default="auto",
        help="take the assistant's voice out of the microphone, so speakers work "
        "(auto: on when it is available)",
    )
    parser.add_argument(
        "--share-key",
        action="store_true",
        help="let the agent see the voice provider's key too (for an agent that uses the same key)",
    )
    parser.add_argument(
        "--agent-log",
        default=None,
        help="file for the agent's own messages (default: ~/.cache/voice-addon/agent.log; "
        "- shows them here, none drops them)",
    )
    parser.add_argument(
        "--agent-auth",
        default=None,
        help='login method the agent should use, e.g. "gemini-api-key" for Gemini CLI',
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
    if args.list_providers:
        for name in providers.names():
            state = "installed" if providers.is_available(name) else "not installed"
            print(f"{name} ({state})")
        if not providers.available():
            print(providers.NONE_INSTALLED)
        return 0
    if not args.agent:
        parser.print_help()
        return 0
    command = shlex.split(args.agent)
    if args.text:
        return asyncio.run(_text_loop(command, args.cwd, args.agent_auth))
    try:
        addon = VoiceAddon(
            command,
            provider=providers.make(args.provider, **_provider_options(args)),
            cwd=args.cwd,
            echo_cancel={"auto": None, "on": True, "off": False}[args.echo_cancel],
            input_device=_device(args.input_device),
            output_device=_device(args.output_device),
            share_key_with_agent=args.share_key,
            agent_log=_agent_log(args.agent_log),
            agent_auth=args.agent_auth,
        )
    except ValueError as exc:
        print(f"{exc} Or use --text.", file=sys.stderr)
        return 1
    print('Press Ctrl+C to stop, or say "turn off this chat".')
    try:
        reason = addon.run()
    except (OSError, RuntimeError) as exc:
        print(f"Could not start: {safe(exc)}", file=sys.stderr)
        return 1
    print("Bye." if reason in ("ended by the user", "stopped") else f"Ended: {safe(reason)}")
    return 0 if reason in ("ended by the user", "stopped") else 1


def _provider_options(args: argparse.Namespace) -> dict:
    """The options given on the command line; the provider has defaults for the rest."""
    options = {
        name: getattr(args, name)
        for name in ("model", "voice", "language")
        if getattr(args, name) is not None
    }
    if args.transcriber is not None:
        options["transcriber"] = None if args.transcriber.lower() == "none" else args.transcriber
    return options


def _agent_log(value: str | None) -> bool | str:
    """--agent-log: not given for the default file, "-" for the terminal, "none" for
    nowhere, or a path."""
    if value is None:
        return True
    if value == "-":
        return "terminal"
    return False if value.lower() == "none" else value


def _device(value: str | None):
    return int(value) if value and value.isdigit() else value


# A line sent this soon after a question was typed before it could be read.
TOO_FAST_S = 1.0


async def _text_loop(
    command: list[str], cwd: str | None = None, auth_method: str | None = None
) -> int:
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

    harness = AcpHarness(command, on_event=on_event, cwd=cwd, auth_method=auth_method)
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
