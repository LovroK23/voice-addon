"""Command line entry point.

The voice loop is not built yet. ``--text`` runs the harness side with typed input,
so any ACP agent can be tried today:

    voice-addon --agent "gemini --acp" --text
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys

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
    parser.add_argument(
        "--text", action="store_true", help="type instead of talking (the voice loop comes later)"
    )
    parser.add_argument("--version", action="version", version=f"voice-addon {__version__}")
    args = parser.parse_args(argv)
    if not args.agent:
        parser.print_help()
        return 0
    if not args.text:
        print("The voice loop is not built yet. Use --text for now.", file=sys.stderr)
        return 1
    return asyncio.run(_text_loop(shlex.split(args.agent)))


async def _text_loop(command: list[str]) -> int:
    open_question: list[str] = []  # task id waiting for an answer
    numbers: dict[str, int] = {}

    def number(task_id: str) -> int:
        return numbers.setdefault(task_id, len(numbers) + 1)

    def on_event(event: dict) -> None:
        n = number(event["task"])
        kind = event["type"]
        if kind == "result":
            print(f"\n[{n}] done: {event['text'] or '(no text)'}")
        elif kind == "question":
            open_question.append(event["task"])
            options = " / ".join(event["options"])
            print(f"\n[{n}] asks: {event['text']}  ({options})")
        elif kind == "failed":
            print(f"\n[{n}] failed: {event['error']}")
        # progress stays quiet, as in the design

    harness = AcpHarness(command, on_event=on_event)
    try:
        await harness.start()
    except (OSError, ValueError) as exc:
        print(f"Could not start the agent: {exc}", file=sys.stderr)
        return 1
    print(HELP)

    by_number = lambda n: next(t for t, i in numbers.items() if i == int(n))
    loop = asyncio.get_running_loop()
    try:
        while True:
            raw = await loop.run_in_executor(None, sys.stdin.readline)
            line = raw.strip()
            if raw == "" or line == "/quit":  # end of input or quit
                break
            if not line:
                continue
            try:
                if open_question:
                    task_id = open_question[0]
                    if await harness.answer(task_id, line):
                        open_question.pop(0)
                    else:
                        print("Did not catch that. Say one of the options.")
                elif line == "/tasks":
                    for task in harness.tasks():
                        print(f"[{number(task.id)}] {task.status:10} {task.name}")
                elif line.startswith("/cancel "):
                    await harness.cancel(by_number(line.split()[1]))
                elif line.startswith("/steer "):
                    _, n, words = line.split(" ", 2)
                    await harness.steer(by_number(n), words)
                else:
                    task_id = await harness.submit(line)
                    print(f"[{number(task_id)}] on it")
            except (StopIteration, ValueError, KeyError, IndexError):
                print("No such task.")
    finally:
        await harness.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
