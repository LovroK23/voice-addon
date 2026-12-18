"""Command line entry point.

The voice loop is not built yet. ``--text`` runs the harness side with typed input,
so any ACP agent can be tried today:

    voice-addon --agent "gemini --acp" --text
"""

from __future__ import annotations

import argparse
import asyncio
import re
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


# A line sent this soon after a question was typed before it could be read.
TOO_FAST_S = 1.0

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe(text: object) -> str:
    """Agent text with control characters and escape sequences removed."""
    return _CONTROL.sub("", str(text))


async def _text_loop(command: list[str]) -> int:
    open_question: list[str] = []  # task ids waiting for an answer, oldest first
    asked = 0  # how many questions have arrived
    asked_at = 0.0  # when the last one arrived
    numbers: dict[str, int] = {}

    def number(task_id: str) -> int:
        return numbers.setdefault(task_id, len(numbers) + 1)

    def on_event(event: dict) -> None:
        nonlocal asked, asked_at
        n = number(event["task"])
        kind = event["type"]
        if kind == "result":
            print(f"\n[{n}] done: {safe(event['text']) or '(no text)'}")
        elif kind == "question":
            asked += 1
            asked_at = asyncio.get_running_loop().time()
            open_question.append(event["task"])
            options = " / ".join(safe(o) for o in event["options"])
            print(f"\n[{n}] asks: {safe(event['text'])}  ({options})\n[{n}] your answer: ", end="")
        elif kind == "failed":
            print(f"\n[{n}] failed: {safe(event['error'])}")
        # progress stays quiet, as in the design

    harness = AcpHarness(command, on_event=on_event)
    try:
        await harness.start()
    except (OSError, ValueError) as exc:
        print(f"Could not start the agent: {exc}", file=sys.stderr)
        return 1
    print(HELP)

    def by_number(n: str) -> str:
        return next(t for t, i in numbers.items() if i == int(n))

    def drop_answered() -> None:
        status = {t.id: t.status for t in harness.tasks()}
        open_question[:] = [t for t in open_question if status.get(t) == "needs_you"]

    loop = asyncio.get_running_loop()
    try:
        while True:
            asked_before = asked
            raw = await loop.run_in_executor(None, sys.stdin.readline)
            line = raw.strip()
            if raw == "" or line == "/quit":  # end of input or quit
                break
            if not line:
                continue
            drop_answered()
            try:
                if line == "/tasks":
                    for task in harness.tasks():
                        print(f"[{number(task.id)}] {task.status:10} {safe(task.name)}")
                elif line.startswith("/cancel "):
                    await harness.cancel(by_number(line.split()[1]))
                    drop_answered()
                elif line.startswith("/steer "):
                    _, n, words = line.split(" ", 2)
                    await harness.steer(by_number(n), words)
                elif line.startswith("/"):
                    print("Unknown command.")
                elif (
                    open_question and asked != asked_before and loop.time() - asked_at < TOO_FAST_S
                ):
                    # Sent right as the question appeared: typed before it, not an answer.
                    print(
                        f"[{number(open_question[0])}] That came before the question. Answer again: ",
                        end="",
                    )
                elif open_question:
                    task_id = open_question[0]
                    if await harness.answer(task_id, line):
                        open_question.pop(0)
                    else:
                        print(
                            f"[{number(task_id)}] Did not catch that. Say one of the options: ",
                            end="",
                        )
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
