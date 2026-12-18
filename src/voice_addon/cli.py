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
import unicodedata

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


async def _text_loop(command: list[str]) -> int:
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

    harness = AcpHarness(command, on_event=on_event)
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
