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
    # Questions wait in a queue. Only the first one is shown, and every answer goes
    # to the question on screen.
    questions: list[dict] = []
    shown_at = 0.0  # when the question on screen was shown
    shown_count = 0  # how many questions have been shown
    numbers: dict[str, int] = {}
    loop = asyncio.get_running_loop()

    def number(task_id: str) -> int:
        return numbers.setdefault(task_id, len(numbers) + 1)

    def show_question() -> None:
        nonlocal shown_at, shown_count
        if not questions:
            return
        q = questions[0]
        n = number(q["task"])
        options = " / ".join(safe(o) for o in q["options"])
        print(f"\n[{n}] asks: {safe(q['text'])}  ({options})\n[{n}] your answer: ", end="")
        shown_at = loop.time()
        shown_count += 1

    def on_event(event: dict) -> None:
        n = number(event["task"])
        kind = event["type"]
        if kind == "result":
            print(f"\n[{n}] done:\n{safe_block(event['text']) or '    (no text)'}")
        elif kind == "question":
            questions.append(event)
            if len(questions) == 1:
                show_question()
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

    def drop_answered() -> None:
        """Forget questions of tasks that no longer wait, and show the next one."""
        status = {t.id: t.status for t in harness.tasks()}
        first = questions[0] if questions else None
        questions[:] = [q for q in questions if status.get(q["task"]) == "needs_you"]
        if questions and questions[0] is not first:
            show_question()

    try:
        while True:
            shown_before = shown_count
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
                elif questions and (
                    shown_count != shown_before and loop.time() - shown_at < TOO_FAST_S
                ):
                    # Sent right as the question appeared: typed before it, not an answer.
                    print(f"[{number(questions[0]['task'])}] That came before the question.")
                    show_question()
                elif questions:
                    task_id = questions[0]["task"]
                    if await harness.answer(task_id, line):
                        questions.pop(0)
                        show_question()
                    else:
                        print(f"[{number(task_id)}] Did not catch that. Say one of the options.")
                        show_question()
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
