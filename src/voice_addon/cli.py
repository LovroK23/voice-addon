"""Command line entry point. Only a placeholder for now."""

from __future__ import annotations

import argparse

from voice_addon import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voice-addon",
        description="Talk to any ACP agent with your voice.",
    )
    parser.add_argument("--agent", help='command that starts the ACP agent, e.g. "gemini --acp"')
    parser.add_argument("--version", action="version", version=f"voice-addon {__version__}")
    args = parser.parse_args(argv)
    if not args.agent:
        parser.print_help()
        return 0
    print("Not built yet: the voice loop and the ACP client come next.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
