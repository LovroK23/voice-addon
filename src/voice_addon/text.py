"""Agent text made safe to print."""

from __future__ import annotations

import re
import unicodedata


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
