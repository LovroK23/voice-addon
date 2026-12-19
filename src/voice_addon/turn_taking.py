"""Turn-taking: decides when the user is done talking.

Feed it three kinds of input and call ``tick()`` often:

- ``speech(now)``: the user's voice is heard at time ``now`` (ms)
- ``silence(since)``: the voice went quiet at time ``since`` (ms)
- ``transcript(text)``: the words of the current turn so far

It reports through ``on_event`` with one of these event types:
``speech_start``, ``pause_start``, ``resumed``, ``backchannel``, ``early_end``,
``end_of_turn``.

The rule:

- the words sound finished and the pause is at least ``quick_end_ms``: end of turn
- the words do not sound finished and the pause is at least ``backchannel_ms``:
  say "mm-hm" once and keep listening
- any pause of at least ``max_pause_ms``: end of turn anyway
- optional: no words at all and a pause of at least ``no_words_end_ms``: end of turn,
  for when the transcript has not arrived (yet)
- optional: with ``early_ms`` set, a pause that long sends ``early_end`` once, unless
  words that came during the pause sound unfinished (words from before the pause may
  just be lagging behind the voice, so they do not hold it back): the turn is probably over, so a reply can be
  prepared, but it is not certain yet. ``end_of_turn`` or ``resumed`` follows.
- optional: with ``fresh_ms`` set, words only count as finished once the transcript was
  updated at least ``fresh_ms`` after the pause began. A streaming transcript lags the
  voice, and a stale one can look finished in the middle of a sentence.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

State = Literal["idle", "speaking", "pause"]
Event = dict[str, Any]

# Words a sentence does not end on. A turn whose last word is one of these
# is a thought in progress.
OPEN_ENDINGS = frozenset(
    {
        # joining words
        "and", "but", "or", "so", "because", "cause", "if", "when", "while", "then",
        "than", "that", "which", "who", "where", "although", "though", "unless",
        "until", "since", "whether",
        # articles and prepositions
        "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "from", "by",
        "about", "into", "like", "as", "over", "under", "between", "through",
        # pronouns and verbs that need a continuation
        "i", "my", "your", "our", "their", "his", "her", "its", "we", "you",
        "is", "are", "was", "were", "be", "am", "can", "could", "should", "would",
        "will", "want", "need", "think", "mean", "maybe", "just", "also", "really",
        "let's", "let", "it's", "i'm", "we're", "you're", "don't", "doesn't",
        # hesitations
        "um", "uh", "erm", "hmm", "mm", "eh", "ah", "well", "actually", "basically",
    }
)  # fmt: skip

_TRAILING_OPEN = re.compile(r"(\.\.\.|…|,|-)\s*$")


def _normalise(text: str) -> str:
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def last_word(text: str) -> str:
    words = _normalise(text).split()
    return words[-1] if words else ""


def sounds_finished(text: str) -> bool:
    """Does the turn so far sound like a complete thought?"""
    word = last_word(text)
    if not word:
        return False
    if _TRAILING_OPEN.search((text or "").strip()):
        return False
    return word not in OPEN_ENDINGS


# Words that keep the assistant talking when said over it.
BACKCHANNEL_WORDS = frozenset(
    {
        "yeah", "yes", "yep", "yup", "mm", "hm", "mhm", "mmhm", "hmm", "uh", "huh", "uh-huh",
        "mm-hm", "okay", "ok", "right", "sure", "aha", "ah", "oh", "cool", "nice", "great",
        "alright", "fine", "good", "got", "it", "i", "see", "true", "exactly",
    }
)  # fmt: skip
# One of these over the assistant means stop, even alone.
STOP_WORDS = frozenset(
    {"stop", "wait", "hold", "pause", "no", "cancel", "sorry", "excuse", "actually", "hang"}
)


def interruption(text: str) -> str:
    """What words said over the assistant mean.

    ``stop`` (a stop word), ``words`` (3 or more words that are not all backchannel),
    ``backchannel`` (only words like "yeah" and "mm-hm") or ``unclear`` (too few words).
    """
    words = _normalise(text).split()
    if any(w in STOP_WORDS for w in words):
        return "stop"
    if not words:
        return "unclear"
    real = [w for w in words if w not in BACKCHANNEL_WORDS]
    if not real:
        return "backchannel"
    return "words" if len(words) >= 3 else "unclear"


@dataclass
class TurnConfig:
    quick_end_ms: float = 500
    backchannel_ms: float = 1500
    max_pause_ms: float = 3000
    no_words_end_ms: float | None = None
    fresh_ms: float | None = None
    early_ms: float | None = None


@dataclass
class TurnTaker:
    config: TurnConfig = field(default_factory=TurnConfig)
    on_event: Callable[[Event], None] = lambda event: None

    state: State = field(default="idle", init=False)
    text: str = field(default="", init=False)
    _turn_start: float | None = field(default=None, init=False)
    _silence_since: float | None = field(default=None, init=False)
    _backchannel_sent: bool = field(default=False, init=False)
    _text_at: float | None = field(default=None, init=False)
    _early_sent: bool = field(default=False, init=False)

    def speech(self, now: float) -> None:
        if self.state == "speaking":
            return
        if self.state == "pause":
            self.on_event({"type": "resumed", "pause_ms": now - self._silence_since, "at": now})
        else:
            self._turn_start = now
            self.on_event({"type": "speech_start", "at": now})
        self.state = "speaking"
        self._silence_since = None
        self._early_sent = False

    def silence(self, since: float) -> None:
        if self.state != "speaking":
            return
        self.state = "pause"
        self._silence_since = since
        self.on_event({"type": "pause_start", "at": since})

    def transcript(self, text: str, at: float | None = None) -> None:
        """The words so far; ``at`` is when this transcript was made (ms)."""
        self.text = text or ""
        self._text_at = at

    def tick(self, now: float) -> None:
        if self.state != "pause":
            return
        pause = now - self._silence_since
        cfg = self.config
        fresh = cfg.fresh_ms is None or (
            self._text_at is not None and self._text_at >= self._silence_since + cfg.fresh_ms
        )
        finished = sounds_finished(self.text) and fresh
        if finished and pause >= cfg.quick_end_ms:
            self._end_turn(now, "sounds_finished")
        elif pause >= cfg.max_pause_ms:
            self._end_turn(now, "long_pause")
        elif (
            cfg.no_words_end_ms is not None
            and not self.text.strip()
            and pause >= cfg.no_words_end_ms
        ):
            self._end_turn(now, "no_words")
        elif (
            cfg.early_ms is not None
            and not self._early_sent
            and pause >= cfg.early_ms
            and (not self.text.strip() or sounds_finished(self.text) or not self._news_in_pause())
        ):
            self._early_sent = True
            self.on_event({"type": "early_end", "pause_ms": pause, "at": now})
        elif (
            not sounds_finished(self.text)
            and not self._backchannel_sent
            and pause >= cfg.backchannel_ms
        ):
            self._backchannel_sent = True
            self.on_event(
                {"type": "backchannel", "text": self.text.strip(), "pause_ms": pause, "at": now}
            )

    def _news_in_pause(self) -> bool:
        """Did the words change since the pause began? Always so without a timestamp."""
        if self.config.fresh_ms is None or self._text_at is None:
            return self.config.fresh_ms is None
        return self._text_at >= self._silence_since

    def snapshot(self, now: float) -> dict[str, Any]:
        """What a screen needs to draw the current moment."""
        return {
            "state": self.state,
            "text": self.text,
            "finished": sounds_finished(self.text),
            "last_word": last_word(self.text),
            "pause_ms": now - self._silence_since if self.state == "pause" else 0,
            "backchannel_sent": self._backchannel_sent,
        }

    def _end_turn(self, now: float, reason: str) -> None:
        event = {
            "type": "end_of_turn",
            "text": self.text.strip(),
            "reason": reason,
            "pause_ms": now - self._silence_since,
            "turn_ms": now - self._turn_start,
            "at": now,
        }
        self._reset()
        self.on_event(event)

    def _reset(self) -> None:
        self.state = "idle"
        self.text = ""
        self._turn_start = None
        self._silence_since = None
        self._backchannel_sent = False
        self._text_at = None
        self._early_sent = False
