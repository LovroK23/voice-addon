from voice_addon.turn_taking import TurnConfig, TurnTaker, interruption, sounds_finished


def run(steps, config=None):
    events = []
    tt = TurnTaker(config=config or TurnConfig(), on_event=events.append)
    for kind, value in steps:
        getattr(tt, kind)(value)
    return events


def types(events):
    return [e["type"] for e in events]


def test_sounds_finished_complete_thought():
    assert sounds_finished("Draw the initial flow.")
    assert sounds_finished("yes")
    assert sounds_finished("What is the weather in Ljubljana")


def test_sounds_finished_thought_in_progress():
    assert not sounds_finished("")
    assert not sounds_finished("I want you to")
    assert not sounds_finished("put it in the specification and")
    assert not sounds_finished("so basically um")
    assert not sounds_finished("let me think,")
    assert not sounds_finished("I'm thinking about...")


def test_finished_sentence_short_pause_ends_turn_quickly():
    events = run(
        [
            ("speech", 0),
            ("transcript", "draw the initial flow"),
            ("silence", 1000),
            ("tick", 1400),
            ("tick", 1500),
        ]
    )
    assert types(events) == ["speech_start", "pause_start", "end_of_turn"]


def test_unfinished_sentence_short_pause_keeps_listening():
    events = run(
        [
            ("speech", 0),
            ("transcript", "I want you to"),
            ("silence", 1000),
            ("tick", 1500),
            ("tick", 2000),
        ]
    )
    assert types(events) == ["speech_start", "pause_start"]


def test_unfinished_long_pause_says_mm_hm_once_then_they_go_on():
    events = run(
        [
            ("speech", 0),
            ("transcript", "I want you to"),
            ("silence", 1000),
            ("tick", 2500),
            ("tick", 2700),
            ("speech", 2900),
            ("transcript", "I want you to draw it"),
            ("silence", 4000),
            ("tick", 4500),
        ]
    )
    assert types(events) == [
        "speech_start",
        "pause_start",
        "backchannel",
        "resumed",
        "pause_start",
        "end_of_turn",
    ]


def test_any_pause_past_the_cap_ends_the_turn():
    events = run(
        [
            ("speech", 0),
            ("transcript", "and then the"),
            ("silence", 1000),
            ("tick", 4000),
        ]
    )
    end = events[-1]
    assert end["type"] == "end_of_turn"
    assert end["reason"] == "long_pause"
    assert end["text"] == "and then the"


def test_after_end_of_turn_a_new_turn_starts_clean():
    events = []
    tt = TurnTaker(on_event=events.append)
    tt.speech(0)
    tt.transcript("first turn")
    tt.silence(500)
    tt.tick(1000)
    tt.speech(2000)
    assert events[-1]["type"] == "speech_start"
    assert tt.snapshot(2000)["text"] == ""


def test_thresholds_are_configurable():
    events = run(
        [("speech", 0), ("transcript", "done"), ("silence", 1000), ("tick", 1600)],
        config=TurnConfig(quick_end_ms=800),
    )
    assert types(events) == ["speech_start", "pause_start"]


def test_no_words_ends_turn_only_when_enabled():
    events = []
    tt = TurnTaker(TurnConfig(no_words_end_ms=1200), on_event=events.append)
    tt.speech(0)
    tt.silence(800)
    tt.tick(1900)
    assert [e["type"] for e in events] == ["speech_start", "pause_start"]
    tt.tick(2000)
    assert events[-1]["type"] == "end_of_turn"
    assert events[-1]["reason"] == "no_words"
    # words that are not finished keep the normal rules
    events.clear()
    tt.speech(3000)
    tt.transcript("I want to")
    tt.silence(3500)
    tt.tick(4800)
    assert [e["type"] for e in events] == ["speech_start", "pause_start"]


def test_stale_transcript_does_not_end_the_turn():
    events = []
    tt = TurnTaker(TurnConfig(fresh_ms=250), on_event=events.append)
    tt.speech(0)
    tt.transcript("look at the readme", at=900)  # made before the pause
    tt.silence(1000)
    tt.tick(1600)
    assert [e["type"] for e in events] == ["speech_start", "pause_start"]
    # the transcriber catches up after the pause: the sentence goes on
    tt.transcript("look at the readme and", at=1300)
    tt.tick(2000)
    assert events[-1]["type"] == "pause_start"
    tt.transcript("look at the readme and then tell me", at=1500)
    tt.tick(2100)
    assert events[-1]["type"] == "end_of_turn"
    assert events[-1]["reason"] == "sounds_finished"


def test_interruption_words():
    assert interruption("yeah") == "backchannel"
    assert interruption("mm-hm, okay, yeah") == "backchannel"
    assert interruption("I see") == "backchannel"
    assert interruption("stop") == "stop"
    assert interruption("wait a second") == "stop"
    assert interruption("No.") == "stop"
    assert interruption("what about the") == "words"
    assert interruption("okay so what about the tests") == "words"
    assert interruption("the tests") == "unclear"
    assert interruption("") == "unclear"


def test_words_from_before_the_pause_do_not_hold_back_an_early_end():
    events = []
    t = TurnTaker(TurnConfig(early_ms=100, fresh_ms=250), on_event=events.append)
    t.speech(0)
    t.transcript("what is the capital of", at=900)  # lagging behind the voice
    t.silence(1000)
    t.tick(1150)
    assert [e["type"] for e in events] == ["speech_start", "pause_start", "early_end"]


def test_fresh_unfinished_words_hold_back_an_early_end():
    events = []
    t = TurnTaker(TurnConfig(early_ms=100, fresh_ms=250), on_event=events.append)
    t.speech(0)
    t.silence(1000)
    t.transcript("I want you to", at=1050)  # came during the pause
    t.tick(1150)
    assert "early_end" not in [e["type"] for e in events]
