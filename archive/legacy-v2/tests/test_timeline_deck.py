"""Unit tests for the baked timeline: what gets written, and what gets believed.

No ProPresenter and no audio — these are the parts that must be right before a
song is ever played, and they run in a fraction of a second.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pro_export import build_presentation  # noqa: E402
from src.timeline_deck import Report, TimelineDeck  # noqa: E402


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print(name)


# --------------------------------------------------------------- baked deck

def test_bake_writes_a_runnable_timeline():
    slides = [["one"], ["two"], ["three"]]
    times = [0.0, 10.0, 25.0]
    p = build_presentation("test deck", slides, cue_times=times, duration=40.0)

    check("timeline carries a duration", p.timeline.duration == 40.0)
    check("a timeline cue per slide", len(p.timeline.cues) == 3)
    # Both fields are filled: ProPresenter 21 honours either, and a deck that
    # fills only one is at the mercy of which field a given build reads.
    check("cues_v2 filled too", len(p.timeline.cues_v2) == 3)

    ids = [c.uuid.string for c in p.cues]
    for i, tc in enumerate(p.timeline.cues):
        check(f"cue {i} fires at its own time", abs(tc.trigger_time - times[i]) < 1e-6)
        check(f"cue {i} points at slide {i}", tc.cue_id.string == ids[i])
    check("every cue_id is a real slide", {c.cue_id.string for c in p.timeline.cues} <= set(ids))


def test_no_cue_times_means_no_timeline():
    p = build_presentation("plain deck", [["one"], ["two"]])
    check("plain decks get no timeline", len(p.timeline.cues) == 0 and p.timeline.duration == 0.0)


def test_duration_defaults_past_the_last_cue():
    p = build_presentation("d", [["a"], ["b"]], cue_times=[0.0, 30.0])
    check("timeline outlasts its last cue", p.timeline.duration > 30.0)


def test_negative_times_are_clamped():
    # A learned lead can push an early cue before zero; ProPresenter would not
    # know what to do with a negative trigger time.
    p = build_presentation("n", [["a"], ["b"]], cue_times=[-2.0, 5.0])
    check("no cue before zero", all(c.trigger_time >= 0.0 for c in p.timeline.cues))


# ------------------------------------------------------- operator detection

class _Deck(TimelineDeck):
    """A TimelineDeck with nothing attached, for testing the pure decisions."""

    def __init__(self, cue_times):
        self.cue_times = cue_times
        self.learn = False
        self.model = None
        self._song_id = ""
        self._trs = []
        self.respect_operator = True


def test_one_slide_of_skew_is_not_an_operator():
    """The regression that stopped a song dead one slide in.

    ProPresenter fires on its own clock and `expected` is our arithmetic on the
    audio clock, so the two disagree by a slide around every cue boundary. When
    that counted as an override, the timeline paused and the song was over.
    """
    deck = _Deck([0.0, 10.0, 20.0, 30.0])
    # Each case sits right at a cue boundary, which is the only place the two
    # clocks can disagree by a slide without a person being involved.
    for live, expected, pos in ((1, 2, 10.2), (2, 1, 20.2), (2, 3, 20.2), (3, 2, 30.2)):
        stand_off, learn = deck._override_decision(live, expected, pos)
        check(
            f"live {live} vs expected {expected} at {pos}s is skew, not a person",
            not stand_off and not learn,
        )
    check("agreement is not an override",
          deck._override_decision(2, 2, pos=20.5) == (False, False))


def test_a_real_jump_stands_off_without_learning():
    deck = _Deck([0.0, 10.0, 20.0, 30.0])
    check("a jump forward stands off", deck._override_decision(3, 1, pos=12.0) == (True, False))
    check("a jump back stands off", deck._override_decision(0, 3, pos=31.0) == (True, False))


def test_an_early_step_stands_off_and_teaches():
    deck = _Deck([0.0, 10.0, 20.0, 30.0])
    check("stepping onto a cue that isn't due is a person",
          deck._override_decision(2, 1, pos=15.0) == (True, True))


def test_operator_step_is_only_believed_when_it_is_early():
    deck = _Deck([0.0, 10.0, 20.0, 30.0])
    check(
        "a step onto a cue that isn't due yet is a person",
        deck._is_operator_step(live=2, expected=1, pos=15.0),
    )
    check(
        "a step onto a cue that is about due is the timeline",
        not deck._is_operator_step(live=2, expected=1, pos=19.9),
    )
    check(
        "a backward move is navigation, not a correction",
        not deck._is_operator_step(live=1, expected=3, pos=25.0),
    )
    check(
        "a multi-slide jump is navigation, not a correction",
        not deck._is_operator_step(live=3, expected=1, pos=12.0),
    )
    check(
        "a step past the end is ignored",
        not deck._is_operator_step(live=4, expected=3, pos=31.0),
    )


# ------------------------------------------------------------------ scoring

def test_report_scores_against_the_first_word():
    r = Report(
        track="t", slides=3,
        cue_times=[0.0, 10.0, 20.0],
        lyric_times=[2.0, 11.0, 21.0],
        fired={0: 0.0, 1: 10.1, 2: 21.4},
    )
    leads = r.leads()
    check("lead is measured to the first word", abs(leads[0] - 2.0) < 1e-6)
    check("a slide up after its word is late", r.late() == [2])
    check("slides up before their word are not late", 0 not in r.late() and 1 not in r.late())


def test_drift_is_reported_as_a_magnitude():
    r = Report(drift=[0.02, -0.31, 0.11])
    check("max drift ignores sign", abs(r.max_drift - 0.31) < 1e-9)
    check("no drift samples is not an error", Report().max_drift == 0.0)


for fn in [
    test_bake_writes_a_runnable_timeline,
    test_no_cue_times_means_no_timeline,
    test_duration_defaults_past_the_last_cue,
    test_negative_times_are_clamped,
    test_one_slide_of_skew_is_not_an_operator,
    test_a_real_jump_stands_off_without_learning,
    test_an_early_step_stands_off_and_teaches,
    test_operator_step_is_only_believed_when_it_is_early,
    test_report_scores_against_the_first_word,
    test_drift_is_reported_as_a_magnitude,
]:
    print(f"\n{fn.__name__}")
    fn()

print("\nall timeline-deck tests passed")
