"""Unit tests for acoustic position estimation and cue scheduling.

No pytest in this project — run it directly:

    .venv/bin/python -m tests.test_acoustic_position

The test that matters most is `test_repeated_tag_cannot_move_the_anchor`. It
encodes a real failure: two consecutive windows heard nothing but "you are
amazing god" — a phrase sung six times in the song — both matched the *earlier*
chorus, and because the two wrong observations agreed with each other they
satisfied the re-anchor rule and threw the estimate 15 s into the past. Every
slide for the next half minute was late as a result.

The lesson is that agreement between two ambiguous observations is not evidence,
and it is easy to regress: any change that weighs matched words by count rather
than by distinctiveness brings the bug straight back.
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.acoustic_position import (  # noqa: E402
    AcousticPosition,
    Observation,
    OnsetDetector,
    WordTimeline,
    RATE_MAX,
    RATE_MIN,
)
from src.listen_driver import CueScheduler  # noqa: E402
from src.lyrics_source import LyricSlide  # noqa: E402
from src.timeline_driver import Cue  # noqa: E402

FAILURES: list[str] = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL  {msg}")
    return cond


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #

VERSE_A = "from the highest of heights to the depths of the sea"
VERSE_B = "creations revealing your majesty"
VERSE_C = "who has told every lightning bolt where it should go"
VERSE_D = "or seen heavenly storehouses laden with snow"
TAG = "you are amazing god"


def song_with_repeated_tag() -> list[LyricSlide]:
    """A song whose tag recurs six times — the shape that caused the bug."""
    blocks = [
        (VERSE_A, 10.0), (VERSE_B, 20.0), (TAG, 30.0), (TAG, 40.0),
        (VERSE_C, 50.0), (VERSE_D, 60.0), (TAG, 70.0), (TAG, 80.0),
        (VERSE_C, 90.0), (TAG, 100.0), (TAG, 110.0),
    ]
    return [
        LyricSlide(index=i, text=text, start_s=t, end_s=t + 10.0,
                   section=f"s{i}", line_times=[t])
        for i, (text, t) in enumerate(blocks)
    ]


def song_with_named_sections() -> list[LyricSlide]:
    """The same song, with its sections named the way a song names them.

    Telling a band going round again from a hook mis-matching an earlier copy of
    itself is done on structure, not words: a repeat LANDS on the start of a
    section having just left one of the same name. A fixture whose sections are
    all uniquely named cannot express that, so it cannot exercise the rule.
    """
    names = ["verse", "verse", "chorus", "chorus", "verse", "verse",
             "chorus", "chorus", "verse", "chorus", "chorus"]
    return [LyricSlide(index=s.index, text=s.text, start_s=s.start_s,
                       end_s=s.end_s, section=n, line_times=list(s.line_times))
            for s, n in zip(song_with_repeated_tag(), names)]


def words_at(text: str, start: float, rate: float = 2.5, shift: float = 0.0):
    """(word, wall_time) pairs as Whisper would report the phrase sung from `start`.

    Whisper dates a sung word's onset `WORD_ONSET_BIAS_S` before the LRCLIB
    stamp of the same word (see `acoustic_position`), and the estimator adds
    that back; the fixture takes it off, so that "sung at 50 s" still means
    the estimate should read 50 s.
    """
    from src.acoustic_position import WORD_ONSET_BIAS_S
    return [(w, start + i / rate + shift - WORD_ONSET_BIAS_S) for i, w in enumerate(text.split())]


def anchored(slides=None) -> AcousticPosition:
    """An estimator anchored so that song time and wall time agree."""
    pos = AcousticPosition(slides if slides is not None else song_with_repeated_tag())
    pos.observe(words_at(VERSE_A, 10.0))
    assert pos.anchored
    return pos


def reading(pos: AcousticPosition, song: float, wall: float, weight: float):
    """One aligned reading, handed straight to the estimator.

    Deliberately not routed through the aligner. What these tests are about is
    what the estimator CONCLUDES from a given set of readings — the jump policy
    — and driving that through SequenceMatcher would mean building a toy song
    that can be talked into producing particular numbers, which tests the
    fixture rather than the rule. The numbers used below are the ones the live
    traces actually contained.
    """
    pos._accept(Observation(wall=wall, song=song, matched=8, spread=0.5,
                            weight=weight))


# --------------------------------------------------------------------------- #
# the timeline
# --------------------------------------------------------------------------- #

def test_word_timeline_is_ordered():
    print("\ntest_word_timeline_is_ordered")
    tl = WordTimeline.build(song_with_repeated_tag())
    check(len(tl) > 0, "timeline has words")
    check(all(b >= a for a, b in zip(tl.times, tl.times[1:])),
          "word times never go backwards")
    check(len(tl.words) == len(tl.times), "every word carries a time")
    print("  words are in order with a time each")


def test_line_span_is_clamped_to_singing_rate():
    """A line before a long instrumental must not stretch across the break."""
    print("\ntest_line_span_is_clamped_to_singing_rate")
    slides = [
        LyricSlide(index=0, text="a short line here", start_s=0.0, end_s=60.0,
                   section="v", line_times=[0.0]),
        LyricSlide(index=1, text="after the break", start_s=60.0, end_s=70.0,
                   section="c", line_times=[60.0]),
    ]
    tl = WordTimeline.build(slides)
    first_line_end = max(t for w, t in zip(tl.words, tl.times) if t < 60.0)
    check(first_line_end < 15.0,
          f"last word of a pre-instrumental line landed at {first_line_end:.1f}s, "
          "dragged across the break")
    print(f"  four words spanned {first_line_end:.1f}s, not the full 60s gap")


# --------------------------------------------------------------------------- #
# estimation
# --------------------------------------------------------------------------- #

def test_distinctive_words_anchor_the_song():
    print("\ntest_distinctive_words_anchor_the_song")
    pos = AcousticPosition(song_with_repeated_tag())
    pos.observe(words_at(VERSE_C, 50.0))
    pos.observe(words_at(VERSE_D, 60.0))
    check(pos.anchored, "two distinctive windows anchor the estimate")
    got = pos.predict(65.0)
    check(got is not None and abs(got - 65.0) < 1.5,
          f"predicted {got} for a true 65.0s")
    print(f"  anchored; predicted {got:.1f}s against a true 65.0s")


def test_repeated_tag_cannot_move_the_anchor():
    """The regression: two agreeing but ambiguous windows must not re-anchor."""
    print("\ntest_repeated_tag_cannot_move_the_anchor")
    pos = AcousticPosition(song_with_repeated_tag())
    pos.observe(words_at(VERSE_C, 50.0))
    pos.observe(words_at(VERSE_D, 60.0))
    before = pos.predict(72.0)
    check(before is not None and abs(before - 72.0) < 2.0,
          f"sanity: anchored near 72s, got {before}")

    # Now hear only the six-times tag, twice, consistently with each other but
    # pointing 40 s into the past. This is exactly what happened in the trace.
    pos.observe(words_at(TAG, 72.0))
    pos.observe(words_at(TAG, 75.0))
    after = pos.predict(78.0)
    check(after is not None and abs(after - 78.0) < 3.0,
          f"ambiguous tag moved the estimate to {after} instead of ~78s")
    check(pos.re_anchors == 0,
          f"a repeated tag triggered {pos.re_anchors} re-anchor(s)")
    print(f"  estimate held at {after:.1f}s; {pos.re_anchors} re-anchors")


def test_a_real_jump_still_re_anchors():
    """Guard the guard: distinctive words far away MUST still move us."""
    print("\ntest_a_real_jump_still_re_anchors")
    pos = AcousticPosition(song_with_repeated_tag())
    pos.observe(words_at(VERSE_A, 10.0))
    pos.observe(words_at(VERSE_B, 20.0))
    check(pos.anchored, "anchored on the first verse")
    # The band skips to the distinctive later verse.
    pos.observe(words_at(VERSE_D, 60.0, shift=0.0))
    pos.observe(words_at(VERSE_D, 60.0, shift=3.0))
    got = pos.predict(63.0)
    check(got is not None and got > 45.0,
          f"a distinctive jump left the estimate at {got}, still in the intro")
    print(f"  followed the jump to {got:.1f}s")


def test_a_weak_reading_cannot_destroy_a_case():
    """Refused as evidence, accepted as counter-evidence — the skipped verse.

    A band dropped a verse and every reading afterwards correctly said the song
    was 8 s further on than we thought. Two of them had already agreed and one
    more would have acted, when a mis-hit weighing 0.4 against a 2.5 bar arrived
    pointing backwards and cleared them both. The same number cannot be too weak
    to believe and strong enough to overturn what has been believed; the whole
    case had to be built again from nothing, 28 s later.
    """
    print("\ntest_a_weak_reading_cannot_destroy_a_case")
    pos = anchored()
    reading(pos, song=108.0, wall=100.0, weight=1.3)
    reading(pos, song=111.0, wall=103.0, weight=2.7)
    check(pos.re_anchors == 0, "two agreeing readings acted too early")

    # The mis-hit. Too weak to move anything, and now too weak to break anything.
    reading(pos, song=96.0, wall=104.0, weight=0.4)

    reading(pos, song=114.0, wall=106.0, weight=2.2)
    check(pos.re_anchors == 1,
          "a 0.4-weight mis-hit erased a case that was one reading from acting")
    got = pos.predict(108.0)
    check(got is not None and abs(got - 116.0) < 1.5,
          f"followed the skip to {got}, expected about 116s")
    print(f"  the case survived the mis-hit; followed the skip to {got:.1f}s")


def test_a_held_section_is_followed_back():
    """The vamp: correct, unglamorous readings refused one at a time.

    The band holds before a section — playing, not singing — and the estimate
    runs on without them. Coming out of it needs a backward correction of the
    length of the hold, and the words available to argue for it are the least
    distinctive in the song, because a held section is one the song has already
    sung. Measured on a real vamp, the correct 12 s correction was offered seven
    times and refused seven times, every reading weighing 1.3 to 2.7 against a
    2.5 bar, and the estimate never recovered at all.
    """
    print("\ntest_a_held_section_is_followed_back")
    pos = anchored(song_with_named_sections())
    # Twelve seconds of holding: the song is at the top of the chorus (70 s)
    # while the estimate, having kept running, believes it is 12 s past it.
    reading(pos, song=70.0, wall=82.0, weight=1.3)
    check(pos.re_anchors == 0, "one ambiguous reading is not a correction")
    reading(pos, song=73.0, wall=85.0, weight=1.3)
    check(pos.re_anchors == 1,
          "two readings summing past the bar were still refused")
    got = pos.predict(88.0)
    check(got is not None and abs(got - 76.0) < 1.5,
          f"came back to {got}, expected about 76s")
    print(f"  followed the band back to {got:.1f}s after a 12s hold")


def test_a_repeat_noticed_late_is_still_a_repeat():
    """A repeat is never measured at the instant it happens.

    Recognising one by where it LANDS only works if we notice immediately, and
    we never do: two readings a hop apart plus the transcription behind them
    puts the band 8-10 s into the section they went back to before the jump can
    be measured at all. Judged that way, a 19.3 s chorus repeat was ruled "not a
    repeat", held to the bar meant for arbitrary backward jumps, and never
    followed. How far back they are does not decay with noticing late: it is the
    length of the section they went back to the top of.
    """
    print("\ntest_a_repeat_noticed_late_is_still_a_repeat")
    pos = anchored(song_with_named_sections())
    # Back to the top of the 20 s chorus at 70 s, and nine seconds into it
    # before two readings agree about it.
    reading(pos, song=79.0, wall=99.0, weight=1.3)
    reading(pos, song=82.0, wall=102.0, weight=1.3)
    check(pos.re_anchors == 1,
          "a repeat noticed nine seconds late was not read as a repeat")
    got = pos.predict(105.0)
    check(got is not None and abs(got - 85.0) < 1.5,
          f"followed the repeat to {got}, expected about 85s")

    # ...and the thing the bar exists for is still refused: a hook matching an
    # earlier copy of itself is behind by the gap BETWEEN copies, not by the
    # length of one.
    stray = anchored(song_with_named_sections())
    reading(stray, song=75.0, wall=105.0, weight=1.3)
    reading(stray, song=78.0, wall=108.0, weight=1.3)
    check(stray.re_anchors == 0,
          "an earlier copy of the chorus dragged the estimate back to it")
    print(f"  followed a late-noticed repeat to {got:.1f}s; a stray copy still refused")


def test_two_readings_at_once_are_one_reading():
    """The same audio heard twice is not two pieces of evidence.

    The buffer is 12 s wide and hops 3 s, so two windows closing within a second
    of each other are very nearly the same sound transcribed twice. Summing
    their weights counts one reading as two, and on "Say My Name" that re-
    anchored the song 8.4 s backwards on a pair weighing 1.9 and 1.6 — each
    correctly refused alone against a 2.5 bar — across a span of *minus* six
    tenths of a second. The song had gone 30 slides for 30 up to that point and
    put every one of the last three up late.
    """
    print("\ntest_two_readings_at_once_are_one_reading")
    pos = anchored(song_with_named_sections())
    reading(pos, song=70.0, wall=82.0, weight=1.3)
    reading(pos, song=69.7, wall=81.4, weight=1.3)     # same moment, again
    check(pos.re_anchors == 0,
          "two readings six tenths of a second apart were summed into a jump")

    # Spread the same evidence over a hop and it is allowed to count.
    later = anchored(song_with_named_sections())
    reading(later, song=70.0, wall=82.0, weight=1.3)
    reading(later, song=73.0, wall=85.0, weight=1.3)
    check(later.re_anchors == 1,
          "readings a hop apart should still be able to carry a correction")
    print("  simultaneous readings do not sum; readings a hop apart do")


def test_rate_is_clamped():
    print("\ntest_rate_is_clamped")
    pos = AcousticPosition(song_with_repeated_tag())
    check(RATE_MIN <= pos.rate <= RATE_MAX, "rate starts inside its clamp")
    for phrase, t in [(VERSE_A, 10.0), (VERSE_B, 20.0), (VERSE_C, 50.0), (VERSE_D, 60.0)]:
        pos.observe(words_at(phrase, t))
    check(RATE_MIN <= pos.rate <= RATE_MAX,
          f"fitted rate {pos.rate} escaped [{RATE_MIN}, {RATE_MAX}]")
    print(f"  rate {pos.rate:.3f} inside [{RATE_MIN}, {RATE_MAX}]")


def test_silence_yields_no_observation():
    print("\ntest_silence_yields_no_observation")
    pos = AcousticPosition(song_with_repeated_tag())
    check(pos.observe([]) is None, "empty window makes no claim")
    check(pos.observe([("mmm", 1.0), ("ah", 2.0)]) is None,
          "two non-lyric words make no claim")
    check(not pos.anchored, "noise alone never anchors")
    print("  silence and noise leave the estimate alone")


def test_confidence_goes_stale():
    print("\ntest_confidence_goes_stale")
    pos = AcousticPosition(song_with_repeated_tag())
    pos.observe(words_at(VERSE_C, 50.0))
    pos.observe(words_at(VERSE_D, 60.0))
    check(pos.confident(65.0), "confident right after a fix")
    check(not pos.confident(65.0 + 600), "not confident ten minutes later")
    print("  an estimate with no fresh words eventually stops being trusted")


# --------------------------------------------------------------------------- #
# scheduling
# --------------------------------------------------------------------------- #

def _cues(times: list[float]) -> list[Cue]:
    return [Cue(slide_index=i, fire_at=t, section=f"s{i}", display=f"slide {i}")
            for i, t in enumerate(times)]


def test_first_slide_does_not_wait_for_the_singer():
    print("\ntest_first_slide_does_not_wait_for_the_singer")
    s = CueScheduler(_cues([0.0, 10.0, 20.0]))
    f = s.open(100.0)
    check(f is not None and f.slide_index == 0, "opening the deck shows slide 0")
    check(s.open(101.0) is None, "opening twice does nothing")
    print("  slide 0 goes up with the deck, before any audio arrives")


def test_cue_fires_early_by_the_margin():
    print("\ntest_cue_fires_early_by_the_margin")
    s = CueScheduler(_cues([0.0, 10.0]), margin=0.35)
    s.open(0.0)                       # slide 0 is up with the deck
    check(s.tick(0.0, 9.5) is None, "not due yet")
    f = s.tick(0.0, 9.7)
    check(f is not None and f.slide_index == 1,
          "a cue fires once the estimate is within the margin")
    print("  a slide is allowed to be early, never late")


def test_a_forward_jump_collapses_to_its_destination():
    print("\ntest_a_forward_jump_collapses_to_its_destination")
    s = CueScheduler(_cues([0.0, 10.0, 20.0, 30.0, 40.0]),
                     first_slide_immediately=False)
    f = s.tick(0.0, 35.0)
    check(f is not None and f.slide_index == 3,
          f"landed on slide {f.slide_index if f else None}, not the destination")
    check(f is not None and f.skipped == 3, "reported what it skipped")
    check(s.tick(0.0, 35.0) is None, "nothing left due at that position")
    print("  four due cues showed one slide, not a flash through four")


def test_the_deck_follows_the_song_backwards():
    """A band going round again is the commonest thing they do.

    It is also the one thing a forward-only scheduler cannot follow: every cue
    it has already fired is behind it, so nothing is due until the repeat
    catches back up to where the deck was parked. Measured on a spliced repeat,
    the estimator re-anchored 8.6 s after the change and the right slide still
    took 17.5 s to appear — the wrong words on the screen for the whole repeat,
    with the position known the entire time.
    """
    print("\ntest_the_deck_follows_the_song_backwards")
    s = CueScheduler(_cues([0.0, 10.0, 20.0, 30.0, 40.0]), margin=0.35)
    s.open(0.0)
    for song in (10.0, 20.0, 30.0):
        s.tick(0.0, song)
    # The estimator finds them back at the second slide and says so by having
    # re-anchored — which is the only thing that licenses a backward move.
    f = s.tick(0.0, 12.0, epoch=1)
    check(f is not None and f.slide_index == 1,
          f"the deck stayed on slide {f.slide_index if f else None} through the repeat")
    check(f is not None and f.rewound, "the rewind was not reported as one")
    # ...and then carries on forwards from there rather than jumping back ahead.
    check(s.tick(0.0, 15.0, epoch=1) is None, "nothing is due mid-slide")
    nxt = s.tick(0.0, 21.0, epoch=1)
    check(nxt is not None and nxt.slide_index == 2,
          "the deck did not resume forwards after following the repeat")
    print("  the deck went back with the band, then carried on")


def test_the_deck_rewinds_only_a_slide_at_a_time_it_needs_to():
    """A re-anchor that lands where the deck already is must not re-show it."""
    print("\ntest_the_deck_rewinds_only_a_slide_at_a_time_it_needs_to")
    s = CueScheduler(_cues([0.0, 10.0, 20.0, 30.0]), margin=0.35)
    s.open(0.0)
    s.tick(0.0, 10.0)
    check(s.tick(0.0, 10.5, epoch=1) is None,
          "a re-anchor onto the slide already showing re-showed it")
    check(s.tick(0.0, 12.0, epoch=2) is None,
          "a re-anchor that changes nothing still moved the deck")
    print("  a re-anchor that lands on the current slide leaves it alone")


def test_jitter_does_not_walk_the_deck_backwards():
    """The guard on the guard: an estimate wanders, and a deck must not.

    Wander is smoothed into the estimator's fit and never increments its
    re-anchor count, so the deck is never offered the chance to follow it.
    """
    print("\ntest_jitter_does_not_walk_the_deck_backwards")
    s = CueScheduler(_cues([0.0, 10.0, 20.0]), margin=0.35)
    s.open(0.0)
    f = s.tick(0.0, 10.0)
    check(f is not None and f.slide_index == 1, "sanity: slide 1 is up")
    moved = [s.tick(0.0, song) for song in (9.5, 10.4, 8.6, 10.8, 9.1)]
    check(all(m is None for m in moved),
          "a second of wander round a cue boundary re-showed a slide")
    print("  a wandering estimate left the screen alone")


def _fan_noise(seconds: float, sr: int, level: float, seed: int = 3):
    """Low-frequency rumble: what a laptop cooling fan looks like to a mic."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    white = rng.standard_normal(n)
    # Leaky integrator ~ a one-pole low pass: nearly all energy below a few
    # hundred Hz, which is where fan noise actually lives.
    out = np.zeros(n)
    a = 0.995
    for i in range(1, n):
        out[i] = a * out[i - 1] + (1 - a) * white[i]
    out /= max(float(np.sqrt(np.mean(out ** 2))), 1e-12)
    return (out * level).astype(np.float32)


def _music(seconds: float, sr: int, level: float, seed: int = 4):
    """Broadband signal standing in for music: energy well above the rumble."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    sig = rng.standard_normal(n)
    sig /= max(float(np.sqrt(np.mean(sig ** 2))), 1e-12)
    return (sig * level).astype(np.float32)


def _detect(signal, sr: int, use_high_pass: bool) -> float | None:
    from src.acoustic_position import onset_level
    d = OnsetDetector()
    blk = int(0.1 * sr)
    for i in range(0, len(signal) - blk + 1, blk):
        seg = signal[i:i + blk]
        lvl = onset_level(seg) if use_high_pass else float(
            np.sqrt(np.mean(np.asarray(seg, dtype=np.float64) ** 2)))
        got = d.feed(lvl, (i + blk) / sr)
        if got is not None:
            return got
    return None


def test_onset_survives_the_fans():
    """The failure that lost the opening slides of a live run.

    Broadband level cannot find quiet music under loud fans: measured on this
    machine, a room reads 0.00422 RMS idle and about eight times that with the
    fans up under transcription, while the speakers are capped at 30 %. The
    music never clears a broadband threshold, the song is never located, and
    the first slides are simply missed. High-frequency content separates them,
    because fan noise has almost none.
    """
    print("\ntest_onset_survives_the_fans")
    sr = 16000
    room = 6.0
    fans = _fan_noise(room, sr, 0.034)                 # fans at full tilt
    quiet_music = _music(10.0, sr, 0.012)              # 30 % speakers
    tail_fans = _fan_noise(10.0, sr, 0.034, seed=9)
    signal = np.concatenate([fans, quiet_music + tail_fans])

    broad = _detect(signal, sr, use_high_pass=False)
    high = _detect(signal, sr, use_high_pass=True)
    check(broad is None or abs(broad - room) > 1.0,
          "broadband was expected to struggle here; if it now works, "
          "re-check whether the high-pass measure is still needed")
    check(high is not None, "high-pass detector never found the music")
    if high is not None:
        check(abs(high - room) <= 1.0,
              f"high-pass put the downbeat at {high:.2f}s, true {room:.2f}s")
        print(f"  broadband: {'never' if broad is None else f'{broad:.2f}s'};  "
              f"high-pass: {high:.2f}s against a true {room:.2f}s")


def test_onset_is_not_started_by_the_room_alone():
    print("\ntest_onset_is_not_started_by_the_room_alone")
    sr = 16000
    signal = _fan_noise(12.0, sr, 0.03)
    got = _detect(signal, sr, use_high_pass=True)
    check(got is None, f"an empty room started the song at {got}")
    print("  twelve seconds of room noise is not a downbeat")


def test_a_distinctive_phrase_anchors_on_its_own():
    """Cold start: waiting for a second window costs a hop of a live song."""
    print("\ntest_a_distinctive_phrase_anchors_on_its_own")
    pos = AcousticPosition(song_with_repeated_tag())
    pos.observe(words_at(VERSE_C, 50.0))
    check(pos.anchored, "one distinctive verse is enough to start driving")
    got = pos.predict(52.0)
    check(got is not None and abs(got - 52.0) < 1.5,
          f"predicted {got} for a true 52.0s")

    weak = AcousticPosition(song_with_repeated_tag())
    weak.observe(words_at(TAG, 30.0))
    check(not weak.anchored,
          "a six-times tag must still not start the song on its own")
    print("  distinctive words anchor immediately; ambiguous ones still wait")


def test_cues_do_not_fire_without_a_position():
    print("\ntest_cues_do_not_fire_without_a_position")
    s = CueScheduler(_cues([0.0, 10.0]), first_slide_immediately=False)
    check(s.tick(0.0, None) is None, "no estimate, no move")
    print("  an unanchored follower leaves the screen alone")


def main() -> int:
    for fn in [
        test_word_timeline_is_ordered,
        test_line_span_is_clamped_to_singing_rate,
        test_distinctive_words_anchor_the_song,
        test_repeated_tag_cannot_move_the_anchor,
        test_a_real_jump_still_re_anchors,
        test_a_weak_reading_cannot_destroy_a_case,
        test_a_held_section_is_followed_back,
        test_a_repeat_noticed_late_is_still_a_repeat,
        test_two_readings_at_once_are_one_reading,
        test_rate_is_clamped,
        test_silence_yields_no_observation,
        test_confidence_goes_stale,
        test_first_slide_does_not_wait_for_the_singer,
        test_cue_fires_early_by_the_margin,
        test_a_forward_jump_collapses_to_its_destination,
        test_the_deck_follows_the_song_backwards,
        test_the_deck_rewinds_only_a_slide_at_a_time_it_needs_to,
        test_jitter_does_not_walk_the_deck_backwards,
        test_onset_survives_the_fans,
        test_onset_is_not_started_by_the_room_alone,
        test_a_distinctive_phrase_anchors_on_its_own,
        test_cues_do_not_fire_without_a_position,
    ]:
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print("\nall acoustic position tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
