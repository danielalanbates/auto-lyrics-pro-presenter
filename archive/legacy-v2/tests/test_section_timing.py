"""Unit tests for the learned, section-aware timing model.

No pytest in this project — run it directly:

    .venv/bin/python -m tests.test_section_timing

The tests that matter most are the ones about *what the learning is keyed on*.
A model that learns per slide number looks identical to this one right up until
somebody re-orders the arrangement, at which point it is silently wrong. So the
arrangement tests below deliberately move the same section to a different index
and require the learned timing to follow it.
"""

import random
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.lyrics_source import LyricSlide  # noqa: E402
from src.section_timing import (  # noqa: E402
    MAX_LEAD,
    MIN_LEAD,
    TimingModel,
    Transition,
    estimate_word_rate,
    reading_time,
    song_key,
    transitions_for,
)
from src.timeline_driver import (  # noqa: E402
    DEFAULT_MIN_DISPLAY,
    build_cues,
)

FAILURES: list[str] = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL  {msg}")
    return cond


def _slides(spec, line_gap=3.0, start=5.0):
    """Build slides from [(section, "line one|line two"), ...] at a steady pace."""
    out, t = [], start
    for i, (section, text) in enumerate(spec):
        lines = text.split("|")
        times = [t + j * line_gap for j in range(len(lines))]
        t = times[-1] + line_gap
        out.append(LyricSlide(index=i, text="\n".join(lines), start_s=times[0],
                              end_s=t, section=section, line_times=times))
    return out


def _store():
    return Path(tempfile.mkdtemp()) / "timing.json"


# --------------------------------------------------------------------------- #


def test_reading_time():
    print("reading_time")
    short = reading_time("come now")
    long = reading_time("and i will sing of your goodness forever and ever amen my soul")
    check(short < long, "a wordier slide must want more reading time")
    check(MIN_LEAD <= short <= MAX_LEAD, f"short lead {short} out of bounds")
    check(MIN_LEAD <= long <= MAX_LEAD, f"long lead {long} out of bounds")
    check(reading_time("") >= MIN_LEAD, "empty text must still return a usable lead")


def test_word_rate():
    print("estimate_word_rate")
    # Four words per line, one line every two seconds -> 2 words/second.
    slides = _slides([("verse 1", "one two three four|five six seven eight"),
                      ("verse 2", "nine ten eleven twelve|a b c d")], line_gap=2.0)
    rate = estimate_word_rate(slides)
    check(abs(rate - 2.0) < 0.3, f"expected ~2.0 w/s, got {rate:.2f}")

    # An instrumental must not be read as very slow singing.
    slides = _slides([("verse 1", "one two three four|five six seven eight")], line_gap=2.0)
    slides.append(LyricSlide(index=1, text="after the break", start_s=200.0,
                             end_s=210.0, section="section a", line_times=[200.0]))
    check(estimate_word_rate(slides) > 1.5,
          "a 190s gap should be excluded, not averaged in as slow singing")


def test_lead_is_seeded_then_learned():
    print("lead_for: seeded from the slide, then learned")
    m = TimingModel(path=_store(), autosave=False)
    sid = song_key("Test Artist", "Test Song")
    tr = Transition("section a", "section b", outgoing_end_s=40.0,
                    incoming_start_s=48.0, incoming_text="here is the bridge line")
    seeded = m.lead_for(sid, tr)
    check(abs(seeded - reading_time(tr.incoming_text)) < 0.01,
          f"unlearned lead should equal reading time, got {seeded:.2f}")

    # The operator keeps advancing 2s after the chorus ends — a 6s lead.
    for _ in range(6):
        m.observe_override(sid, tr, actual_fire_s=42.0)
    learned = m.lead_for(sid, tr)
    check(learned > seeded, f"lead should move toward the operator ({learned:.2f})")
    check(abs(learned - min(MAX_LEAD, 6.0)) < 0.6,
          f"lead should approach the operator's 6.0s (bounded), got {learned:.2f}")


def test_learning_survives_reordering():
    print("learning is keyed on sections, not slide numbers")
    m = TimingModel(path=_store(), autosave=False)
    sid = song_key("Test Artist", "Reorder Song")

    # Sunday: verse, chorus, verse, chorus, bridge. The bridge is slide 4.
    week1 = _slides([("verse 1", "a b c|d e f"), ("section a", "g h i|j k l"),
                     ("verse 2", "m n o|p q r"), ("section a", "g h i|j k l"),
                     ("section b", "the bridge words here|and more of them")])
    tr1 = transitions_for(week1, estimate_word_rate(week1))[4]
    check(tr1.key == "section a→section b", f"unexpected key {tr1.key}")
    for _ in range(6):
        m.observe_override(sid, tr1, actual_fire_s=tr1.incoming_start_s - 4.0)
    learned = m.lead_for(sid, tr1)

    # Next Sunday: an extra chorus, so the bridge is slide 5 instead of 4.
    week2 = _slides([("verse 1", "a b c|d e f"), ("section a", "g h i|j k l"),
                     ("section a", "g h i|j k l"), ("verse 2", "m n o|p q r"),
                     ("section a", "g h i|j k l"),
                     ("section b", "the bridge words here|and more of them")])
    tr2 = transitions_for(week2, estimate_word_rate(week2))[5]
    check(tr2.key == tr1.key, "the same hand-off must produce the same key")
    check(abs(m.lead_for(sid, tr2) - learned) < 0.01,
          "a re-ordered arrangement must keep what the transition learned")

    # And a genuinely different hand-off must NOT inherit it.
    other = Transition("verse 2", "section a", outgoing_end_s=10.0,
                       incoming_start_s=14.0, incoming_text="g h i j k l")
    check(abs(m.lead_for(sid, other) - learned) > 0.3,
          "an unrelated transition must not inherit another's learning")


def test_every_occurrence_shares_the_learning():
    print("one correction applies to every occurrence of that hand-off")
    m = TimingModel(path=_store(), autosave=False)
    sid = song_key("Test Artist", "Repeats")
    slides = _slides([("verse 1", "a b c|d e f"), ("section a", "g h i|j k l"),
                      ("verse 2", "m n o|p q r"), ("section a", "g h i|j k l")])
    trs = transitions_for(slides, estimate_word_rate(slides))
    # Slides 1 and 3 are both "verse→chorus", at different indices.
    check(trs[1].key.endswith("section a") and trs[3].key.endswith("section a"),
          "both chorus entries should key on the same incoming section")
    before = m.lead_for(sid, trs[3])
    for _ in range(5):
        m.observe_override(sid, trs[1], actual_fire_s=trs[1].incoming_start_s - 3.5)
    check(trs[1].key == trs[3].key or m.lead_for(sid, trs[3]) != before,
          "correcting one occurrence should reach the other when the hand-off matches")


def test_persistence_round_trip():
    print("persistence")
    path = _store()
    m = TimingModel(path=path, autosave=False)
    sid = song_key("A", "B")
    tr = Transition("section a", "section b", 40.0, 48.0, "bridge words here now")
    for _ in range(4):
        m.observe_override(sid, tr, 43.0)
    m.observe_latency(0.23)
    m.save()
    check(path.exists(), "save() should create the store")

    m2 = TimingModel(path=path, autosave=False)
    check(abs(m2.lead_for(sid, tr) - m.lead_for(sid, tr)) < 0.01,
          "a reloaded model must plan the same way")
    check(abs(m2.latency.mean - m.latency.mean) < 0.01,
          "measured ProPresenter latency must persist across runs")

    path.write_text("{ this is not json")
    m3 = TimingModel(path=path, autosave=False)
    check(m3.lead_for(sid, tr) > 0, "a corrupt store must not raise, just reset")


def test_latency_bounds():
    print("latency sampling")
    m = TimingModel(path=_store(), autosave=False)
    base = m.latency.mean
    m.observe_latency(45.0)   # a stalled HTTP call, not a transition
    check(m.latency.mean == base, "absurd latency samples must be ignored")
    for _ in range(10):
        m.observe_latency(0.25)
    check(0.2 < m.latency.mean < 0.3, f"latency should converge, got {m.latency.mean:.3f}")


# --------------------------------------------------------------------------- #
# cue construction invariants
# --------------------------------------------------------------------------- #

def _random_song(rng):
    """A synthetic song with verses, choruses and the odd instrumental."""
    spec, sections = [], ["verse 1", "section a", "verse 2", "section a", "section b"]
    for i in range(rng.randint(6, 24)):
        words = " ".join(f"w{j}" for j in range(rng.randint(2, 11)))
        spec.append((sections[i % len(sections)], f"{words}|{words}"))
    slides, t = [], 4.0
    for i, (section, text) in enumerate(spec):
        lines = text.split("|")
        times, cur = [], t
        for _ in lines:
            times.append(cur)
            cur += rng.uniform(1.5, 5.0)
        # Every so often, an instrumental break.
        t = cur + (rng.uniform(8.0, 40.0) if rng.random() < 0.18 else 0.0)
        slides.append(LyricSlide(index=i, text="\n".join(lines), start_s=times[0],
                                 end_s=t, section=section, line_times=times))
    return slides


def test_cue_invariants():
    print("build_cues invariants over 400 synthetic songs")
    rng = random.Random(20260812)
    m = TimingModel(path=_store(), autosave=False)
    late = early = flash = backwards = 0
    for n in range(400):
        slides = _random_song(rng)
        sid = song_key("synthetic", f"song {n}")
        cues = build_cues(slides, model=m, song_id=sid, title=f"song {n}")
        for i, (c, s) in enumerate(zip(cues, slides)):
            if c.fire_at > s.start_s + 1e-6:
                late += 1
            if i and s.start_s - c.fire_at > MAX_LEAD + 0.01:
                early += 1
            if i and c.fire_at < cues[i - 1].fire_at - 1e-6:
                backwards += 1
            if i and c.fire_at - cues[i - 1].fire_at < DEFAULT_MIN_DISPLAY - 1e-6:
                if s.start_s - slides[i - 1].start_s >= DEFAULT_MIN_DISPLAY:
                    flash += 1
    check(late == 0, f"{late} cues fired at or after their own first word")
    check(early == 0, f"{early} cues fired more than {MAX_LEAD}s early")
    check(backwards == 0, f"{backwards} cues went backwards in time")
    check(flash == 0, f"{flash} cues flashed despite having room")


def test_no_model_path_unchanged():
    print("the un-modelled path still behaves as before")
    rng = random.Random(7)
    for _ in range(50):
        slides = _random_song(rng)
        cues = build_cues(slides)
        for i, (c, s) in enumerate(zip(cues, slides)):
            check(c.fire_at <= s.start_s + 1e-6, "un-modelled cue fired late")
            if i:
                check(s.start_s - c.fire_at <= 2.5 + 0.35 + 1e-6,
                      "un-modelled cue exceeded the fixed cap")


def test_lead_never_outruns_the_gap():
    print("a wordy slide after a short gap must not wipe the outgoing line")
    m = TimingModel(path=_store(), autosave=False)
    # Two-word final line, then a long slide arriving almost immediately.
    slides = [
        LyricSlide(0, "hold on\nmy soul", 10.0, 16.0, "verse 1", [10.0, 13.0]),
        LyricSlide(1, "and i will sing of all your goodness every day\nfor ever and ever",
                   16.5, 24.0, "section a", [16.5, 20.0]),
    ]
    sid = song_key("x", "y")
    cues = build_cues(slides, model=m, song_id=sid)
    rate = estimate_word_rate(slides)
    trs = transitions_for(slides, rate)
    encroach = trs[1].outgoing_end_s - cues[1].fire_at
    check(encroach <= 2.0 / rate + 0.01,
          f"fired {encroach:.2f}s before the outgoing line ended (rate {rate:.2f})")
    check(cues[1].fire_at <= slides[1].start_s - MIN_LEAD + 1e-6,
          "must still land before the incoming word")


class _FakeBridge:
    """Enough ProPresenter to drive the learning loop."""

    def __init__(self):
        self.idx = -1

    def go_to_slide(self, index):
        self.idx = index

    def verify_slide(self, index, retries=5, delay=0.2):
        return self.idx == index

    def live_slide_index(self):
        return self.idx


class _Np:
    def __init__(self, key, position):
        self.track_id = self.key = key
        self.name, self.artist, self.album = "Ratchet Song", "Test Artist", ""
        self.duration, self.position, self.playing = 300.0, position, True


def test_clean_play_is_banked_in_the_models_own_frame():
    """A clean play must bank the lead the model planned, not the cue time.

    Cue times have ProPresenter's latency and the poll overshoot already
    subtracted. Bank that number and the model learns lead+shift, plans
    lead+shift next time, then observes lead+2*shift — every gapped hand-off
    creeps toward the maximum over a few services, and nothing in any single
    run looks wrong. The drift is only visible from this invariant, which is
    why it is tested here and not through a simulated run: a fake ProPresenter
    answers instantly, so the shift collapses to zero and the bug hides.
    """
    print("a clean play banks the planned lead, not the shifted cue time")
    from src.timeline_driver import TimelineDriver

    m = TimingModel(path=_store(), autosave=False)
    # A song with a real instrumental, so the lead governs the cue rather than
    # the second-to-last-word rule.
    slides = _slides([("verse 1", "a b c d|e f g h"), ("section a", "i j k l|m n o p"),
                      ("verse 2", "q r s t|u v w x")])
    tail = slides[-1].end_s
    slides.append(LyricSlide(index=3, text="the bridge lands here\nafter a long break",
                             start_s=tail + 25.0, end_s=tail + 35.0,
                             section="section b",
                             line_times=[tail + 25.0, tail + 28.0]))
    sid = song_key("Test Artist", "Ratchet Song")

    SHIFT = 0.55  # a realistic PP latency + poll overshoot
    cues = build_cues(slides, pp_latency=SHIFT, model=m, song_id=sid)

    banked: list[tuple[str, float]] = []
    m.observe_clean_play = lambda s, t, lead, title="": banked.append((t.key, lead))

    driver = TimelineDriver(_FakeBridge(), lambda np_: slides, model=m,
                            probe_overrides=False)
    driver._cues = cues
    driver._trs = transitions_for(slides, estimate_word_rate(slides))
    driver._fired = set(range(len(slides)))
    driver._built_shift = SHIFT
    driver._song_id, driver._title = sid, "Test Artist — Ratchet Song"
    driver._finish_track()

    check(len(banked) == len(slides) - 1,
          f"expected one observation per hand-off, got {len(banked)}")
    for i, (key, lead) in enumerate(banked, start=1):
        planned = slides[i].start_s - (cues[i].fire_at + SHIFT)
        check(abs(lead - planned) < 1e-6,
              f"{key}: banked {lead:.3f}s, planned {planned:.3f}s "
              f"(off by the {SHIFT}s mechanical shift)")


def main() -> int:
    for fn in [
        test_reading_time,
        test_word_rate,
        test_lead_is_seeded_then_learned,
        test_learning_survives_reordering,
        test_every_occurrence_shares_the_learning,
        test_persistence_round_trip,
        test_latency_bounds,
        test_cue_invariants,
        test_no_model_path_unchanged,
        test_lead_never_outruns_the_gap,
        test_clean_play_is_banked_in_the_models_own_frame,
    ]:
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print("\nall timing tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
