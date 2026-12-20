"""Unit tests for the hundred-song proving harness — no audio, no network, no ProPresenter.

    .venv/bin/python -m tests.test_live_hundred

Three things are pinned down here, because each one decides whether a run
that says PASS means what the goal means:

  * the scoring rule — text-equal chorus copies are right, a slide that goes
    up a tenth of a second after the first word is STRICT-wrong, the RECOVERY
    exemption is exactly eight seconds after the change is audible, and the
    delay after the second-to-last word is `build_cues`' own arithmetic;
  * the pool — the same seed gives the same hundred, the kinds are all there,
    and no song is silently used twice for the same mutation;
  * the bookkeeping — resume skips verdicts and re-runs errors, the streak
    resets on a failure, and the exit code is 0 only on the full hundred.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from src.lyrics_source import LyricSlide  # noqa: E402
from tests import live_hundred as lh  # noqa: E402
from tests import pool as pool_mod  # noqa: E402
from tests.live_hundred import (  # noqa: E402
    FakeBridge, TruthLine, deck_lines, exempt_windows, load_done, render_segments,
    report, score_case, second_to_last_word_time, select_cases, spliced_lines, streaks,
)

FAILURES: list[str] = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL  {msg}")
    return cond


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #

def _deck():
    """Verse, chorus, verse, chorus — the chorus is text-equal both times.

    Lines every 4 s from t=10; two lines per slide, `line_times` populated the
    way `to_slides` populates them, sections labelled the way `_label_sections`
    labels a repeat (same name for both copies).
    """
    spec = [
        ("verse 1", ["morning light on the water", "we rise to meet the day"]),
        ("section a", ["sing it out sing it loud", "every heart every voice"]),
        ("verse 2", ["evening falls on the river", "we rest and drift away"]),
        ("section a", ["sing it out sing it loud", "every heart every voice"]),
        ("verse 3", ["stars above the still water", "we find our way back home"]),
    ]
    out, t = [], 10.0
    for i, (section, lines) in enumerate(spec):
        times = [t, t + 4.0]
        out.append(LyricSlide(index=i, text="\n".join(lines), start_s=times[0],
                              end_s=t + 8.0, section=section, line_times=times))
        t += 8.0
    return out


def _perfect_shown(deck, early=1.0):
    return [(0.0, 0)] + [(s.start_s - early, s.index) for s in deck[1:]]


# --------------------------------------------------------------------------- #
# the scoring rule
# --------------------------------------------------------------------------- #

def test_perfect_run_is_strict():
    print("\ntest_perfect_run_is_strict")
    deck = _deck()
    sc = score_case(deck, deck_lines(deck), _perfect_shown(deck))
    check(sc.scored == 10, f"expected 10 scored lines, got {sc.scored}")
    check(sc.strict and sc.recovery, "a slide up 1 s before every first word must pass both")
    check(len(sc.handoffs) == 5, f"expected 5 hand-offs, got {len(sc.handoffs)}")
    leads = sc.leads()
    check(all(abs(l - 1.0) < 1e-6 for l in leads[1:]), f"leads should all be 1.0 s: {leads}")


def test_chorus_copy_counts_as_right():
    print("\ntest_chorus_copy_counts_as_right")
    deck = _deck()
    # The follower shows slide 3 (second chorus copy) where the deck's order
    # says slide 1, and slide 1 where it says 3. Same words on the screen.
    shown = [(0.0, 0), (17.0, 3), (25.0, 2), (33.0, 1), (41.0, 4)]
    sc = score_case(deck, deck_lines(deck), shown)
    check(sc.strict, f"text-equal chorus copy must be right; wrong={[(v.t, v.shown) for v in sc.wrong]}")
    # ...and a verse shown in the chorus's place is not.
    shown = [(0.0, 0), (17.0, 2), (25.0, 2), (33.0, 3), (41.0, 4)]
    sc = score_case(deck, deck_lines(deck), shown)
    check(not sc.strict, "a verse up while the chorus is sung must fail")
    check([v.t for v in sc.wrong] == [18.0, 22.0], f"wrong lines should be the first chorus: {[v.t for v in sc.wrong]}")


def test_a_tenth_late_is_strict_wrong():
    print("\ntest_a_tenth_late_is_strict_wrong")
    deck = _deck()
    shown = _perfect_shown(deck)
    shown[2] = (deck[2].start_s + 0.1, 2)       # verse 2 goes up 0.1 s after its first word
    sc = score_case(deck, deck_lines(deck), shown)
    check(not sc.strict, "0.1 s after the first word is late, and late fails STRICT")
    check(not sc.recovery, "no unplanned change: RECOVERY has nothing to forgive")
    bad = [v for v in sc.wrong]
    check(len(bad) == 1 and bad[0].t == deck[2].start_s, f"exactly the late line should be wrong: {[(v.t, v.shown) for v in bad]}")
    h = [h for h in sc.handoffs if h.t == deck[2].start_s][0]
    check(h.up_at is not None and abs(h.lead + 0.1) < 1e-6, f"a late hand-off reports its lead as -0.1 s: {h}")
    # Exactly on the first word is on time.
    shown[2] = (deck[2].start_s, 2)
    check(score_case(deck, deck_lines(deck), shown).strict, "up at the first word's own instant counts as before it")


def test_second_to_last_word_delay():
    print("\ntest_second_to_last_word_delay")
    # Outgoing line of four words at t=10, incoming at t=14, rate 2 w/s: the
    # words take 2 s, so the second-to-last word is 2/4 of the way along → 11.0.
    w2 = second_to_last_word_time(10.0, "we rise to meet", 14.0, rate=2.0)
    check(abs(w2 - 11.0) < 1e-9, f"second-to-last word should be at 11.0 s, got {w2}")
    # Across an instrumental the span is clamped to the words, not the gap.
    w2 = second_to_last_word_time(10.0, "we rise to meet", 40.0, rate=2.0)
    check(abs(w2 - 11.0) < 1e-9, f"a 30 s gap must not push the word into the break: {w2}")
    # Tight hand-off: the gap is shorter than the words take.
    w2 = second_to_last_word_time(10.0, "we rise to meet", 11.0, rate=2.0)
    check(abs(w2 - 10.5) < 1e-9, f"gap-limited: 10 + 0.5*1 = 10.5, got {w2}")

    deck = _deck()
    shown = _perfect_shown(deck)
    rate = 2.0
    # Verse 2 (slide 2, first word at 26.0) goes up at 25.6. The outgoing line
    # is the chorus's second line at 22.0, "every heart every voice" — four
    # words: sung = min(4, 4/2) = 2.0, word2 at 22 + 2/4*2.0 = 23.0 →
    # delay = 25.6 - 23.0 = 2.6.
    shown[2] = (25.6, 2)
    sc = score_case(deck, deck_lines(deck), shown, rate=rate)
    h = [h for h in sc.handoffs if h.t == 26.0][0]
    check(h.word2_t is not None and abs(h.word2_t - 23.0) < 1e-6, f"word2_t {h.word2_t} != 23.0")
    check(h.delay is not None and abs(h.delay - 2.6) < 1e-6, f"delay {h.delay} != 2.6")
    s = sc.summary()
    check(s["worst_delay"] == 2.6, f"summary worst_delay {s['worst_delay']}")
    # The opening slide has no previous slide, so no delay.
    check(sc.handoffs[0].delay is None and sc.handoffs[0].word2_t is None, "slide 0 has no second-to-last-word delay")


def test_recovery_exemption_window():
    print("\ntest_recovery_exemption_window")
    deck = _deck()
    truth = deck_lines(deck)
    # A change at 33.0 (say the band skipped straight here). Wrong slide
    # until 40.0: the lines at 34 and 38 are inside the 8 s window after the
    # first line that reveals the change (34.0 → exempt until 42.0).
    changes = [(33.0, "skipped section a")]
    shown = [(0.0, 0), (17.0, 1), (25.0, 2), (40.5, 4)]        # slide 3 never shown; 4 up late
    sc = score_case(deck, deck_lines(deck), shown, changes)
    win = exempt_windows(truth, changes)
    check(win == [(33.0, 42.0)], f"window should be [33, 42): {win}")
    check(not sc.strict, "STRICT never forgives")
    check(sc.recovery, f"lines at 34 and 38 are inside the window: wrong={[(v.t, v.exempt) for v in sc.wrong]}")
    rec = sc.recoveries[0]
    check(rec["recovered_s"] == 7.5, f"screen right at 40.5 → recovered 7.5 s after 33.0: {rec}")
    check(rec["wrong_lines"] == 2, f"two lines were wrong before recovery: {rec}")
    # Now the screen only comes right at 43.0 — past the window: the line at
    # 42.0 (slide 4, second line) is not exempt, and RECOVERY fails too.
    shown = [(0.0, 0), (17.0, 1), (25.0, 2), (43.0, 4)]
    sc = score_case(deck, deck_lines(deck), shown, changes)
    check(not sc.recovery, "a line 8 s after the change is audible is not forgiven")
    check(sc.recoveries[0]["recovered_s"] == 10.0, f"recovered_s {sc.recoveries[0]['recovered_s']} != 10.0")


def test_vamp_window_opens_when_singing_resumes():
    print("\ntest_vamp_window_opens_when_singing_resumes")
    deck = _deck()
    # A vamp before verse 2: the hold begins at 26.0 (the section's downbeat)
    # and nothing is sung for twelve seconds; the change is audible in the
    # words only at 38.0, so the window runs to 46.0, not to 34.0.
    truth = [TruthLine(ln.t if ln.t < 26.0 else ln.t + 12.0, ln.text) for ln in deck_lines(deck)]
    win = exempt_windows(truth, [(26.0, "vamp before verse 2")])
    check(win == [(26.0, 46.0)], f"vamp window should close 8 s after singing resumes: {win}")


def test_unscored_lines_and_never_up():
    print("\ntest_unscored_lines_and_never_up")
    deck = _deck()
    truth = deck_lines(deck) + [TruthLine(30.0, "an ad lib the deck never carries at all")]
    shown = [(0.0, 0), (17.0, 1)]                # the follower died after slide 1
    sc = score_case(deck, truth, shown)
    check(sc.scored == 10, f"the ad-lib must not be scored: {sc.scored}")
    # Four lines before it died — and the second chorus's two as well, because
    # slide 1 still carries those words (the copy rule above); the verses
    # either side of it are the wrong ones.
    check(not sc.strict and sc.right == 6, f"six lines right (slide 1 covers both choruses): {sc.right}")
    s = sc.summary()
    check(s["never_up"] == 2, f"two hand-offs (verse 2, verse 3) never went up: {s['never_up']}")


# --------------------------------------------------------------------------- #
# truth on a spliced clock
# --------------------------------------------------------------------------- #

def test_spliced_truth_and_render():
    print("\ntest_spliced_truth_and_render")
    from tests.live_flow import build
    deck = _deck()
    sr = 16000
    audio = np.zeros(int(50.0 * sr), dtype=np.float32)
    perf = build(audio, deck, "repeat")
    check(perf is not None, "the fixture deck must be spliceable")
    if perf is None:
        return
    truth = spliced_lines(deck, perf.segments)
    check(len(truth) == 12, f"a repeated one-slide section adds its two lines: {len(truth)}")
    a, b = perf.segments[1].song_start, perf.segments[1].song_start + perf.segments[1].dur
    change = perf.changes[0][0]
    repeated = [ln for ln in truth if change <= ln.t < change + (b - a)]
    check(len(repeated) == 2, f"the two repeated lines sit right after the change: {[ln.t for ln in repeated]}")
    check(all(ln.t >= 0 for ln in truth) and truth == sorted(truth, key=lambda x: x.t), "truth is sorted")

    skip = build(audio, deck, "skip")
    truth = spliced_lines(deck, skip.segments)
    check(len(truth) == 8, f"a skipped one-slide section drops its two lines: {len(truth)}")

    vamp = build(audio, deck, "vamp")
    truth = spliced_lines(deck, vamp.segments)
    check(len(truth) == 10, f"a vamp sings every line: {len(truth)}")
    held = vamp.segments[1]
    after = [ln for ln in truth if ln.t >= held.perf_start]
    check(after and abs(after[0].t - (held.perf_start + held.dur)) < 1e-6,
          f"first line after the hold lands when the hold ends: {after[0].t if after else None}")

    # Rendering the same plan at 44.1 kHz stereo gives the same durations.
    a44 = np.zeros((int(50.0 * 44100), 2), dtype=np.float32)
    out = render_segments(a44, vamp.segments, 44100)
    check(abs(len(out) / 44100 - vamp.duration) < 0.002, f"rendered {len(out)/44100:.3f}s vs plan {vamp.duration:.3f}s")
    check(pool_mod.mutation_plan(deck, 50.0, "vamp")["perf_duration"] == round(vamp.duration, 3),
          "the pool's plan and build agree on the vamp's length")


# --------------------------------------------------------------------------- #
# the pool
# --------------------------------------------------------------------------- #

def _synthetic_straight(n: int) -> list[dict]:
    rows = []
    genres = ["Alternative", "Pop", "Rock", "Holiday", "Country"]
    for i in range(n):
        deck = _deck()
        # Give every song a different title and a different timescale so no
        # two are identical, and let a third of them be too short to splice.
        scale = 1.0 + (i % 7) * 0.1
        slides = [LyricSlide(index=s.index, text=s.text + f" {i}", start_s=s.start_s * scale,
                             end_s=s.end_s * scale, section=s.section,
                             line_times=[t * scale for t in s.line_times]) for s in deck]
        if i % 3 == 0:
            slides = slides[:4]
        rows.append({"title": f"Song {i}", "artist": f"Artist {i % 11}",
                     "genre": genres[i % len(genres)], "duration": 60.0 * scale,
                     "path": f"/music/{i}.m4a", "slides": pool_mod.slides_to_json(slides)})
    return rows


def _synthetic_covers(n: int) -> list[dict]:
    return [{"id": f"cover:live-{i}", "kind": "cover", "title": f"Live {i}", "artist": "Band",
             "genre": "Christian & Gospel", "duration": 300.0,
             "play": {"how": "music_app", "track": f"Live {i}", "playlist": "My Praise", "capture": None},
             "deck": {"how": "studio", "slides": pool_mod.slides_to_json(_deck())},
             "truth": {"source": "live-stamps", "lines": [{"t": 10.0, "text": "x"}]}}
            for i in range(n)]


def test_pool_is_deterministic_and_mixed():
    print("\ntest_pool_is_deterministic_and_mixed")
    straight = _synthetic_straight(68)
    covers = _synthetic_covers(10)
    a = pool_mod.build_pool(straight, covers, [], seed=0)
    b = pool_mod.build_pool(straight, covers, [], seed=0)
    check(json.dumps(a) == json.dumps(b), "same seed, same hundred")
    c = pool_mod.build_pool(straight, covers, [], seed=1)
    check([x["id"] for x in a] != [x["id"] for x in c], "a different seed changes the order")
    check(len(a) == 100, f"pool should reach 100, got {len(a)}")
    ct = pool_mod.counts(a)
    check(ct["straight"] == 68 and ct["cover"] == 10, f"straight/cover counts wrong: {ct}")
    check(ct["repeat"] + ct["skip"] + ct["vamp"] == 22, f"mutations should fill to 100: {ct}")
    check(max(ct["repeat"], ct["skip"], ct["vamp"]) - min(ct["repeat"], ct["skip"], ct["vamp"]) <= 1,
          f"mutation types should be within one of each other: {ct}")
    ids = [x["id"] for x in a]
    check(len(set(ids)) == len(ids), "case ids are unique")
    check(sorted(x["n"] for x in a) == list(range(1, 101)), "run numbers are 1..100")
    # One mutation per song while the corpus allows it.
    per_song: dict[str, int] = {}
    for x in a:
        if x["kind"] in pool_mod.MUTATIONS:
            per_song[x["title"]] = per_song.get(x["title"], 0) + 1
    check(max(per_song.values()) == 1, f"no song should carry two splices when 45 are eligible: {per_song}")
    # Every mutation case's plan is a real plan and its song is long enough.
    for x in a:
        if x["kind"] in pool_mod.MUTATIONS:
            p = x["play"]
            check(p["how"] == "performance" and p["mutation"] == x["kind"]
                  and p["change_at"] > 0 and len(x["deck"]["slides"]) >= pool_mod.MIN_MUTATION_SLIDES,
                  f"malformed mutation case {x['id']}")
    genres = {x["genre"] for x in a if x["kind"] in pool_mod.MUTATIONS}
    check(len(genres) >= 4, f"splices should be spread across genres: {genres}")
    for x in a:
        for key in ("id", "kind", "title", "artist", "duration", "play", "deck", "truth", "n"):
            check(key in x, f"{x.get('id')} lacks {key}")
        check(x["truth"].get("source") and x["play"].get("how") and x["deck"].get("how"),
              f"{x['id']} does not say how it is played, decked and judged")


def test_pool_keeps_room_for_mutations():
    print("\ntest_pool_keeps_room_for_mutations")
    straight = _synthetic_straight(120)
    a = pool_mod.build_pool(straight, _synthetic_covers(5), [], seed=0)
    ct = pool_mod.counts(a)
    check(len(a) == 100, f"{len(a)} cases")
    check(ct["straight"] == 100 - 5 - 9, f"straight must give way to 3 of each mutation: {ct}")
    check(min(ct["repeat"], ct["skip"], ct["vamp"]) >= pool_mod.MIN_PER_MUTATION, f"{ct}")
    # And a thin corpus reuses songs (a second mutation) before giving up.
    small = _synthetic_straight(12)
    b = pool_mod.build_pool(small, [], [], seed=0, target=30)
    ct = pool_mod.counts(b)
    check(len(b) == 12 + min(18, 8 * 3), f"12 straight + up to 3 splices on each of 8 eligible songs: {len(b)} {ct}")


def test_mutation_plan_matches_build():
    print("\ntest_mutation_plan_matches_build")
    from tests.live_flow import build
    deck = _deck()
    audio = np.zeros(int(50.0 * 16000), dtype=np.float32)
    for m in pool_mod.MUTATIONS:
        plan = pool_mod.mutation_plan(deck, 50.0, m)
        perf = build(audio, deck, m)
        check(plan is not None and perf is not None, f"{m}: plan/build missing")
        if plan and perf:
            check(abs(plan["change_at"] - perf.changes[0][0]) < 0.01,
                  f"{m}: plan change {plan['change_at']} vs build {perf.changes[0][0]}")
            check(abs(plan["perf_duration"] - perf.duration) < 0.01,
                  f"{m}: plan duration {plan['perf_duration']} vs build {perf.duration}")
    check(pool_mod.mutation_plan(deck[:4], 50.0, "repeat") is None, "too few slides: no plan")


# --------------------------------------------------------------------------- #
# resume, streak, report
# --------------------------------------------------------------------------- #

def test_resume_streak_and_exit_code():
    print("\ntest_resume_streak_and_exit_code")
    plan = [{"id": f"straight:s{i}", "kind": "straight", "n": i + 1} for i in range(5)]
    rows = [
        {"id": "straight:s0", "status": "pass", "strict": True, "recovery": True},
        {"id": "straight:s1", "status": "pass", "strict": True, "recovery": True},
        {"id": "straight:s2", "status": "fail", "strict": False, "recovery": True},
        {"id": "straight:s3", "status": "error", "why": "boom"},
        {"id": "straight:s2", "status": "pass", "strict": True, "recovery": True},   # re-run later
    ]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "h.jsonl"
        for r in rows:
            lh.append_row(path, r)
        done = load_done(path)
        check(done["straight:s2"]["status"] == "pass", "the latest row for a case wins")
        todo = select_cases(plan, done, resume=True)
        check([c["id"] for c in todo] == ["straight:s3", "straight:s4"],
              f"resume re-runs errors and untouched cases only: {[c['id'] for c in todo]}")
        todo = select_cases(plan, done, resume=True, kinds=["cover"])
        check(todo == [], "kind filter applies")
        todo = select_cases(plan, {}, only=["s4"])
        check([c["id"] for c in todo] == ["straight:s4"], "--only matches by substring")
        todo = select_cases(plan, {}, max_cases=2)
        check(len(todo) == 2, "--max-cases caps the run")

    cur, longest = streaks(rows)
    check((cur, longest) == (1, 2), f"streak resets on the fail, errors do not count: {(cur, longest)}")

    out: list[str] = []
    code = report(plan, done, rows, target=5, out=out.append)
    check(code == 1, "4/5 strict with one error is NOT YET")
    check(any("STRICT   : 3/3" in s for s in out), f"report should count 3 strict of 3 run: {out[:4]}")
    done["straight:s3"] = {"id": "straight:s3", "status": "pass", "strict": True, "recovery": True, "kind": "straight"}
    done["straight:s4"] = {"id": "straight:s4", "status": "pass", "strict": True, "recovery": True, "kind": "straight"}
    code = report(plan, done, rows, target=5, out=out.append)
    check(code == 0, "every planned case strict → exit 0")
    code = report(plan, done, rows, target=6, out=out.append)
    check(code == 1, "five of a planned six is not the bar")


def test_fake_bridge_and_dry_drive():
    print("\ntest_fake_bridge_and_dry_drive")
    b = FakeBridge(clock=lambda: 4.5)
    b.focus_presentation("u1")
    b.go_to_slide(2)
    check(b.shown == [(4.5, 2)] and b.live_slide() == ("u1", 2) and b.verify_slide(2),
          "the fake bridge remembers what it was told on the caller's clock")
    # A drive over windows that hear nothing still opens the deck on slide 0
    # and, seeded at zero, walks the cues on the clock.
    from tests.cover_replay import Window
    deck = _deck()
    windows = [Window(t=float(t), start=max(0.0, t - 12.0), words=[], elapsed=0.5) for t in range(3, 60, 3)]
    shown = lh.dry_drive(deck, windows, 50.0, None, "sid", "t", latency=0.5)
    check(shown and shown[0] == (0.0, 0), f"deck opens on slide 0 at t=0: {shown[:2]}")
    idx = [i for _, i in shown]
    check(idx == sorted(idx), f"nothing heard: the deck must not go backwards: {idx}")


def test_confirm_pairs():
    print("\ntest_confirm_pairs")
    trig = [(0.0, 0), (17.0, 1), (25.0, 2)]
    seen = [(0.2, 0), (17.24, 1)]
    c = lh.confirm_pairs(trig, seen)
    check(c["pp_confirmed"] == 2 and c["pp_unconfirmed"] == [2], f"{c}")
    check(abs(c["pp_delay_worst"] - 0.24) < 1e-6 and abs(c["pp_delay_median"] - 0.22) < 1e-6, f"{c}")


def test_live_listen_truncation():
    print("\ntest_live_listen_truncation")
    from tests.live_listen import _truncate
    res = {"slides": 5, "rows": [(0, 1.0, 0.0, 1.0), (1, 20.0, 21.0, -1.0), (2, 40.0, None, None),
                                 (3, 70.0, None, None), (4, 90.0, None, None)]}
    out = _truncate(dict(res), 60.0)
    check(out["slides"] == 3 and out["reached"] == 2 and out["on_time"] == 1 and out["worst_late"] == 1.0
          and out["truncated_at_s"] == 60.0, f"{out}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            FAILURES.append(f"{t.__name__} raised {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests)} tests, {len(FAILURES)} failure(s)")
    for f in FAILURES:
        print(f"  - {f}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    args = SimpleNamespace()
    raise SystemExit(main())
