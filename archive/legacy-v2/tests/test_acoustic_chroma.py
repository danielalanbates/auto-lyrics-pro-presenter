"""Unit tests for chroma position tracking.

    .venv/bin/python -m tests.test_acoustic_chroma

These use ninety seconds of a real room capture rather than synthesised chords,
and the first version did not — which is worth recording, because the synthetic
fixture failed in ways that said nothing about the code. Chords built from sine
tones are spectrally sparse, so a little added noise swamps their chroma in a
way it never swamps a band; a progression repeated to make a "song" is exactly
periodic, so every window genuinely matches three places and the locator was
marked wrong for correctly refusing to choose; and a random walk of roots
collides with itself under transposition, so a capo test failed on coincidence.
Real audio has none of those pathologies, a ninety-second slice runs in a few
seconds, and the module is about audio.

The test that matters most is `test_a_repeated_bar_does_not_flip_the_answer`.
It encodes a real failure: on a vamp the tracker alternated between the held bar
at 118 s and a spurious match at 281 s on consecutive windows, driving the deck
to a slide from another verse and back twice a second.
"""

import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.acoustic_chroma import (  # noqa: E402
    ChromaLocator,
    ChromaTracker,
    chromagram,
    rotate,
)

SR = 16000
REC = REPO / "tests" / "recordings"
FAILURES: list[str] = []
SKIPPED: list[str] = []

# A stretch of song with singing in it, away from the intro and the outro.
SLICE = (30.0, 120.0)


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL  {msg}")
    return cond


def _load() -> tuple[np.ndarray, np.ndarray] | None:
    """The reference and a second pass through the same room, or None."""
    import soundfile as sf
    a_p, b_p = REC / "who-you-say-i-am-live.wav", REC / "who-you-say-i-am-live-b.wav"
    if not (a_p.exists() and b_p.exists()):
        return None
    a, _ = sf.read(str(a_p), dtype="float32")
    b, _ = sf.read(str(b_p), dtype="float32")
    ra = float(np.sqrt((a.astype(np.float64) ** 2).mean()))
    rb = float(np.sqrt((b.astype(np.float64) ** 2).mean()))
    # The cleaner capture stands in for the studio recording; using the noisier
    # one as the reference costs an order of magnitude and is measured elsewhere.
    ref, other = (b, a) if ra < rb else (a, b)
    lo, hi = int(SLICE[0] * SR), int(SLICE[1] * SR)
    return ref[lo:hi], other[lo:hi]


def _track(loc, audio, query_s=1.0, step_s=0.25, upto=None, tracker=None):
    tr = tracker or ChromaTracker(loc)
    out, t = [], query_s
    end = upto if upto is not None else len(audio) / SR
    while t <= end:
        r = tr.update(audio[int((t - query_s) * SR):int(t * SR)], t)
        if r:
            out.append((t, r.song))
        t += step_s
    return tr, out


# --------------------------------------------------------------------------- #
# features — no audio needed
# --------------------------------------------------------------------------- #

def test_chromagram_is_normalised_and_centred():
    print("\ntest_chromagram_is_normalised_and_centred")
    t = np.arange(int(3.0 * SR)) / SR
    sig = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 330.0)).astype(np.float32)
    c = chromagram(sig, SR)
    check(c.shape[0] == 12, f"twelve pitch classes, got {c.shape[0]}")
    norms = np.linalg.norm(c, axis=0)
    check(np.allclose(norms, 1.0, atol=1e-3),
          f"frames are unit vectors ({norms.min():.3f}..{norms.max():.3f})")
    check(abs(float(c.sum(axis=0).mean())) < 1e-3,
          "frames are centred, so similarity is a correlation and not a constant")
    print(f"  {c.shape[1]} frames, unit norm, centred")


def test_a_chord_lands_on_its_own_pitch_classes():
    print("\ntest_a_chord_lands_on_its_own_pitch_classes")
    t = np.arange(int(3.0 * SR)) / SR
    # A minor: A(9), C(0), E(4), played as pure tones so nothing else is implied.
    pure = sum(np.sin(2 * np.pi * (440.0 * 2 ** ((m - 69) / 12)) * t)
               for m in (69, 72, 76)).astype(np.float32)
    mid = chromagram(pure, SR)[:, 20]
    top = set(np.argsort(mid)[-4:].tolist())
    check({9, 0, 4} <= top, f"A minor's own classes missing from the top four: {sorted(top)}")
    print(f"  A minor -> top four classes {sorted(top)}")


def test_rotate_transposes():
    print("\ntest_rotate_transposes")
    t = np.arange(int(3.0 * SR)) / SR
    pure = sum(np.sin(2 * np.pi * (440.0 * 2 ** ((m - 69) / 12)) * t)
               for m in (69, 72, 76)).astype(np.float32)
    c = chromagram(pure, SR)
    base = set(np.argsort(c[:, 20])[-3:].tolist())
    up = rotate(c, 2)
    got = set(np.argsort(up[:, 20])[-3:].tolist())
    check(got == {(k + 2) % 12 for k in base},
          f"up two semitones gave {sorted(got)} from {sorted(base)}")
    check(np.allclose(np.linalg.norm(up, axis=0), 1.0, atol=1e-3),
          "a transposed frame is still a unit vector")
    print(f"  {sorted(base)} -> {sorted(got)}")


def test_a_fractional_rotation_sits_between_its_neighbours():
    print("\ntest_a_fractional_rotation_sits_between_its_neighbours")
    t = np.arange(int(3.0 * SR)) / SR
    pure = sum(np.sin(2 * np.pi * (440.0 * 2 ** ((m - 69) / 12)) * t)
               for m in (69, 72, 76)).astype(np.float32)
    c = chromagram(pure, SR)
    half = rotate(c, 0.5)
    one = rotate(c, 1.0)
    check(np.linalg.norm(half - c) > 1e-3 and np.linalg.norm(half - one) > 1e-3,
          "half a semitone landed exactly on one of its neighbours")
    check(np.allclose(np.linalg.norm(half, axis=0), 1.0, atol=1e-3),
          "a fractionally rotated frame is still a unit vector")
    print("  half a step sits between the whole steps either side")


# --------------------------------------------------------------------------- #
# locating and following — ninety seconds of a real room
# --------------------------------------------------------------------------- #

def test_a_window_is_found_where_it_came_from():
    print("\ntest_a_window_is_found_where_it_came_from")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, _ = got
    loc = ChromaLocator(ref, SR)
    errs = []
    for end in (20.0, 40.0, 60.0, 80.0):
        r = loc.locate(ref[int((end - 3.0) * SR):int(end * SR)])
        if check(r is not None, f"nothing located for the window ending at {end}s"):
            errs.append(abs(r.song - end))
    check(errs and max(errs) < 1.0, f"worst location error {max(errs) if errs else None}")
    print(f"  worst error {max(errs):.2f}s across four windows")


def test_a_second_pass_through_the_room_is_still_found():
    """The honest case: a different capture, not the reference sliced up."""
    print("\ntest_a_second_pass_through_the_room_is_still_found")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, other = got
    loc = ChromaLocator(ref, SR)
    _, track = _track(loc, other)
    errs = sorted(abs(s - t) for t, s in track)
    med = errs[len(errs) // 2]
    check(med < 1.0, f"median error {med:.2f}s tracking a second room pass")
    print(f"  median error {med:.2f}s over {len(track)} windows")


def test_a_transposed_performance_is_still_found():
    print("\ntest_a_transposed_performance_is_still_found")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, _ = got
    loc = ChromaLocator(ref, SR)
    q = chromagram(ref[int(37.0 * SR):int(41.0 * SR)], SR, loc.hop_s)
    # Hand the locator a chromagram already shifted three semitones, as a band
    # with a capo would produce, and see whether the key search undoes it.
    best, best_i = None, None
    for semis in range(12):
        s = loc._scores(rotate(rotate(q, 3), semis))
        if s.size and (best is None or s.max() > best):
            best, best_i = s.max(), int(np.argmax(s)) + q.shape[1]
    check(best_i is not None and abs(best_i * loc.hop_s - 41.0) < 1.5,
          f"a capoed performance was placed at "
          f"{None if best_i is None else best_i * loc.hop_s:.1f}s, expected ~41s")
    print(f"  found three semitones up at {best_i * loc.hop_s:.1f}s")


def test_a_repeated_bar_does_not_flip_the_answer():
    print("\ntest_a_repeated_bar_does_not_flip_the_answer")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, other = got
    loc = ChromaLocator(ref, SR)
    # Track in, then hold on one bar six times over, as a band vamping does.
    bar = other[int(56.0 * SR):int(60.0 * SR)]
    perf = np.concatenate([other[:int(60.0 * SR)]] + [bar] * 6)
    _, track = _track(loc, perf)
    during = [s for t, s in track if t > 61.0]
    check(len(during) > 10, "the hold produced readings at all")
    if during:
        jumps = sum(1 for a, b in zip(during, during[1:]) if abs(b - a) > 6.0)
        check(jumps <= 2,
              f"the answer jumped across the song {jumps} times during a held bar")
        print(f"  {jumps} jump(s) across {len(during)} windows of a held bar")


def test_the_tracker_follows_a_band_that_goes_back():
    print("\ntest_the_tracker_follows_a_band_that_goes_back")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, other = got
    loc = ChromaLocator(ref, SR)
    # Play to 60 s, then go round again from 40 s.
    perf = np.concatenate([other[:int(60.0 * SR)], other[int(40.0 * SR):]])
    _, track = _track(loc, perf)
    after = [(t, s) for t, s in track if 61.0 < t <= 66.0]
    check(bool(after), "no readings just after the repeat")
    if after:
        best = min(after, key=lambda p: abs(p[1] - (40.0 + p[0] - 60.0)))
        err = abs(best[1] - (40.0 + best[0] - 60.0))
        check(err < 3.0, f"after going back the tracker was {err:.1f}s out")
        print(f"  followed the repeat back within {err:.2f}s, {best[0] - 60.0:.2f}s after it")


def test_silence_does_not_move_the_answer():
    print("\ntest_silence_does_not_move_the_answer")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    ref, other = got
    loc = ChromaLocator(ref, SR)
    tr, track = _track(loc, other, upto=40.0)
    before = track[-1][1]
    r = tr.update(np.zeros(int(1.0 * SR), dtype=np.float32), 41.0)
    check(r is not None, "a silent window produced no reading at all")
    if r:
        check(abs(r.song - (before + 1.0)) < 4.0,
              f"silence moved the answer from {before:.1f}s to {r.song:.1f}s")
    print("  a silent window leaves the answer where it was")


# --------------------------------------------------------------------------- #
# the follower itself, with no microphone and no ProPresenter
# --------------------------------------------------------------------------- #

class _Bridge:
    """Stands in for ProPresenter: remembers what it was told to show."""

    def __init__(self):
        self.shown: list[int] = []

    def go_to_slide(self, index):
        self.shown.append(index)
        return True

    def verify_slide(self, index):
        return True


def test_the_follower_drives_slides_from_harmony():
    """The product path, not the algorithm: buffers in, slide changes out.

    `ListenFollower` reads the wall clock directly, so the test owns the clock
    and hands it a performance one block at a time — which is also the only way
    to run this without a microphone, a room and ProPresenter.
    """
    print("\ntest_the_follower_drives_slides_from_harmony")
    got = _load()
    if got is None:
        SKIPPED.append("no recordings"); print("  skipped: no recordings"); return
    import time as _time
    from src import follow_listen as fl
    from src.lyrics_source import LyricSlide

    ref, other = got
    # A deck whose slides land every ten seconds of the ninety-second slice.
    slides = [LyricSlide(index=i, text=f"line {i}\nsecond line {i}",
                         start_s=float(i * 10), end_s=float(i * 10 + 10),
                         section=f"s{i // 2}", line_times=[float(i * 10)])
              for i in range(9)]

    clock = {"t": 1000.0}
    real = _time.time
    _time.time = lambda: clock["t"]
    try:
        bridge = _Bridge()
        f = fl.ListenFollower(bridge, slides, "test", config=None,
                              capture_latency=0.0, reference=ref)
        check(f.chroma is not None, "a reference should have built a chroma tracker")
        f.open_deck()
        # Play the *other* capture through it, a second at a time.
        t = 1.0
        while t <= 70.0:
            clock["t"] = 1000.0 + t
            f.on_audio(other[int((t - 1.0) * SR):int(t * SR)], SR)
            f.tick()
            t += 0.25
    finally:
        _time.time = real

    check(len(bridge.shown) >= 5,
          f"only {len(bridge.shown)} slide changes over seventy seconds")
    check(bridge.shown == sorted(bridge.shown),
          f"slides went backwards without the band doing: {bridge.shown}")
    pos = f._harmony_position(clock["t"])
    check(pos is not None and abs(pos - 70.0) < 3.0,
          f"the follower thought the song was at {pos}, not ~70s")
    print(f"  {len(bridge.shown)} slides driven; position {pos:.1f}s against a true 70.0s")


def test_no_reference_leaves_the_word_route_alone():
    print("\ntest_no_reference_leaves_the_word_route_alone")
    from src import follow_listen as fl
    from src.lyrics_source import LyricSlide
    slides = [LyricSlide(index=i, text=f"line {i}", start_s=float(i * 10),
                         end_s=float(i * 10 + 10), section="s", line_times=[float(i * 10)])
              for i in range(4)]
    f = fl.ListenFollower(_Bridge(), slides, "test", capture_latency=0.0)
    check(f.chroma is None, "no reference should mean no chroma tracker")
    check(f._harmony_position(123.0) is None, "and no harmony position to read")
    print("  without a reference the follower is unchanged")


def main() -> int:
    for fn in [
        test_chromagram_is_normalised_and_centred,
        test_a_chord_lands_on_its_own_pitch_classes,
        test_rotate_transposes,
        test_a_fractional_rotation_sits_between_its_neighbours,
        test_a_window_is_found_where_it_came_from,
        test_a_second_pass_through_the_room_is_still_found,
        test_a_transposed_performance_is_still_found,
        test_a_repeated_bar_does_not_flip_the_answer,
        test_the_tracker_follows_a_band_that_goes_back,
        test_silence_does_not_move_the_answer,
        test_the_follower_drives_slides_from_harmony,
        test_no_reference_leaves_the_word_route_alone,
    ]:
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print(f"\nall chroma tests passed{f' ({len(SKIPPED)} skipped)' if SKIPPED else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
