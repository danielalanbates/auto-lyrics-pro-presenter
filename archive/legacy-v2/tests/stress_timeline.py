"""Bulletproofing run: drive N songs end-to-end and require a clean streak.

Every song goes through the real chain — LRCLIB lookup, slide grouping, cue
construction, `.pro` export, ProPresenter indexing, triggering, and read-back
verification against ProPresenter's own reported slide index. A song passes only
if EVERY slide fired, in order, and ProPresenter confirmed each one.

The playhead is stepped cue to cue rather than simulated in real time. Real-time
playback of 100 songs is eight hours and would mostly measure `sleep`; stepping
exercises the same trigger and verification path in minutes. What stepping can't
see — pacing — is checked analytically instead: cues must be monotonic, never
late, never a flash, and never further ahead of the lyric than the cap allows.

    python -m tests.stress_timeline --target 100
    python -m tests.stress_timeline --target 20 --keep-decks
"""

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import AppConfig  # noqa: E402
from src.lyrics_source import fetch, to_slides  # noqa: E402
from src.pro_export import DEFAULT_LIBRARY, export_song  # noqa: E402
from src.propresenter_bridge import ProPresenterBridge  # noqa: E402
from src.section_timing import MAX_LEAD, TimingModel, song_key  # noqa: E402
from src.timeline_driver import DEFAULT_MIN_DISPLAY, build_cues  # noqa: E402
from tests.song_corpus import load as load_corpus  # noqa: E402

RETIRED = REPO / "workspace" / "retired-decks"
# Unique per invocation — see the deck-naming comment in run_song().
RUN_ID = f"{int(time.time()) % 100000:05d}"
# The stress run learns from a hundred synthetic plays; that belongs in its own
# store, not in the model a real service has been building up.
STRESS_STORE = REPO / "workspace" / "stress-timing.json"


@dataclass
class FakeNowPlaying:
    track_id: str
    name: str
    artist: str
    album: str
    duration: float
    position: float
    playing: bool = True

    @property
    def key(self) -> str:
        return self.track_id


def check_cues(cues, slides, duration) -> list[str]:
    """Pacing faults that stepping the playhead would never reveal."""
    problems: list[str] = []
    if len(cues) != len(slides):
        problems.append(f"{len(cues)} cues for {len(slides)} slides")
        return problems
    for i, (c, s) in enumerate(zip(cues, slides)):
        if c.fire_at > s.start_s + 1e-6:
            problems.append(f"slide {i} fires {c.fire_at - s.start_s:.2f}s LATE")
        # Slide 0 is exempt: it goes up as the track starts, because there is
        # nothing on screen for it to be early for.
        if i and s.start_s - c.fire_at > MAX_LEAD + 0.5:
            problems.append(f"slide {i} fires {s.start_s - c.fire_at:.1f}s early")
        # A flash is only our fault when the lyrics left room for a longer
        # hold; two lines genuinely sung a second apart must still both show.
        if i and c.fire_at - cues[i - 1].fire_at < DEFAULT_MIN_DISPLAY - 1e-6:
            room = s.start_s - slides[i - 1].start_s
            if room >= DEFAULT_MIN_DISPLAY:
                problems.append(f"slide {i} flashes ({c.fire_at - cues[i-1].fire_at:.2f}s)")
        if c.fire_at < 0 or c.fire_at > duration + 5:
            problems.append(f"slide {i} fires outside the track at {c.fire_at:.1f}s")
    return problems


def run_song(bridge, song: dict, keep_decks: bool,
             model: TimingModel) -> tuple[bool, str, dict]:
    """Drive one song; (passed, reason, stats)."""
    from src.timeline_driver import TimelineDriver

    track, artist, dur = song["track"], song["artist"], song["duration"]
    sid = song_key(artist, track)

    # A song LRCLIB can't time is a SKIP, not a failure: leaving the screen
    # alone is the correct behaviour, and counting it against the streak would
    # measure LRCLIB's catalogue rather than this pipeline. Skips are reported
    # separately so the coverage gap stays visible.
    got = fetch(track, dur, artist_hint=artist)
    if not got or not got.synced:
        return None, "no usable timed lyrics", {}
    slides = to_slides(got, song_duration=dur)
    if len(slides) < 3:
        return None, f"only {len(slides)} usable slides", {}

    # Build with the same model the driver will use, or the harness would step
    # the playhead through cues the driver never planned.
    cues = build_cues(slides, model=model, song_id=sid, title=track)
    faults = check_cues(cues, slides, dur)
    if faults:
        return False, "; ".join(faults[:3]), {"slides": len(slides)}

    # Truncating a title mid-bracket leaves "MAGPAKAILANMAN (TAGALOG PRAISE SON"
    # and ProPresenter never indexed that deck. Keep the name plain ASCII,
    # bracket-free, and short.
    import hashlib
    import re as _re

    safe = _re.sub(r"[^A-Za-z0-9 ]+", " ", track)
    safe = _re.sub(r"\s+", " ", safe).strip()[:30].strip()
    digest = hashlib.sha1(f"{track}|{artist}".encode()).hexdigest()[:6]
    # RUN_ID, not just the song, because ProPresenter caches a deck's parse by
    # NAME for its whole session — even after the file is deleted. A second
    # stress run without restarting ProPresenter otherwise gets the previous
    # run's retired deck served back as zero slides, and the song fails for a
    # reason that has nothing to do with it.
    name = f"AutoLyrics TEST - {safe or 'song'} {digest}-{RUN_ID}"
    deck_path = export_song(name, "\n\n".join(s.text for s in slides))
    uuid = None
    for _ in range(40):
        uuid = bridge.find_presentation(name)
        if uuid:
            break
        time.sleep(0.5)
    if not uuid:
        _retire(deck_path, keep_decks)
        return False, "ProPresenter never indexed the deck", {"slides": len(slides)}

    pp_slides = bridge.slide_count(uuid)
    if pp_slides != len(slides):
        _retire(deck_path, keep_decks)
        return False, f"PP parsed {pp_slides} slides, expected {len(slides)}", {}

    bridge.focus_presentation(uuid)
    driver = TimelineDriver(bridge, lambda np_: slides, model=model,
                            probe_overrides=False)
    base = dict(track_id=f"stress:{name}", name=track, artist=artist,
                album="", duration=dur)
    fired: list[int] = []
    confirmed: list[int] = []
    orig = driver._fire

    def spy(index):
        before = len(driver._fired)
        orig(index)
        fired.append(index)
        if bridge.live_slide_index() == index:
            confirmed.append(index)
        _ = before

    driver._fire = spy
    driver.tick(FakeNowPlaying(**base, position=0.0))     # loads the song
    # Step the playhead along the driver's OWN cues. It subtracts the measured
    # ProPresenter latency from every fire time, so a set built here would sit a
    # couple of hundred milliseconds later than the driver's — enough, where two
    # lyrics fall close together, for one step to land past two cues and skip a
    # slide that was never actually mistimed.
    for cue in list(driver._cues):
        driver.tick(FakeNowPlaying(**base, position=cue.fire_at + 0.01))

    _retire(deck_path, keep_decks)
    want = list(range(len(slides)))
    stats = {"slides": len(slides), "fired": len(fired), "confirmed": len(confirmed),
             "latency_ms": round(driver.latency.value * 1000)}
    if fired != want:
        missing = [i for i in want if i not in fired]
        return False, f"fired {len(fired)}/{len(want)}, missing {missing[:6]}", stats
    if confirmed != want:
        bad = [i for i in want if i not in confirmed]
        return False, f"PP did not confirm {bad[:6]}", stats
    return True, "", stats


def _retire(deck_path: Path, keep: bool) -> None:
    """Move our test deck out of the library rather than delete it."""
    if keep or not deck_path.exists():
        return
    RETIRED.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(deck_path), str(RETIRED / deck_path.name))
    except OSError as e:
        logger.warning(f"could not retire {deck_path.name}: {e}")


def main() -> int:
    args = sys.argv[1:]
    target = 100
    if "--target" in args:
        target = int(args[args.index("--target") + 1])
    keep = "--keep-decks" in args

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    model = TimingModel(path=STRESS_STORE, autosave=False)
    corpus = load_corpus()
    logger.info(f"stress run: target {target} consecutive clean songs, "
                f"corpus of {len(corpus)}")

    streak = best = 0
    attempted = passed = skipped = 0
    failures: list[tuple[str, str]] = []
    latencies: list[int] = []
    i = 0
    while streak < target:
        song = corpus[i % len(corpus)]
        i += 1
        attempted += 1
        label = f"{song['artist'][:22]} — {song['track'][:34]}"
        try:
            ok, reason, stats = run_song(bridge, song, keep, model)
        except Exception as e:
            ok, reason, stats = False, f"exception: {type(e).__name__}: {e}", {}
        if stats.get("latency_ms"):
            latencies.append(stats["latency_ms"])
        if ok is None:
            skipped += 1
            attempted -= 1
            print(f"[{streak:3}/{target}] skip  {label:60} {reason}")
        elif ok:
            streak += 1
            passed += 1
            best = max(best, streak)
            print(f"[{streak:3}/{target}] PASS  {label:60} {stats.get('slides', 0):3} slides")
        else:
            failures.append((label, reason))
            print(f"[{streak:3}/{target}] FAIL  {label:60} {reason}")
            streak = 0
        if i > len(corpus) * 6:
            logger.error("corpus exhausted without reaching the target")
            break

    print(f"\nbest streak {best}/{target}   {passed}/{attempted} songs passed"
          f"   {skipped} skipped (no usable timed lyrics)")
    if latencies:
        latencies.sort()
        print(f"PP latency: median {latencies[len(latencies)//2]}ms, "
              f"max {latencies[-1]}ms")
    if failures:
        print(f"\n{len(failures)} failures:")
        seen = {}
        for label, reason in failures:
            seen.setdefault(reason.split(",")[0][:60], []).append(label)
        for reason, songs in sorted(seen.items(), key=lambda kv: -len(kv[1])):
            print(f"  {len(songs):3}x {reason}")
            for s in songs[:3]:
                print(f"        {s}")
    return 0 if best >= target else 1


if __name__ == "__main__":
    raise SystemExit(main())
