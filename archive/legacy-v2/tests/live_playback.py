"""The proving ground: real songs, real speakers, real time, real ProPresenter.

Everything else in this repo checks the pipeline. This checks the *product*.
Spotify plays out loud on this Mac, the ordinary follower drives ProPresenter,
and every slide is judged by the only question that matters in a room:

    **was it on the screen before its first word was sung?**

Not "did it fire", not "was the arithmetic right" — the slide has to be live,
confirmed by ProPresenter, before the singer reaches the word. That folds in
everything the analytical checks can't see: AppleScript round-trip latency, the
polling interval, ProPresenter's own transition time, and whatever the Mac was
doing at that moment.

    .venv/bin/python -m tests.live_playback --songs 5
    .venv/bin/python -m tests.live_playback --songs 20 --volume 40

Spotify plays from whatever is queued — a playlist, an album, the radio. There
is no Spotify Web API call here and nothing to sign into: the harness reads the
playhead over AppleScript and skips to the next track when a song is done.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import AppConfig  # noqa: E402
from src.deck_loader import DeckLoader  # noqa: E402
from src.propresenter_bridge import ProPresenterBridge  # noqa: E402
from src.section_timing import TimingModel  # noqa: E402
from src.spotify_source import SpotifyError, is_running, launch, now_playing  # noqa: E402
from src.timeline_driver import TimelineDriver  # noqa: E402

RESULTS = REPO / "workspace" / "live-playback-results.json"
# Own store: a proving run should exercise learning without overwriting whatever
# a real service has built up.
LIVE_STORE = REPO / "workspace" / "live-timing.json"

# A song is given this long past its own duration before we call it stuck.
OVERRUN_GRACE = 20.0


def _osa(script: str, timeout: float = 10.0) -> str:
    r = subprocess.run(["osascript", "-e", script], capture_output=True,
                       text=True, timeout=timeout)
    if r.returncode != 0:
        raise SpotifyError((r.stderr or "osascript failed").strip())
    return r.stdout.strip()


def set_output_volume(level: int) -> None:
    """Actually make sound come out of the speakers."""
    _osa(f"set volume output volume {int(level)}")
    _osa("set volume without output muted")


def output_volume() -> int:
    return int(_osa("output volume of (get volume settings)"))


def seek(position: float) -> None:
    _osa(f'tell application "Spotify" to set player position to {position:.2f}')


def next_track() -> None:
    _osa('tell application "Spotify" to next track')


def play() -> None:
    _osa('tell application "Spotify" to play')


def pause() -> None:
    _osa('tell application "Spotify" to pause')


def run_track(bridge, follower, model, poll_s: float = 0.2) -> dict:
    """Play the current track through and judge every slide it shows."""
    np_ = now_playing()
    if np_ is None:
        return {"status": "skip", "reason": "Spotify stopped"}
    key, label = np_.key, f"{np_.artist} — {np_.name}"

    driver = TimelineDriver(bridge, follower.load, poll_s=poll_s, model=model)
    # First tick resolves lyrics, exports the deck and waits for ProPresenter to
    # index it. That can take a few seconds, and the track is playing throughout
    # — so seek back to the start once it's ready, not before.
    driver.tick(np_)
    slides = follower.load(np_)
    if not slides or not driver._cues:
        return {"status": "skip", "reason": "no usable timed lyrics", "track": label}

    records: list[dict] = []
    original_fire = driver._fire

    def spy(index: int) -> None:
        original_fire(index)
        # Where the playhead is now that ProPresenter has confirmed the slide —
        # the number the whole product is judged on. Estimated from the driver's
        # last poll plus elapsed wall-clock rather than asked for directly:
        # another AppleScript round trip here would take ~250ms and be counted
        # against the very measurement it was taken for.
        base, base_t = driver._last_position, driver._last_position_t
        pos = base + (time.time() - base_t)
        # When the trigger went out, before ProPresenter was asked to confirm.
        sent = base + (driver._last_trigger_t - base_t)
        live = bridge.live_slide_index()
        word_at = slides[index].start_s if index < len(slides) else float("nan")
        records.append({
            "slide": index,
            "planned": round(driver._cues[index].fire_at, 2),
            "word_at": round(word_at, 2),
            "sent_at": round(sent, 2),
            "landed_at": round(pos, 2),
            "lead": round(word_at - pos, 2),
            "lead_at_trigger": round(word_at - sent, 2),
            "confirm_delay": round(pos - sent, 2),
            "confirmed": live == index,
            "section": driver._cues[index].section,
        })
        flag = "ok " if (live == index and pos <= word_at) else "LATE"
        print(f"    {flag} slide {index:>3} [{driver._cues[index].section:<10}] "
              f"planned {driver._cues[index].fire_at:6.1f}s  landed {pos:6.1f}s  "
              f"lead {word_at - pos:+5.2f}s", flush=True)

    driver._fire = spy

    seek(0.0)
    play()
    started = time.time()
    deadline = np_.duration + OVERRUN_GRACE
    overrides_seen = 0
    last_position = 0.0
    stop_reason = "deadline"
    # One AppleScript read landing mid-transition reports a different track, or
    # none at all. Taking that at face value abandoned a song a second after it
    # started and reported it as a product failure. Require agreement.
    misses = 0
    while time.time() - started < deadline:
        try:
            cur = now_playing()
        except SpotifyError as e:
            logger.warning(str(e))
            time.sleep(poll_s)
            continue
        if cur is None or cur.key != key:
            misses += 1
            if misses >= 3:
                stop_reason = "track changed" if cur is not None else "Spotify stopped"
                break
            time.sleep(poll_s)
            continue
        misses = 0
        last_position = cur.position
        driver.tick(cur)
        overrides_seen = len(driver._overridden)
        if len(driver._fired) >= len(slides) and cur.position >= slides[-1].start_s:
            stop_reason = "song complete"
            break
        time.sleep(poll_s)

    driver._finish_track()

    # ---- judgement ------------------------------------------------------- #
    want = list(range(len(slides)))
    fired = [r["slide"] for r in records]

    # Spotify leaving the song early is not a verdict on the timing. Say so
    # plainly and separately rather than booking it as a product failure —
    # or, worse, as a pass.
    if stop_reason in ("track changed", "Spotify stopped") and len(fired) < len(want):
        return {
            "status": "aborted",
            "track": label,
            "reason": (f"{stop_reason} at {last_position:.0f}s of {np_.duration:.0f}s "
                       f"— {len(fired)}/{len(want)} slides had been reached"),
            "slides": len(slides),
            "fired": len(fired),
            "records": records,
        }

    faults: list[str] = []
    if fired != want:
        missing = [i for i in want if i not in fired]
        faults.append(f"fired {len(fired)}/{len(want)}, missing {missing[:6]}")
    unconfirmed = [r["slide"] for r in records if not r["confirmed"]]
    if unconfirmed:
        faults.append(f"ProPresenter did not confirm {unconfirmed[:6]}")
    late = [r for r in records if r["lead"] < 0 or r["lead"] != r["lead"]]
    if late:
        # Say which kind of late it was. A slide whose trigger went out in good
        # time but whose confirmation crawled in afterwards was on screen; the
        # read-back is a status API and occasionally takes seconds. That is
        # still a fault — we can't prove the screen changed on time — but it is
        # a different fault from the arithmetic being wrong, and the numbers
        # should say which, not leave it to be guessed at.
        detail = []
        for r in late[:4]:
            kind = ("read-back stalled %.2fs" % r["confirm_delay"]
                    if r["lead_at_trigger"] > 0 else "triggered late")
            detail.append(f"slide {r['slide']} by {-r['lead']:.2f}s ({kind})")
        faults.append("late: " + ", ".join(detail))
    if overrides_seen:
        faults.append(f"{overrides_seen} spurious operator-override detections")

    leads = [r["lead"] for r in records if r["lead"] == r["lead"]]
    leads_sorted = sorted(leads)
    stats = {
        "track": label,
        "duration": round(np_.duration, 1),
        "slides": len(slides),
        "fired": len(fired),
        "lead_min": round(min(leads), 2) if leads else None,
        "lead_median": round(leads_sorted[len(leads_sorted) // 2], 2) if leads else None,
        "lead_max": round(max(leads), 2) if leads else None,
        "pp_latency_ms": round(driver.latency.value * 1000),
        "stop_reason": stop_reason,
        "records": records,
    }
    stats["status"] = "pass" if not faults else "fail"
    if faults:
        stats["reason"] = "; ".join(faults[:3])
    return stats


def main() -> int:
    args = sys.argv[1:]

    def opt(name, default):
        return type(default)(args[args.index(name) + 1]) if name in args else default

    songs = opt("--songs", 5)
    # Matches the operator's speaker cap. The timeline path doesn't listen, so
    # this only decides how loud the room is while the test runs.
    volume = opt("--volume", 30)

    if not is_running():
        logger.info("launching Spotify")
        launch()
        time.sleep(3)

    config = AppConfig()
    bridge = ProPresenterBridge(config.propresenter)
    if not bridge.connect():
        logger.error("ProPresenter unreachable — Settings → Network → Enable Network")
        return 2

    was = output_volume()
    set_output_volume(volume)
    logger.info(f"output volume {was} → {output_volume()} — this run plays out loud")

    model = TimingModel(path=LIVE_STORE)
    follower = DeckLoader(bridge)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else []

    passed = failed = skipped = 0
    streak = best = 0
    try:
        play()
        time.sleep(1.0)
        for n in range(songs):
            try:
                np_ = now_playing()
            except SpotifyError as e:
                logger.error(str(e))
                break
            if np_ is None:
                logger.error("Spotify has nothing queued — press play on a playlist")
                break
            print(f"\n[{n + 1}/{songs}] {np_.artist} — {np_.name} "
                  f"({np_.duration:.0f}s)", flush=True)
            try:
                r = run_track(bridge, follower, model)
            except Exception as e:
                r = {"status": "fail", "track": f"{np_.artist} — {np_.name}",
                     "reason": f"exception: {type(e).__name__}: {e}"}
            r["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            results.append(r)
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            RESULTS.write_text(json.dumps(results, indent=1) + "\n")

            if r["status"] == "pass":
                passed += 1
                streak += 1
                best = max(best, streak)
                print(f"  PASS  {r['slides']} slides, lead "
                      f"{r['lead_min']:.2f}–{r['lead_max']:.2f}s "
                      f"(median {r['lead_median']:.2f}s), PP {r['pp_latency_ms']}ms",
                      flush=True)
            elif r["status"] in ("skip", "aborted"):
                # Inconclusive, not clean: it neither proves nor disproves the
                # timing, so it breaks no streak and earns no credit.
                skipped += 1
                print(f"  {r['status']:5} {r.get('reason')}", flush=True)
            else:
                failed += 1
                streak = 0
                print(f"  FAIL  {r.get('reason')}", flush=True)

            next_track()
            time.sleep(2.0)  # let Spotify settle on the new track
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
    finally:
        pause()
        set_output_volume(was)
        model.save()

    print(f"\nlive proving ground: {passed} passed, {failed} failed, "
          f"{skipped} inconclusive   best streak {best}")
    print(f"results → {RESULTS}")
    return 0 if failed == 0 and passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
