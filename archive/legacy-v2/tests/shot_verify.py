"""Verify slide advance by LOOKING at ProPresenter, pixel by pixel.

The API check (`pp_verify api`) asks ProPresenter what slide it thinks is live.
This asks the screen. It captures the ProPresenter window and compares it
against a reference capture of the same slide, so a deck that reports slide 4
while rendering slide 3 is caught.

Captures are silent and non-intrusive: `screencapture -x` takes no sound, steals
no focus, and draws no UI. Nothing is ever brought to the front.

  python -m tests.shot_verify doctor                 # is capture permitted?
  python -m tests.shot_verify reference "Track"      # build ref shot per slide
  python -m tests.shot_verify check "Track"          # re-trigger + pixel-compare
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

WORKSPACE = REPO / "workspace"
SHOTS = WORKSPACE / "shots"
DIFFS = WORKSPACE / "diffs"

# Most of the ProPresenter window is chrome that never changes, so comparing
# whole windows is nearly useless: two DIFFERENT slides come out 99.5% identical,
# which is above any sane pass mark. Verification therefore works on the region
# of interest — the pixels that actually move across a deck's slides — and is
# relative: a capture must match its own slide better than any other slide.
MATCH_THRESHOLD = 99.0   # within-tolerance % required inside the ROI
TOLERANCE = 8            # per-channel delta still counted as "same pixel"
MIN_MARGIN = 2.0         # ROI match % must beat the runner-up slide by this
SETTLE_SECONDS = 1.2


class CaptureError(RuntimeError):
    """Screen capture is unavailable — almost always a missing TCC grant."""


def _osa(script: str) -> str:
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return r.stdout.strip()


def window_id(app: str = "ProPresenter") -> int:
    """CoreGraphics id of `app`'s main window.

    Capturing by id is what makes this work at all: a full-screen grab cropped
    to the window rect returns whatever is stacked ON TOP of ProPresenter
    (a terminal, a browser), not ProPresenter. `screencapture -l` reads the
    window's own contents even while it is completely covered.
    """
    import Quartz

    opts = Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements
    candidates = []
    for w in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
        if app not in (w.get("kCGWindowOwnerName") or ""):
            continue
        if w.get("kCGWindowLayer"):  # skip panels, menus, overlays
            continue
        b = w["kCGWindowBounds"]
        candidates.append((int(b["Width"]) * int(b["Height"]), w["kCGWindowNumber"]))
    if not candidates:
        raise CaptureError(f"No {app} window found — is it running?")
    return max(candidates)[1]  # the main window is the biggest one


def capture(path: Path, wid: int | None = None) -> "Image.Image":
    """Capture the ProPresenter window silently, in the background.

    -x = no camera sound, -o = no drop shadow, -l = that window only. Nothing
    is raised, focused, or disturbed; the operator sees no change at all.
    """
    from PIL import Image

    wid = window_id() if wid is None else wid
    path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["screencapture", "-x", "-o", f"-l{wid}", "-t", "png", str(path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or not path.exists():
        raise CaptureError(
            "screencapture failed: "
            f"{(r.stderr or 'no output').strip()}\n"
            "Grant Screen Recording to the terminal running this "
            "(System Settings → Privacy & Security → Screen Recording), "
            "then fully quit and reopen it."
        )
    # Window captures come back RGBA; the alpha edge is just the rounded corner.
    return Image.open(path).convert("RGB")


def compare(ref, shot, diff_path: Path | None = None) -> dict:
    """Pixel-by-pixel comparison. Returns match stats and writes a diff image."""
    from PIL import Image, ImageChops

    if ref.size != shot.size:
        shot = shot.resize(ref.size)
    diff = ImageChops.difference(ref, shot)
    bands = diff.split()
    # Per-pixel max channel delta.
    worst = bands[0]
    for b in bands[1:]:
        worst = ImageChops.lighter(worst, b)
    hist = worst.histogram()
    total = ref.width * ref.height
    exact = hist[0]
    within = sum(hist[: TOLERANCE + 1])
    max_delta = max(i for i, c in enumerate(hist) if c) if total else 0

    if diff_path is not None:
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        # Amplify so a human can see what moved.
        Image.merge("RGB", [b.point(lambda v: min(255, v * 8)) for b in bands]).save(diff_path)

    return {
        "exact_pct": round(100.0 * exact / total, 4),
        "within_tolerance_pct": round(100.0 * within / total, 4),
        "max_channel_delta": max_delta,
        "pixels": total,
        "pixel_accurate": (100.0 * within / total) >= MATCH_THRESHOLD,
    }


def doctor() -> bool:
    """Report whether background capture works, with the exact remedy."""
    probe = WORKSPACE / "state" / "_doctor.png"
    try:
        wid = window_id()
        img = capture(probe, wid)
    except CaptureError as e:
        logger.error(str(e))
        return False
    logger.info(f"capture OK — ProPresenter window {wid} at {img.width}x{img.height}")
    probe.unlink(missing_ok=True)
    return True


def _bridge_and_deck(track: str):
    from tests.pp_verify import make_bridge, ensure_deck
    bridge = make_bridge()
    uuid, n = ensure_deck(bridge, track)
    bridge.focus_presentation(uuid)
    return bridge, n


def region_of_interest(imgs) -> tuple[int, int, int, int]:
    """Bounding box of every pixel that changes across the reference set.

    This is the part of the window that actually renders the slide. Comparing
    only here is what makes a wrong slide obvious instead of a rounding error.
    """
    from PIL import ImageChops

    acc = None
    for a, b in zip(imgs, imgs[1:]):
        d = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > TOLERANCE else 0)
        acc = d if acc is None else ImageChops.lighter(acc, d)
    box = acc.getbbox() if acc is not None else None
    if box is None:
        raise CaptureError(
            "Every slide of this deck renders identically on screen — there is "
            "nothing to verify visually. Is ProPresenter actually showing the "
            "deck (window occluded, or output disabled)?"
        )
    return box


def build_reference(track: str) -> dict:
    """Trigger each slide over the API and save what the screen actually shows."""
    from tests.harness import slug
    bridge, n = _bridge_and_deck(track)
    out = SHOTS / slug(track)
    out.mkdir(parents=True, exist_ok=True)
    wid = window_id()
    full = []
    for i in range(n):
        bridge.go_to_slide(i)
        time.sleep(SETTLE_SECONDS)
        img = capture(out / f"_full_{i}.png", wid)
        img.save(out / f"ref_{i}.png")
        (out / f"_full_{i}.png").unlink(missing_ok=True)
        full.append(img)
        logger.info(f"  ref slide {i}: {img.width}x{img.height}")

    box = region_of_interest(full)
    for i, img in enumerate(full):
        img.crop(box).save(out / f"roi_{i}.png")
    (out / "roi.json").write_text(json.dumps({"box": list(box), "slides": n}))
    w, h = box[2] - box[0], box[3] - box[1]
    logger.info(f"slide region: {w}x{h} at ({box[0]},{box[1]}) — comparisons run here")

    # A deck is only verifiable if each slide's ROI is distinguishable.
    worst = _separation(out, n)
    logger.info(
        f"reference shots for '{track}': {n} slides → {out} "
        f"(closest pair differs by {worst:.1f}%)"
    )
    return {"track": track, "slides": n, "dir": str(out),
            "roi": list(box), "closest_pair_gap_pct": round(worst, 2)}


def _separation(out: Path, n: int) -> float:
    """Smallest ROI difference between any two distinct slides, in percent."""
    from PIL import Image
    rois = [Image.open(out / f"roi_{i}.png").convert("RGB") for i in range(n)]
    worst = 100.0
    for i in range(n):
        for j in range(i + 1, n):
            gap = 100.0 - compare(rois[i], rois[j])["within_tolerance_pct"]
            worst = min(worst, gap)
    return worst


def identify(shot_roi, rois) -> tuple[int, float, float]:
    """Which slide does this capture look like? Returns (index, score, runner-up)."""
    scores = [compare(r, shot_roi)["within_tolerance_pct"] for r in rois]
    best = max(range(len(scores)), key=lambda i: scores[i])
    rest = sorted((s for i, s in enumerate(scores) if i != best), reverse=True)
    return best, scores[best], (rest[0] if rest else 0.0)


def check(track: str) -> dict:
    """Re-trigger every slide and require the screen to show THAT slide.

    Two conditions, both required:
      1. the capture matches its own reference inside the slide region, and
      2. it matches its own reference better than any other slide's.
    Condition 2 is what catches an off-by-one — absolute similarity alone
    cannot, because neighbouring slides look nearly the same.
    """
    from PIL import Image
    from tests.harness import slug

    s = slug(track)
    out = SHOTS / s
    meta_path = out / "roi.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No reference shots for '{track}' — run `reference` first")
    box = tuple(json.loads(meta_path.read_text())["box"])

    bridge, n = _bridge_and_deck(track)
    wid = window_id()
    rois = [Image.open(out / f"roi_{i}.png").convert("RGB") for i in range(n)]
    results, ok = [], True
    for i in range(n):
        bridge.go_to_slide(i)
        time.sleep(SETTLE_SECONDS)
        shot = capture(out / f"_now_{i}.png", wid).crop(box)
        (out / f"_now_{i}.png").unlink(missing_ok=True)

        stats = compare(rois[i], shot, DIFFS / s / f"slide_{i}.png")
        looks_like, score, runner_up = identify(shot, rois)
        stats.update({
            "slide": i,
            "looks_like": looks_like,
            "score_pct": round(score, 4),
            "runner_up_pct": round(runner_up, 4),
            "margin_pct": round(score - runner_up, 4),
        })
        stats["pixel_accurate"] = (
            looks_like == i
            and stats["within_tolerance_pct"] >= MATCH_THRESHOLD
            and (score - runner_up) >= MIN_MARGIN
        )
        results.append(stats)
        if stats["pixel_accurate"]:
            logger.info(
                f"  slide {i}: PIXEL-OK  {stats['within_tolerance_pct']}% of the "
                f"slide region matches its own reference, "
                f"{stats['margin_pct']}% clear of the next-closest slide"
            )
        else:
            logger.error(
                f"  slide {i}: MISMATCH — screen looks like slide {looks_like} "
                f"({stats['within_tolerance_pct']}% match, margin {stats['margin_pct']}%)"
            )
        ok = ok and stats["pixel_accurate"]

    verdict = {"track": track, "slides": n, "pixel_accurate": ok,
               "roi": list(box), "per_slide": results}
    logger.info(f"SHOT CHECK '{track}': {'PASS — pixel accurate' if ok else 'FAIL'}")
    return verdict


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "doctor"
    if cmd == "doctor":
        sys.exit(0 if doctor() else 1)
    elif cmd == "reference":
        print(json.dumps(build_reference(sys.argv[2]), indent=2))
    elif cmd == "check":
        v = check(sys.argv[2])
        print(json.dumps(v, indent=2))
        sys.exit(0 if v["pixel_accurate"] else 1)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
