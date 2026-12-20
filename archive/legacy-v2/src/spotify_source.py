"""Drive slides from Spotify's playhead instead of from a microphone.

When the music is a recording played on this same Mac, listening to the room is
the hard way round. Spotify reports the track and its position over AppleScript,
and LRCLIB supplies a timestamp for every lyric line, so the slide change is a
lookup rather than a guess: no transcription, no acoustic degradation, no
threshold to tune, and it is exact.

The microphone path still matters — a live band has no playhead — but for a
pre-service playlist this is strictly better, and it is what "the operator just
watches" really requires.

Spotify's AppleScript surface can't enumerate playlists, so we follow whatever
is playing rather than picking tracks. That is also the friendlier behaviour:
the operator presses play and AutoLyrics keeps up.
"""

import subprocess
import time
from typing import Optional

from loguru import logger

from .now_playing import NowPlaying  # noqa: F401  (re-exported: callers import it from here)

APP = "Spotify"


class SpotifyError(RuntimeError):
    pass


def _osa(script: str, timeout: float = 10.0) -> str:
    try:
        r = subprocess.run(
            ["osascript", "-e", script], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise SpotifyError(
            "Spotify did not answer — macOS is probably showing "
            "'Terminal wants access to control Spotify'; click Allow"
        )
    if r.returncode != 0:
        err = r.stderr.strip()
        if "-1743" in err or "not allowed" in err.lower():
            raise SpotifyError(
                "Automation permission denied — System Settings → Privacy & "
                "Security → Automation → your terminal → enable Spotify"
            )
        raise SpotifyError(err[:200])
    return r.stdout.strip()


def is_running() -> bool:
    return subprocess.run(["pgrep", "-x", APP], capture_output=True).returncode == 0


def launch(wait_s: float = 20.0) -> None:
    if is_running():
        return
    subprocess.run(["open", "-a", APP], capture_output=True)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if is_running():
            time.sleep(2)  # it accepts Apple Events a beat after the process exists
            return
        time.sleep(1)
    raise SpotifyError("Spotify would not launch")


def now_playing() -> Optional[NowPlaying]:
    """Current track and playhead, or None when nothing is loaded."""
    script = f'''
    tell application "{APP}"
      if player state is stopped then return "STOPPED"
      set t to current track
      return (id of t) & "\\n" & (name of t) & "\\n" & (artist of t) & "\\n" & ¬
             (album of t) & "\\n" & ((duration of t) as string) & "\\n" & ¬
             ((player position) as string) & "\\n" & (player state as string)
    end tell
    '''
    out = _osa(script)
    if not out or out == "STOPPED":
        return None
    parts = out.split("\n")
    if len(parts) < 7:
        return None
    try:
        # Spotify reports track duration in MILLISECONDS but player position in
        # seconds — mixing them silently yields a 1000x error.
        duration = float(parts[4]) / 1000.0
        position = float(parts[5])
    except ValueError:
        return None
    return NowPlaying(
        track_id=parts[0].strip(), name=parts[1].strip(), artist=parts[2].strip(),
        album=parts[3].strip(), duration=duration, position=position,
        playing=parts[6].strip().lower() == "playing",
    )


def play_uri(uri: str) -> None:
    _osa(f'tell application "{APP}" to play track "{uri}"')


def pause() -> None:
    _osa(f'tell application "{APP}" to pause')


def set_volume(percent: int) -> None:
    """Spotify's own volume, separate from system output volume."""
    _osa(f'tell application "{APP}" to set sound volume to {max(0, min(100, percent))}')


def _main():
    import sys

    if not is_running():
        print("launching Spotify...")
        launch()
    if len(sys.argv) > 1 and sys.argv[1] == "watch":
        last = None
        while True:
            np_ = now_playing()
            if np_ is None:
                print("\r(stopped)" + " " * 60, end="", flush=True)
            else:
                if np_.key != last:
                    print(f"\n▶ {np_.artist} — {np_.name}  [{np_.album}]  "
                          f"{np_.duration:.1f}s")
                    last = np_.key
                bar = int(40 * np_.position / max(1.0, np_.duration))
                print(f"\r  {np_.position:6.1f}s {'█'*bar}{'·'*(40-bar)} "
                      f"{'playing' if np_.playing else 'paused '}", end="", flush=True)
            time.sleep(0.5)
    else:
        np_ = now_playing()
        if np_ is None:
            print("Spotify is stopped — press play on a playlist.")
        else:
            print(f"{np_.artist} — {np_.name}")
            print(f"album    {np_.album}")
            print(f"duration {np_.duration:.1f}s")
            print(f"position {np_.position:.1f}s")
            print(f"state    {'playing' if np_.playing else 'paused'}")
            print(f"id       {np_.track_id}")


if __name__ == "__main__":
    _main()
