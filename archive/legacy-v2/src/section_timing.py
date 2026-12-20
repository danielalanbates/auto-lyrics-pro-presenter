"""Learned, section-aware slide timing.

Knowing *which word* a slide should fire on is only half the problem. The other
half is the gap: after a chorus ends there is often an instrumental before the
bridge starts, and the bridge slide is not needed the instant the chorus stops
being sung. Fire on the second-to-last word there and the congregation reads the
bridge through the entire break.

So a cue is the later of two things:

  * the **second-to-last word** of the outgoing slide's final line, located
    using the song's own sung word rate rather than the next timestamp — for
    exactly the transitions that matter, the next timestamp is on the far side
    of the instrumental and interpolating across it puts the word in the wrong
    place;
  * a **lead** before the incoming slide's first word: how long that slide needs
    to be on screen before anyone has to sing from it.

The lead is the learned part, and it is learned per **section transition** —
"section c follows section b" — never per slide number. Arrangements get
re-ordered constantly; the same song runs verse/chorus/bridge one week and
verse/chorus/chorus/bridge the next. Key the learning on slide 14 and it is
wrong the moment somebody drags a group. Key it on the sections either side and
it survives the edit, and applies to every occurrence of that hand-off at once.

Each lead starts at an estimate from the incoming slide's word count, is nudged
by every clean play, and is corrected hard whenever the operator overrides us —
if a human reaches over and advances the slide themselves, the moment they chose
is ground truth about that transition, and it outweighs our arithmetic. Values
are blended toward a cross-song prior by sample count, so one nudge moves the
number without a single observation defining it forever.
"""

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger

# --------------------------------------------------------------------------- #
# policy constants
# --------------------------------------------------------------------------- #

# A congregation glancing up at a screen reads slower than someone reading a
# page, and they are also singing while they do it.
READ_WORDS_PER_SEC = 3.2
# Fixed cost of noticing the screen changed and finding your place on it.
READ_ACQUIRE_S = 0.45
# A slide must land *before* the word it belongs to, never on it. Measured
# against real playback, a planned lead under about 0.4s does not survive the
# poll interval and the AppleScript round trip.
MIN_LEAD = 0.45
# Nobody needs six seconds of staring at the next slide, and every second early
# is a second of the previous slide's words taken away.
MAX_LEAD = 5.0
# Weight of the cross-song prior, in pseudo-observations.
PRIOR_STRENGTH = 3.0
# Song-specific evidence counts for more than the cross-song prior, per sample.
SONG_WEIGHT = 2.5
# Sung words per second, when a song gives us nothing better to go on.
DEFAULT_WORD_RATE = 2.6

DEFAULT_STORE = (
    Path.home() / "Library" / "Application Support" / "AutoLyrics" / "timing.json"
)


def song_key(artist: str, title: str) -> str:
    """Stable identity for a song, independent of deck name or slide order."""
    import hashlib

    norm = f"{(artist or '').strip().lower()}|{(title or '').strip().lower()}"
    return hashlib.sha1(norm.encode()).hexdigest()[:12]


def _words(text: str) -> int:
    return max(1, len(re.findall(r"\w+", text or "")))


def reading_time(text: str) -> float:
    """How long a slide needs to be up before its first word is sung."""
    return max(MIN_LEAD, min(MAX_LEAD, READ_ACQUIRE_S + _words(text) / READ_WORDS_PER_SEC))


def estimate_word_rate(slides) -> float:
    """Sung words per second for this song, from its own line timings.

    Lines separated by an instrumental are excluded — their apparent rate
    measures the break, not the singing — and the median of what remains is
    robust to the couple of long-held lines every worship song has.
    """
    # Flatten to the song's own line sequence. Sampling only within slides would
    # throw away every slide's last line and, at two lines per slide, halve an
    # already small sample.
    seq: list[tuple[float, str]] = []
    for s in slides:
        times = list(getattr(s, "line_times", []) or [])
        text_lines = (s.text or "").split("\n")
        for t, line in zip(times, text_lines):
            seq.append((t, line))
    seq.sort(key=lambda p: p[0])

    rates: list[float] = []
    for i in range(len(seq) - 1):
        dur = seq[i + 1][0] - seq[i][0]
        # A line lasting more than 8s is a held note or a break, not a sample of
        # how fast this band sings.
        if 0.3 < dur < 8.0:
            rates.append(_words(seq[i][1]) / dur)
    if not rates:
        return DEFAULT_WORD_RATE
    rates.sort()
    return max(1.0, min(6.0, rates[len(rates) // 2]))


@dataclass
class Transition:
    """One section hand-off, described without reference to slide numbers."""

    from_section: str
    to_section: str
    outgoing_end_s: float    # when the outgoing slide's last word stops being sung
    incoming_start_s: float  # when the incoming slide's first word starts
    incoming_text: str = ""

    @property
    def gap_s(self) -> float:
        return max(0.0, self.incoming_start_s - self.outgoing_end_s)

    @property
    def key(self) -> str:
        return f"{self.from_section.strip().lower()}→{self.to_section.strip().lower()}"


def _gap_bucket(gap: float) -> str:
    """Coarse shape of a transition, for a prior that generalises across songs."""
    if gap < 1.5:
        return "gap:tight"
    if gap < 5.0:
        return "gap:short"
    if gap < 12.0:
        return "gap:break"
    return "gap:long"


class _Stat:
    """Running mean with a sample count, so estimates can be blended by weight."""

    __slots__ = ("mean", "n")

    def __init__(self, mean: float = 0.0, n: float = 0.0):
        self.mean = float(mean)
        self.n = float(n)

    def observe(self, value: float, weight: float = 1.0) -> None:
        # No clamping here: this holds leads in one place and ProPresenter
        # latencies in another, and their plausible ranges have nothing to do
        # with each other. Callers bound their own units.
        value = float(value)
        # Cap the effective count so the model never stops responding: a
        # transition seen two hundred times must still move when the operator
        # disagrees with it today.
        self.n = min(self.n + weight, 40.0)
        self.mean += (value - self.mean) * (weight / self.n)

    def as_json(self) -> dict:
        return {"mean": round(self.mean, 4), "n": round(self.n, 2)}

    @classmethod
    def from_json(cls, d: dict) -> "_Stat":
        return cls(float(d.get("mean", 0.0)), float(d.get("n", 0.0)))


def _blend(seed: float, prior: Optional[_Stat], stat: Optional[_Stat]) -> float:
    """Seed, cross-song prior and song-specific history, weighted by evidence."""
    num, den = seed * PRIOR_STRENGTH, PRIOR_STRENGTH
    if prior is not None and prior.n:
        num += prior.mean * prior.n
        den += prior.n
    if stat is not None and stat.n:
        num += stat.mean * stat.n * SONG_WEIGHT
        den += stat.n * SONG_WEIGHT
    return max(MIN_LEAD, min(MAX_LEAD, num / den))


class TimingModel:
    """Persisted, self-improving lead times for section hand-offs.

    Everything it learns is keyed by section transition or by transition shape —
    never by slide index — so re-ordering an arrangement carries the learning
    along instead of invalidating it.
    """

    def __init__(self, path: Optional[Path] = None, autosave: bool = True):
        self.path = Path(path) if path else DEFAULT_STORE
        self.autosave = autosave
        self.songs: dict[str, dict] = {}     # song_key -> {leads, word_rate, title}
        self.priors: dict[str, _Stat] = {}   # gap bucket -> lead
        self.latency = _Stat(0.15, 0.0)      # ProPresenter trigger→live, seconds
        # How late the decision itself is: the poll interval plus the Spotify
        # AppleScript round trip mean the playhead has already moved past a cue
        # by the time we notice. Measured rather than assumed, because it
        # depends on the machine and on what else it is doing.
        self.overshoot = _Stat(0.0, 0.0)
        self._dirty = False
        self.load()

    # ---------------------------------------------------------------- storage

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text())
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as e:
            # A corrupt store must not take the service down mid-service: start
            # clean and say so.
            logger.warning(f"timing store unreadable ({e}) — starting fresh")
            return
        try:
            for key, entry in (raw.get("songs") or {}).items():
                self.songs[key] = {
                    "leads": {
                        k: _Stat.from_json(v) for k, v in (entry.get("leads") or {}).items()
                    },
                    "word_rate": entry.get("word_rate"),
                    "title": entry.get("title", ""),
                }
            self.priors = {
                k: _Stat.from_json(v) for k, v in (raw.get("priors") or {}).items()
            }
            if raw.get("latency"):
                self.latency = _Stat.from_json(raw["latency"])
            if raw.get("overshoot"):
                self.overshoot = _Stat.from_json(raw["overshoot"])
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning(f"timing store malformed ({e}) — starting fresh")
            self.songs, self.priors = {}, {}

    def save(self) -> None:
        if not self._dirty:
            return
        payload = {
            "version": 1,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "latency": self.latency.as_json(),
            "overshoot": self.overshoot.as_json(),
            "priors": {k: v.as_json() for k, v in self.priors.items()},
            "songs": {
                key: {
                    "title": entry.get("title", ""),
                    "word_rate": entry.get("word_rate"),
                    "leads": {k: v.as_json() for k, v in entry["leads"].items()},
                }
                for key, entry in self.songs.items()
            },
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write-then-rename: losing power mid-save should leave the previous
            # model in place, not half a JSON file.
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp, self.path)
            self._dirty = False
        except OSError as e:
            logger.warning(f"could not save timing model: {e}")

    # ------------------------------------------------------------------ state

    def _song(self, key: str, title: str = "") -> dict:
        entry = self.songs.get(key)
        if entry is None:
            # word_rate stays None until the song is actually measured, so the
            # first real estimate lands whole rather than being averaged against
            # a default it has no reason to be near.
            entry = {"leads": {}, "word_rate": None, "title": title}
            self.songs[key] = entry
        elif title and not entry.get("title"):
            entry["title"] = title
        return entry

    # --------------------------------------------------------------- planning

    def lead_for(self, song_id: str, tr: Transition) -> float:
        """Seconds before the incoming slide's first word that it should appear."""
        entry = self._song(song_id)
        return _blend(
            seed=reading_time(tr.incoming_text),
            prior=self.priors.get(_gap_bucket(tr.gap_s)),
            stat=entry["leads"].get(tr.key),
        )

    def word_rate(self, song_id: str) -> float:
        return self._song(song_id).get("word_rate") or DEFAULT_WORD_RATE

    # --------------------------------------------------------------- learning

    def observe_word_rate(self, song_id: str, rate: float, title: str = "") -> None:
        entry = self._song(song_id, title)
        prev = entry.get("word_rate")
        entry["word_rate"] = (0.7 * prev + 0.3 * float(rate)) if prev else float(rate)
        self._dirty = True

    def observe_latency(self, seconds: float) -> None:
        """One trigger→live sample from ProPresenter."""
        if 0.0 <= seconds <= 2.0:  # a stalled HTTP call is not a transition time
            self.latency.observe(seconds)
            self._dirty = True

    def observe_overshoot(self, seconds: float) -> None:
        """How far past a cue the playhead had already moved when we noticed."""
        if 0.0 <= seconds <= 2.0:  # anything larger is a seek, not the poll loop
            self.overshoot.observe(seconds)
            self._dirty = True

    def observe_override(
        self, song_id: str, tr: Transition, actual_fire_s: float, title: str = ""
    ) -> None:
        """The operator advanced this transition themselves, at `actual_fire_s`.

        The strongest signal available — a human watching the room chose that
        moment — so it is weighted well above our own arithmetic, but still as
        an observation rather than an overwrite: one twitchy click should not
        redefine a transition that has behaved for months.
        """
        implied = tr.incoming_start_s - actual_fire_s
        if not (MIN_LEAD - 1.0 <= implied <= MAX_LEAD + 3.0):
            logger.debug(f"ignoring implausible override lead {implied:.1f}s")
            return
        implied = max(MIN_LEAD, min(MAX_LEAD, implied))
        entry = self._song(song_id, title)
        stat = entry["leads"].setdefault(tr.key, _Stat())
        stat.observe(implied, weight=3.0)
        self.priors.setdefault(_gap_bucket(tr.gap_s), _Stat()).observe(implied, weight=1.0)
        self._dirty = True
        logger.info(
            f"learned from override: {tr.key} lead → {stat.mean:.2f}s (n={stat.n:.0f})"
        )
        if self.autosave:
            self.save()

    def observe_clean_play(self, song_id: str, tr: Transition, lead: float,
                           title: str = "") -> None:
        """This transition played and nobody corrected it.

        Weak evidence — it says the number was *acceptable*, not optimal — so it
        earns a small weight. Its real job is to let an over-corrected lead decay
        back toward the prior over repeated clean services, instead of sticking
        wherever one override left it.
        """
        lead = max(MIN_LEAD, min(MAX_LEAD, float(lead)))
        entry = self._song(song_id, title)
        entry["leads"].setdefault(tr.key, _Stat()).observe(lead, weight=0.25)
        self.priors.setdefault(_gap_bucket(tr.gap_s), _Stat()).observe(lead, weight=0.1)
        self._dirty = True

    # -------------------------------------------------------------- reporting

    def describe(self, song_id: str) -> list[str]:
        entry = self.songs.get(song_id)
        if not entry or not entry["leads"]:
            return []
        return [
            f"{key:<28} lead {stat.mean:5.2f}s  (n={stat.n:.0f})"
            for key, stat in sorted(entry["leads"].items())
        ]


def transitions_for(slides, word_rate: float) -> list[Optional[Transition]]:
    """One Transition per slide, describing the hand-off *into* it.

    Index 0 is None — nothing hands off into the first slide. The outgoing end
    is estimated from the word rate rather than read from the next timestamp,
    because for exactly the transitions that matter the next timestamp is on the
    far side of an instrumental.
    """
    out: list[Optional[Transition]] = [None]
    for i in range(1, len(slides)):
        prev, cur = slides[i - 1], slides[i]
        last_line = (prev.text or "").split("\n")[-1]
        sung_for = _words(last_line) / max(1.0, word_rate)
        outgoing_end = min(prev.last_line_start + sung_for, cur.start_s)
        out.append(
            Transition(
                from_section=prev.section or "?",
                to_section=cur.section or "?",
                outgoing_end_s=outgoing_end,
                incoming_start_s=cur.start_s,
                incoming_text=cur.text,
            )
        )
    return out
