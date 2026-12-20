"""Where in the song are we, judged from the *sound* rather than the words.

The word route has a floor it cannot get under, and the floor is arithmetic
rather than engineering. A reading needs enough sung lyric to identify a place —
call it two or three seconds — and then it needs transcribing, which costs
about as much again. Two readings have to agree before the anchor may move. Add
those up and the earliest the deck can know the band has done something is eight
to ten seconds, which is most of the way through the thing they did.

Music carries position without being asked to spell it. A chorus and a verse
differ in their harmony long before they differ in any word that has been
transcribed, and harmony can be measured in a few milliseconds of arithmetic.
So this asks the same question `acoustic_position` asks:

    where in the song are we?

...of a 12-dimensional summary of what note-classes are sounding, matched
against the same summary computed once, offline, from the reference recording.

What makes it usable rather than a party trick
----------------------------------------------
**Short queries, fitted rate.** A live band does not play at the record's tempo,
and a long query correlated at a fixed lag would smear across that difference.
The query is therefore kept to a couple of seconds, over which a few percent of
tempo error is a few tens of milliseconds and does not matter. Tempo is
recovered where it always was — by fitting a line through successive readings,
which `AcousticPosition` already does.

**Transposition is searched, not assumed.** Bands capo up, and a singer's key is
not always the record's. Rotating a chroma vector by one step transposes it by a
semitone, so all twelve keys cost twelve correlations of a very small matrix.

**Ambiguity is reported, not hidden.** A song whose chorus recurs four times has
four nearly equal peaks, and the honest answer is "one of these four". The
distance between the best peak and the best *rival* peak is returned as the
reading's weight, which is the same quantity `acoustic_position` already spends
on deciding whether a reading may move the anchor. A repeated chorus scores low
there for exactly the reason it scores low in the word route.

The reference is the studio recording the deck's timestamps came from, so this
only helps where such a recording exists — which is the case the room actually
presents, since the lyrics come from it too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal

# --------------------------------------------------------------------------- #
# policy
# --------------------------------------------------------------------------- #

# Frame length for the spectrum. 2048 samples at 16 kHz is 128 ms, which is
# about 7.8 Hz per bin — fine enough to separate semitones from roughly D3
# upward, and everything below that is bass whose pitch class the harmonics
# report anyway.
N_FFT = 2048
# How often a chroma frame is produced. Sets the resolution of every position
# this module can report, so it is also the floor on the error: 32 ms.
HOP_S = 0.032

# Pitch classes below this contribute more room rumble than harmony, and above
# it there is little musical energy left at 16 kHz.
F_MIN = 65.0     # ~C2
F_MAX = 2100.0   # ~C7

# Log compression before pooling. Raw magnitude lets one loud note dominate a
# frame; this is the standard remedy and the constant is not delicate.
LOG_GAMMA = 100.0

# Smoothing applied to the chroma sequence, in seconds. It buys robustness to
# small timing differences between a band and the record — an onset landing a
# beat-fraction early stops mattering — at the cost of blurring the position by
# about half this. Chosen well under the 3 s goal.
SMOOTH_S = 0.25

# A query shorter than this cannot say much; longer than this starts to smear
# across a live band's tempo difference from the record.
DEFAULT_QUERY_S = 2.5

# Peaks closer together than this are the same peak seen twice, not rivals.
PEAK_SEPARATION_S = 3.0

# Fractions of a semitone tried either side of the best whole-step match.
#
# Empty, having been tried and measured. Detuning is a real failure mode — with
# everything a quarter step out, 79 % of windows still located to within a
# second; at four tenths that fell to 33 % and at half a step to nothing — but
# interpolating between neighbouring chroma bins does not fix it, because the
# energy that landed in a bin stays in that bin however the bins are then mixed.
# It recovered 0 % to 20 % at half a step, cost six times the compute, and made
# a quarter step slightly worse.
#
# The fix that would work is to bin the REFERENCE against several tunings —
# A=440 shifted by a fraction of a semitone changes which FFT bin each pitch
# class collects, which is exact rather than an approximation — and to pick the
# tuning once at the start of a song. It is free at build time and nothing at
# query time. It is not written because it is not needed by the case this is
# validated for: playing a file through the speakers cannot detune it.
FINE_STEPS: tuple[float, ...] = ()


def rotate(chroma: np.ndarray, semitones: float) -> np.ndarray:
    """Transpose a chroma sequence, by fractions of a semitone if asked.

    Whole-semitone rotation covers a band that capoed up. It does not cover the
    thing that actually goes wrong, which is everybody being slightly *out* —
    a record mastered against A=442, a guitar tuned by ear, a piano nobody has
    touched since spring. Measured by resampling a room capture, which detunes
    and speeds up together, alignment survived a pure tempo change of ten
    percent and collapsed at a third of a semitone of detuning: 95 % of windows
    located to within a second became 36 %, then 1 %. The tempo was never the
    problem. Interpolating between neighbouring pitch classes lets the search
    cover the gap between semitones as well as the semitones themselves.
    """
    i = int(np.floor(semitones))
    f = float(semitones) - i
    a = np.roll(chroma, i, axis=0)
    if f <= 1e-6:
        return a
    b = np.roll(chroma, i + 1, axis=0)
    out = (1.0 - f) * a + f * b
    out = out - out.mean(axis=0, keepdims=True)
    return out / np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-8)


def _pitch_class_map(sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Which pitch class each FFT bin belongs to, and which bins to use at all."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    usable = (freqs >= F_MIN) & (freqs <= F_MAX)
    # MIDI note number, then pitch class. 69 = A4 = 440 Hz.
    with np.errstate(divide="ignore"):
        midi = 69 + 12 * np.log2(np.maximum(freqs, 1e-9) / 440.0)
    pc = np.mod(np.rint(midi).astype(int), 12)
    return pc, usable


def chromagram(audio: np.ndarray, sr: int = 16000, hop_s: float = HOP_S,
               smooth_s: float = SMOOTH_S) -> np.ndarray:
    """A (12, frames) summary of which note classes are sounding.

    Each frame is L2-normalised, so how loud the room is stops mattering — only
    the balance between pitch classes survives, which is what a chord is.
    """
    audio = np.asarray(audio, dtype=np.float32).ravel()
    hop = max(1, int(round(hop_s * sr)))
    if len(audio) < N_FFT:
        audio = np.pad(audio, (0, N_FFT - len(audio)))

    # A Hann window and a plain STFT. scipy's stft would also do this, but it
    # normalises in a way that has to be undone, so the explicit version is
    # shorter to read than the version that explains itself.
    n_frames = 1 + (len(audio) - N_FFT) // hop
    if n_frames < 1:
        return np.zeros((12, 0), dtype=np.float32)
    window = np.hanning(N_FFT).astype(np.float32)
    idx = np.arange(N_FFT)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = audio[idx] * window
    spec = np.abs(np.fft.rfft(frames, axis=1))

    pc, usable = _pitch_class_map(sr, N_FFT)
    spec = np.log1p(LOG_GAMMA * spec[:, usable])
    pcs = pc[usable]

    out = np.zeros((n_frames, 12), dtype=np.float32)
    for k in range(12):
        sel = pcs == k
        if sel.any():
            out[:, k] = spec[:, sel].sum(axis=1)

    if smooth_s > 0:
        w = max(1, int(round(smooth_s / hop_s)))
        if w > 1:
            kern = np.ones(w, dtype=np.float32) / w
            out = np.apply_along_axis(
                lambda c: np.convolve(c, kern, mode="same"), 0, out)

    # Centre each frame across its twelve classes before normalising, so what
    # survives is the SHAPE of the chord rather than how much energy the frame
    # had. Without this every frame is a nearly uniform vector — real music puts
    # some energy in all twelve classes once harmonics are counted — and every
    # cosine similarity comes out at 0.996 or so. Measured on a room capture,
    # the whole score landscape spanned 0.9912 to 0.9992, the right answer beat
    # the best rival by five ten-thousandths, and no confidence measure built on
    # that difference could mean anything. Centring turns the similarity into a
    # correlation, which uses the whole range from -1 to 1.
    out = out - out.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(norm, 1e-8)
    return out.T.astype(np.float32)          # (12, frames)


@dataclass
class ChromaReading:
    """One answer to "where in the song are we", and how much to believe it."""
    song: float          # song time the END of the query sits at
    score: float         # similarity at the winning position, 0..1
    weight: float        # how much better than the best rival place
    transpose: int       # semitones the query had to be shifted to match
    spread: float        # seconds between the winner and its nearest real rival


class ChromaLocator:
    """Finds a short piece of audio inside a reference recording.

    Built once per song from the reference the deck's timestamps came from, then
    asked repeatedly where a couple of seconds of microphone belongs.
    """

    def __init__(self, reference: np.ndarray, sr: int = 16000,
                 hop_s: float = HOP_S, transpositions: int = 12):
        self.sr = sr
        self.hop_s = hop_s
        self.ref = chromagram(reference, sr, hop_s)      # (12, N)
        self.duration = self.ref.shape[1] * hop_s
        self.transpositions = transpositions
        # Correlating against a reference whose frames are unit vectors means the
        # score at a lag is the mean cosine similarity there, which is bounded
        # and comparable between songs.
        self._ref_frames = self.ref.shape[1]

    # ------------------------------------------------------------------ query

    def _scores(self, q: np.ndarray) -> np.ndarray:
        """Similarity of the query at every start position in the reference."""
        nq = q.shape[1]
        if nq == 0 or self._ref_frames < nq:
            return np.zeros(0, dtype=np.float32)
        # Cross-correlate each pitch class and sum: the total is the sum over
        # query frames of the dot product with the reference at that lag, which
        # for unit-norm frames is the mean cosine similarity times nq.
        acc = None
        for k in range(12):
            c = signal.correlate(self.ref[k], q[k], mode="valid")
            acc = c if acc is None else acc + c
        return (acc / nq).astype(np.float32)

    def locate(self, query: np.ndarray, prior: Optional[float] = None,
               search_s: Optional[float] = None) -> Optional[ChromaReading]:
        """Where does this audio sit in the reference?

        `prior` and `search_s` narrow the search to a window around where we
        already think we are. Narrowing is an optimisation *and* a policy: a
        song that repeats itself has several right answers and the nearest one
        is usually the one meant. Passing no prior searches the whole song,
        which is what a cold start and a lost estimate both need.
        """
        q = chromagram(query, self.sr, self.hop_s)
        if q.shape[1] < 4:
            return None

        best = None
        for semis in range(self.transpositions):
            qq = np.roll(q, semis, axis=0) if semis else q
            s = self._scores(qq)
            if s.size == 0:
                continue
            lo, hi = 0, s.size
            if prior is not None and search_s is not None:
                # The score index is the START of the query, so a prior about
                # where the query ENDS has to be moved back by its length.
                centre = (prior - q.shape[1] * self.hop_s) / self.hop_s
                lo = max(0, int(centre - search_s / self.hop_s))
                hi = min(s.size, int(centre + search_s / self.hop_s) + 1)
                if hi - lo < 4:
                    lo, hi = 0, s.size
            window = s[lo:hi]
            if window.size == 0:
                continue
            i = int(np.argmax(window)) + lo
            if best is None or s[i] > best[1]:
                best = (i, float(s[i]), semis, s)

        if best is None:
            return None
        i, peak, semis, s = best

        # How much better is this than the best place that is genuinely
        # somewhere else? That difference, not the raw score, is what says
        # whether the answer is "here" or "one of these four choruses".
        guard = int(PEAK_SEPARATION_S / self.hop_s)
        masked = s.copy()
        masked[max(0, i - guard):i + guard + 1] = -np.inf
        rival = int(np.argmax(masked)) if np.isfinite(masked).any() else None
        rival_score = float(masked[rival]) if rival is not None else 0.0
        margin = max(0.0, peak - rival_score)

        song_end = (i + q.shape[1]) * self.hop_s
        return ChromaReading(
            song=song_end,
            score=peak,
            weight=margin,
            transpose=semis,
            spread=(abs(rival - i) * self.hop_s if rival is not None else 0.0),
        )

    def landscape(self, query: np.ndarray, transpose: Optional[int] = None
                  ) -> tuple[np.ndarray, int, float]:
        """The whole score curve, not just its peak.

        A single window is thin evidence — a couple of seconds of a song that
        repeats itself is genuinely several places at once — and taking its
        argmax throws away the fact that it was a close call. The tracker wants
        the curve so it can add up what successive windows agree about.

        Returns the curve indexed by the song frame the query *ends* at, the
        transposition that won, and the query's length in seconds.
        """
        q = chromagram(query, self.sr, self.hop_s)
        nq = q.shape[1]
        if nq < 4 or self._ref_frames < nq:
            return np.zeros(0, dtype=np.float32), 0, 0.0

        best, best_semis = None, 0.0
        if transpose is None:
            span = list(range(self.transpositions))
        else:
            span = [transpose]
        for semis in span:
            qq = rotate(q, semis) if semis else q
            s = self._scores(qq)
            if s.size and (best is None or s.max() > best.max()):
                best, best_semis = s, float(semis)
        # Refine between semitones, if `FINE_STEPS` has been given any. It is
        # empty by default and the note on the constant says why.
        if best is not None and FINE_STEPS:
            for frac in FINE_STEPS:
                qq = rotate(q, best_semis + frac)
                s = self._scores(qq)
                if s.size and s.max() > best.max():
                    best, best_semis = s, best_semis + frac
        if best is None:
            return np.zeros(0, dtype=np.float32), 0, 0.0

        # Index by where the query ENDS, so the curve can be read directly as
        # "the song is here now" without every caller repeating the shift. A
        # query starting at the last possible frame ends one past the reference's
        # last frame, hence the +1.
        out = np.full(self._ref_frames + 1, -np.inf, dtype=np.float32)
        out[nq:nq + best.size] = best
        return out, best_semis, nq * self.hop_s


# --------------------------------------------------------------------------- #
# following, rather than locating once
# --------------------------------------------------------------------------- #

# How fast old evidence stops counting. This is the single number that decides
# how quickly the follower can change its mind, so it is also the number the
# 3-second goal is spent on: a band that goes somewhere else has to out-argue
# roughly this much accumulated history before the peak moves.
DECAY_S = 2.0

# A band does not play at the record's tempo, so a belief carried forward by a
# plain clock drifts out of register with the evidence. Spreading it by a little
# each step covers a few percent of tempo error without blurring the answer.
DIFFUSION_S = 0.10

# How big a lead the place we already believe in is allowed to build up.
#
# Unbounded, by measurement. The theory was appealing — the incumbent
# accumulates evidence for as long as it has been right, so a long clean track
# makes a real jump progressively harder to accept — and it is simply not what
# the numbers said. Swept at 3, 4, 6, 10 and 20 against seven spliced room
# captures, every finite ceiling was worse than none, and the tighter it got the
# worse it was: median tracking error went from 0.04 s unbounded to 18 s at a
# ceiling of 20 and to 50-60 s below that. The accumulated lead is not an
# obstacle to changing our mind, it is what makes the answer stable enough to be
# worth anything, and a jump is better caught by watching raw readings disagree
# than by handicapping the incumbent.
CEILING = float("inf")

# How much better a distant place has to look before the answer jumps to it.
#
# The belief already makes a rival earn its position over several windows, but
# the answer read off it was the bare argmax, and that can flip on a single
# window even when the two peaks are a hair apart. A vamp is where this shows:
# the band holds on a bar, that bar is by construction the least distinctive
# audio in the song, and the tracker was measured flipping between the held bar
# at 118 s and a spurious match at 281 s on alternate windows — driving the deck
# to a slide from another verse and back, twice a second.
#
# Somewhere nearby is not asked to clear this, so ordinary tracking is
# unaffected; only leaving for somewhere else is. In units of the belief's own
# MAD, like every other confidence in this module.
SWITCH_MARGIN = 1.5
# When leaving, peaks this close (in MADs) to the best are "the same evidence";
# the nearest of them to the held position wins. Swept 2026-08-25: 0.25 and
# 0.5 recover Volcano's skipped verse to the right copy and keep the unit
# suite's "band goes back to the top of a section" case; 0.75 and 1.0 let a
# weaker, nearer peak win there and put the tracker 16 s out.
NEAR_MARGIN = 0.5

# How much the memory is shortened when the place we believe in stops
# explaining what we are hearing.
#
# A fixed memory has to serve two jobs that want opposite things: it should be
# long while the answer is right, because that is what makes it steady, and
# short the moment it is wrong, because that is what lets it move. A band
# skipping a section is the case where a fixed memory is worst — the incumbent
# has minutes of accumulated agreement and the new place starts from nothing —
# and it measured as the one thing the tracker was still bad at, a median of
# 8.25 s to re-lock against 2.50 s for a repeat.
#
# So the memory is scaled by how well the believed position still accounts for
# the newest window. While it does, nothing changes. When it stops, history is
# discounted and the evidence in front of us is allowed to win quickly.
# Swept against seven spliced room captures: 0.25 and 0.7 both put the median
# skip at 2.25 s, 1.0 (no scaling at all) leaves it at 8.25 s, and 0.7 is the
# value that gets there without making the worst repeat worse — 5.2 s against
# 9.2 s at 0.25. Two songs fail to re-lock from a skip at every setting tried,
# which is a different problem and not this one.
MIN_TRUST_KEEP = 0.7

# A song that repeats a section verbatim is genuinely ambiguous, and no
# confidence measure separates the copies, because the audio really is the same:
# measured on a spliced skip, the tracker locked smoothly and *confidently* onto
# a later copy 85 s past the truth — z of 5 on a scale where 4 is a good reading
# — and tracked it happily to the end.
#
# The obvious answer is arithmetic rather than sound. Skipping a section moves a
# band ten to forty seconds; moving two minutes in one step is a mis-match, not
# a band, and could be made to pay for itself. It was tried, as a soft cost on
# distance from the believed position, and it is not here because it measured
# worse: unconditionally it took three of seven songs from tracking to
# permanently lost, because a follower that locks on wrongly during an intro can
# then never afford to leave. Gating it on still explaining what we hear
# recovered two of those three and left the last one at a median error of 155 s
# against 0.11 s without it. A rule about how far a band can move is worth
# nothing if you did not know where they were to begin with, and knowing that
# reliably is the problem it was supposed to solve.
#
# Below this the peak is not meaningfully above the rest of the curve and the
# reading is refused. Measured on room captures: correct readings sit at a
# median of about 4 on this scale and wrong ones at 2.8, so the two overlap and
# no threshold separates them cleanly — which is the reason evidence is summed
# over time rather than trusted one window at a time.
MIN_PEAK_Z = 3.0


@dataclass
class TrackReading:
    song: float          # where the song is, at the wall clock just fed in
    z: float             # how far the peak stands above the rest of the curve
    rival_gap: float     # how much better than the best place somewhere else
    transpose: int


class ChromaTracker:
    """Follows a song by adding up what successive windows agree about.

    Each window contributes a whole score curve rather than a vote for its own
    argmax. The curves are carried forward by the wall clock and summed with a
    short memory, so a place has to keep being the best answer to stay the best
    answer — and a band that moves somewhere else builds a new peak there within
    a couple of windows rather than having to win a single one outright.
    """

    def __init__(self, locator: ChromaLocator, decay_s: float = DECAY_S,
                 diffusion_s: float = DIFFUSION_S, ceiling: float = CEILING):
        self.loc = locator
        self.hop_s = locator.hop_s
        self.decay_s = decay_s
        self.ceiling = ceiling
        self._belief: Optional[np.ndarray] = None
        self._reported: Optional[float] = None
        self._last_wall: Optional[float] = None
        self._transpose: Optional[int] = None
        w = max(1, int(round(diffusion_s / self.hop_s)))
        self._kernel = np.ones(w, dtype=np.float32) / w

    def update(self, query: np.ndarray, wall_end: float) -> Optional[TrackReading]:
        """Fold in a window of audio that ends at `wall_end`."""
        curve, semis, _ = self.loc.landscape(query, self._transpose)
        if curve.size == 0:
            return None
        fresh = np.where(np.isfinite(curve), curve, np.nan)
        med = np.nanmedian(fresh)
        mad = np.nanmedian(np.abs(fresh - med)) + 1e-9
        z = np.nan_to_num((fresh - med) / mad, nan=0.0)

        if self._belief is None or self._last_wall is None:
            self._belief = z
        else:
            # Carry the old belief forward by however much wall clock passed,
            # then let it go slightly soft so a band running a little fast or
            # slow still lands on top of its own history.
            shift = int(round((wall_end - self._last_wall) / self.hop_s))
            moved = np.roll(self._belief, shift)
            if shift > 0:
                moved[:shift] = 0.0
            elif shift < 0:
                moved[shift:] = 0.0
            if self._kernel.size > 1:
                moved = np.convolve(moved, self._kernel, mode="same")
            if self._reported is not None:
                self._reported += (wall_end - self._last_wall)
            keep = float(np.exp(-(wall_end - self._last_wall) / self.decay_s))
            if self._reported is not None:
                idx = int(round(self._reported / self.hop_s))
                if 0 <= idx < z.size and z.max() > 0:
                    trust = float(np.clip(z[idx] / z.max(), 0.0, 1.0))
                    keep *= MIN_TRUST_KEEP + (1.0 - MIN_TRUST_KEEP) * trust
            b = keep * moved + z
            # Re-centred every step so the curve describes how far ahead each
            # place is rather than how long we have been listening: every
            # position accumulates some evidence, and without this the whole
            # curve drifts upward together and any ceiling on it saturates the
            # baseline along with the peak. `ceiling` is unbounded by default
            # for the reason on the constant.
            self._belief = np.minimum(b - np.median(b), self.ceiling)

        self._last_wall = wall_end
        # Only commit to a key once there is a settled answer; re-searching all
        # twelve every window is both wasteful and a way to wander between them.
        if self._transpose is None and self._belief.max() > 0:
            self._transpose = semis

        b = self._belief
        i = int(np.argmax(b))
        bmed = float(np.median(b))
        bmad = float(np.median(np.abs(b - bmed))) + 1e-9
        # Hysteresis: staying is free, leaving is not.
        if self._reported is not None:
            held = int(round(self._reported / self.hop_s))
            if 0 <= held < b.size and abs(i - held) * self.hop_s > PEAK_SEPARATION_S:
                if b[i] - b[held] < SWITCH_MARGIN * bmad:
                    i = held
                else:
                    # Leaving. A chorus sung three times is three peaks that
                    # the audio cannot tell apart; among the ones within
                    # NEAR_MARGIN of the best, the nearest to where we were
                    # is the one the band most likely went to. Measured on a
                    # skipped verse of "Volcano": the tracker locked onto a
                    # verbatim copy 73 s ahead for 7 s, z 5-8, instead of the
                    # copy 13 s ahead. (A penalty on distance itself was tried
                    # earlier and measured worse — it also refuses real jumps.)
                    i = self._nearest_peak(b, i, held, bmad)
        peak_z = (float(b[i]) - bmed) / bmad
        guard = int(PEAK_SEPARATION_S / self.hop_s)
        m = b.copy()
        m[max(0, i - guard):i + guard + 1] = -np.inf
        rival = float(m.max()) if np.isfinite(m).any() else 0.0
        self._reported = i * self.hop_s
        return TrackReading(song=i * self.hop_s, z=peak_z,
                            rival_gap=(float(b[i]) - rival) / bmad,
                            transpose=self._transpose or 0)

    def _nearest_peak(self, b: np.ndarray, best: int, held: int, bmad: float) -> int:
        """Among peaks within NEAR_MARGIN*MAD of `best`, the one nearest `held`."""
        guard = max(1, int(PEAK_SEPARATION_S / self.hop_s))
        floor = float(b[best]) - NEAR_MARGIN * bmad
        # local maxima over a window of one peak separation
        cand = []
        n = b.size
        for j in range(n):
            if b[j] < floor:
                continue
            lo, hi = max(0, j - guard), min(n, j + guard + 1)
            if b[j] >= b[lo:hi].max():
                cand.append(j)
        if not cand:
            return best
        return min(cand, key=lambda j: (abs(j - held), -b[j]))

    def reset(self):
        self._belief = None
        self._reported = None
        self._last_wall = None
