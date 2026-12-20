"""Fetch real lyrics — with timestamps — from LRCLIB.

LRCLIB (https://lrclib.net) is an open lyrics database with a public API and,
crucially, *synced* lyrics: LRC files carrying a timestamp per line. That turns
a display problem into a timing asset. Knowing when each line is sung means we
can cut the recording at slide boundaries and transcribe each piece directly,
instead of fuzzily aligning a whole-song transcript against the words.

**Matching a release is done on duration, not title.** Searching by title alone
confidently returns the wrong song — "Freedom" finds Wham, "For All My Days"
finds Bullet For My Valentine, both with synced lyrics and total conviction.
Our durations come from the actual release, so a match inside a couple of
seconds is the same recording; anything else is rejected rather than guessed.

Live recordings are the usual failure: a live cut rarely matches its studio
duration, so `tolerance` is widened only deliberately, by the caller.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from loguru import logger

API = "https://lrclib.net/api/"
USER_AGENT = "AutoLyrics/0.1 (church slide automation; https://lrclib.net)"
DEFAULT_TOLERANCE = 3.0


@dataclass
class LyricLine:
    time_s: float
    text: str


@dataclass
class FetchedLyrics:
    track: str
    artist: str
    album: str
    duration: float
    lines: list[LyricLine] = field(default_factory=list)  # empty when unsynced
    plain: str = ""
    # LRCLIB's own id for the entry, when it came from there (0 for a file).
    # Lets a survey say *which* of a song's dozen entries a deck resolved to.
    lrclib_id: int = 0

    @property
    def synced(self) -> bool:
        return bool(self.lines)


def _api(path: str, **params) -> object:
    url = API + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def parse_lrc(text: str) -> list[LyricLine]:
    """Parse an LRC body into timestamped lines, dropping blanks and metadata."""
    out: list[LyricLine] = []
    for raw in (text or "").splitlines():
        stamps = re.findall(r"\[(\d+):(\d+(?:[.:]\d+)?)\]", raw)
        body = re.sub(r"\[[^\]]*\]", "", raw).strip()
        if not stamps:
            continue
        for mm, ss in stamps:  # a line can carry several stamps (repeats)
            t = int(mm) * 60 + float(ss.replace(":", "."))
            if body:
                out.append(LyricLine(t, body))
    out.sort(key=lambda l: l.time_s)
    return out


def _bare_title(track: str) -> str:
    """Title without Apple Music / Spotify decorations."""
    bare = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", track)
    return re.sub(r"\s*feat\..*$", "", bare, flags=re.I).strip()


def _query_variants(track: str) -> list[str]:
    """Search strings to try, most specific first.

    Apple Music decorates titles — "(Live)", "[Live at Decatur City]",
    "(feat. X)" — while LRCLIB usually indexes the plain title.
    """
    bare = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", track)
    bare = re.sub(r"\s*feat\..*$", "", bare, flags=re.I).strip()
    out = [track, bare]
    feat = re.search(r"feat\.\s*([^)\]]+)", track, flags=re.I)
    if feat:
        out.append(f"{bare} {feat.group(1).strip()}")
    return [q for q in dict.fromkeys(out) if q]


def fetch(
    track: str,
    duration: float,
    tolerance: float = DEFAULT_TOLERANCE,
    artist_hint: str = "",
) -> Optional[FetchedLyrics]:
    """Best confident LRCLIB match for a track, or None.

    `duration` gates the match; `tolerance` is how far off the release may be.
    Widen it only when you know you're matching a live cut against a studio one,
    and check the artist before trusting the result.
    """
    best: Optional[tuple[int, float, dict]] = None

    # Exact lookup first. Free-text search ranks by relevance and truncates, so
    # the right release can sit outside the returned page even when LRCLIB
    # plainly has it — that accounted for every "no synced lyrics" failure in a
    # 120-song run whose corpus was itself built from LRCLIB.
    if artist_hint:
        for name in dict.fromkeys([track, _bare_title(track)]):
            try:
                hit = _api("get", track_name=name, artist_name=artist_hint,
                           duration=int(round(duration)))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                hit = None
            if isinstance(hit, dict) and hit.get("id"):
                delta = abs((hit.get("duration") or 0) - duration)
                if delta <= tolerance:
                    usable = _sync_covers(hit.get("syncedLyrics"),
                                          hit.get("duration") or duration)
                    best = (0 if usable else 1, delta, hit)
                    if usable:
                        break
            time.sleep(0.2)

    # Structured search first, then free text. LRCLIB ranks `q` by relevance
    # over the whole catalogue, so a common title returns twenty other artists
    # and the right release never appears — "The Heart Of Worship" yields no
    # candidate at the correct 181 s until the artist is part of the query.
    searches: list[dict] = []
    if artist_hint:
        for name in dict.fromkeys([track, _bare_title(track)]):
            searches.append({"track_name": name, "artist_name": artist_hint})
    for q in _query_variants(track):
        if artist_hint:
            searches.append({"q": f"{q} {artist_hint}"})
        searches.append({"q": q})

    for params in searches:
        if best and best[0] == 0:
            break
        try:
            hits = _api("search", **params)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            logger.warning(f"LRCLIB search {params} failed: {e}")
            continue
        if not isinstance(hits, list):
            continue
        for h in hits:
            delta = abs((h.get("duration") or 0) - duration)
            if delta > tolerance:
                continue
            if artist_hint and not _artist_close(h.get("artistName", ""), artist_hint):
                continue
            # LRCLIB is community-sourced and some synced entries are broken:
            # "Who You Say I Am" has one whose 55 lines all sit inside the first
            # 79 s of a 329 s track. Those timings look authoritative and would
            # drive the whole deck in the first minute, so require the stamps to
            # actually span the song before trusting them.
            usable_sync = _sync_covers(h.get("syncedLyrics"), h.get("duration") or duration)
            cand = (0 if usable_sync else 1, delta, h)
            if best is None or cand[:2] < best[:2]:
                best = cand
        time.sleep(0.35)  # be polite to a free community API
        if best and best[0] == 0 and best[1] < 1.0:
            break

    if not best:
        logger.warning(
            f"LRCLIB: no release within {tolerance:.0f}s of {duration:.0f}s for '{track}'"
        )
        return None

    _, delta, h = best
    synced = h.get("syncedLyrics") or ""
    # Keep the timestamps only if they span the track; a truncated entry is
    # worse than none, because the caller would trust it.
    trusted = _sync_covers(synced, float(h.get("duration") or duration))
    if synced and not trusted:
        logger.warning(
            f"discarding truncated timings for '{h.get('trackName')}' "
            f"[{h.get('albumName')}] — stamps stop at "
            f"{parse_lrc(synced)[-1].time_s:.0f}s of {h.get('duration')}s"
        )
    result = FetchedLyrics(
        track=h.get("trackName", ""),
        artist=h.get("artistName", ""),
        album=h.get("albumName", "") or "",
        duration=float(h.get("duration") or 0),
        lines=parse_lrc(synced) if trusted else [],
        plain=(h.get("plainLyrics") or "").strip(),
    )
    logger.info(
        f"LRCLIB: '{track}' -> {result.artist} — {result.track} "
        f"(Δ{delta:.1f}s, {'synced' if result.synced else 'plain only'})"
    )
    return result


def _artist_close(a: str, b: str) -> bool:
    """Same act, allowing for collaborators.

    Worship releases are full of them, and a whole-string ratio punishes the
    longer credit: "Passion, Matt Redman" vs "Passion" scores 0.52 and would be
    rejected, losing the only entry whose timings actually fit the track.
    """
    na, nb = a.lower().strip(), b.lower().strip()
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return True
    lead_a = re.split(r"[,&/]| feat| ft\.| with ", na)[0].strip()
    lead_b = re.split(r"[,&/]| feat| ft\.| with ", nb)[0].strip()
    if lead_a and lead_b and (lead_a in nb or lead_b in na):
        return True
    return SequenceMatcher(None, na, nb).ratio() > 0.6


MIN_SYNC_COVERAGE = 0.55
MAX_SYNC_OVERRUN = 1.06


def _sync_covers(synced: Optional[str], duration: float) -> bool:
    """Do these timestamps plausibly fit this track — neither short nor long?

    Both ends have burned us on real data:

    * **truncated** — "Who You Say I Am" has an entry whose 55 lines all sit
      inside the first 79 s of a 329 s track. It would fire the whole deck
      before the first chorus.
    * **overrunning** — a 181 s cut of "The Heart Of Worship" carries the
      367 s version's timings, so 39 of its 75 lines fall past the end and the
      deck stalls halfway.

    Songs usually have several entries at the same duration, so rejecting the
    incoherent ones is what lets a good one win rather than losing the song.
    """
    if not synced or duration <= 0:
        return False
    lines = parse_lrc(synced)
    if len(lines) < 4:
        return False
    ratio = lines[-1].time_s / duration
    return MIN_SYNC_COVERAGE <= ratio <= MAX_SYNC_OVERRUN


# --------------------------------------------------------------------------- #
# slides and sections
# --------------------------------------------------------------------------- #

@dataclass
class LyricSlide:
    index: int
    text: str
    start_s: float
    end_s: float
    section: str = ""
    # When each of this slide's own lines starts. Needed to fire on the
    # second-to-last WORD: that word sits inside the final line, so the slide's
    # overall span (which trails into instrumental) is too coarse to locate it.
    line_times: list[float] = field(default_factory=list)

    @property
    def last_line_start(self) -> float:
        return self.line_times[-1] if self.line_times else self.start_s


def _norm(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def to_slides(
    lyrics: FetchedLyrics, lines_per_slide: int = 2, song_duration: float = 0.0
) -> list[LyricSlide]:
    """Group timestamped lines into slides with real start/end times.

    Two lines per slide by default: one line is too few words to match
    reliably, four leaves the slide up long after the congregation has read it.
    A gap in the timestamps means an instrumental break, and a slide never
    spans one — that boundary is a real section change.
    """
    if not lyrics.synced:
        return []

    total = song_duration or lyrics.duration or (lyrics.lines[-1].time_s + 8)

    # Some LRC entries overrun the track — Phil Wickham's "Always Forever" is
    # 242 s with its last line stamped at 265.6 s. A cue past the end of the
    # song can never fire, so the deck would simply stop partway through.
    lines = [l for l in lyrics.lines if l.time_s <= total]
    dropped = len(lyrics.lines) - len(lines)
    if dropped:
        logger.warning(
            f"dropped {dropped} lyric line(s) stamped past the end of a "
            f"{total:.0f}s track (last was {lyrics.lines[-1].time_s:.1f}s)"
        )
    # A few trailing strays are bad data; losing a big share means the timings
    # don't belong to this release at all, and guessing would put wrong words
    # on the screen.
    if len(lines) < 4 or dropped > 0.15 * len(lyrics.lines):
        logger.warning("timings do not fit this release — treating as unsynced")
        return []
    gaps = [
        (lines[i + 1].time_s - lines[i].time_s) if i + 1 < len(lines) else 4.0
        for i in range(len(lines))
    ]
    typical = sorted(g for g in gaps if g > 0)
    break_gap = max(6.0, 3 * typical[len(typical) // 2]) if typical else 8.0

    slides: list[LyricSlide] = []
    buf: list[LyricLine] = []

    def flush(end_s: float):
        if not buf:
            return
        slides.append(LyricSlide(
            index=len(slides),
            text="\n".join(l.text for l in buf),
            start_s=buf[0].time_s,
            end_s=end_s,
            line_times=[l.time_s for l in buf],
        ))
        buf.clear()

    for i, line in enumerate(lines):
        buf.append(line)
        nxt = lines[i + 1].time_s if i + 1 < len(lines) else total
        if len(buf) >= lines_per_slide or gaps[i] >= break_gap or i == len(lines) - 1:
            flush(nxt)

    _label_sections(slides)
    return slides


def _label_sections(slides: list[LyricSlide]) -> None:
    """Name each slide's section from repetition, not position.

    A chorus is whatever comes back. Clustering on text means the label follows
    the words, so it stays correct when the arrangement changes — which keying
    on slide number cannot do.
    """
    reps: list[tuple[str, int]] = []  # (representative text, cluster id)
    cluster_of: list[int] = []
    for s in slides:
        key = _norm(s.text)
        found = None
        for text, cid in reps:
            if SequenceMatcher(None, key, text).ratio() > 0.72:
                found = cid
                break
        if found is None:
            found = len(reps)
            reps.append((key, found))
        cluster_of.append(found)

    counts: dict[int, int] = {}
    for cid in cluster_of:
        counts[cid] = counts.get(cid, 0) + 1

    # Anything sung more than once is refrain-like. Don't try to guess which
    # repeat is "the" chorus: a chorus split across two slides yields two
    # distinct repeated clusters, and naming one of them "verse" is just wrong.
    # Neutral, stable labels are what the timing learner needs anyway — real
    # names come from ProPresenter's groups when the song was imported there.
    letters, verse_no, seen = 0, 0, {}
    for s, cid in zip(slides, cluster_of):
        if cid in seen:
            s.section = seen[cid]
            continue
        if counts[cid] >= 2:
            seen[cid] = f"section {chr(ord('a') + letters)}"
            letters += 1
        else:
            verse_no += 1
            seen[cid] = f"verse {verse_no}"
        s.section = seen[cid]


# --------------------------------------------------------------------------- #
# the studio version, when the room is playing something else
# --------------------------------------------------------------------------- #

def _from_hit(h: dict) -> FetchedLyrics:
    return FetchedLyrics(
        track=h.get("trackName", "") or "",
        artist=h.get("artistName", "") or "",
        album=h.get("albumName", "") or "",
        duration=float(h.get("duration") or 0),
        lines=parse_lrc(h.get("syncedLyrics")),
        plain=(h.get("plainLyrics") or "").strip(),
        lrclib_id=int(h.get("id") or 0),
    )


def _is_live(h: dict) -> bool:
    album = (h.get("albumName") or "").lower()
    name = (h.get("trackName") or "").lower()
    return "live" in album or "live" in name


def fetch_studio_candidates(
    title: str,
    artist: str = "",
    live_duration: float = 0.0,
    include_live: bool = False,
    cache_dir: Optional[str] = None,
) -> list[FetchedLyrics]:
    """Every synced STUDIO entry LRCLIB has for a song, best guess first.

    Modelled on `tests/cover_replay.studio_lyrics`, for the case where the
    duration we hold is deliberately the wrong one: a church deck carries no
    duration at all and the band in the room will not match any release. So
    the duration gate `fetch` relies on is replaced by two things — live cuts
    are set aside (by name, and by being the length of the cut in the room),
    and the caller is handed *all* the candidates rather than one, because the
    only reliable way to pick between "Great Things" by three artists is to
    see which one's words are on the deck (see `deck_timing.choose_lyrics`).

    Ordering: the most common duration to the second first (a song's single,
    album cut and compilation copy usually agree), more lines before fewer.
    With no artist the search is by title alone, so unrelated songs of the
    same name are in the list on purpose; with an artist LRCLIB filters, and
    an artist that matches nothing (CCLI *writer* credits rarely equal the
    performer) falls back to the title-only search rather than returning none.

    `cache_dir` keeps the raw search results on disk: surveying 441 decks is
    hundreds of queries against a free community API, and a question about
    alignment policy should not re-ask every one of them.
    """
    bare = _bare_title(title)
    if not bare:
        return []
    queries: list[dict] = []
    if artist:
        queries.append({"track_name": bare, "artist_name": artist})
    queries.append({"track_name": bare})
    queries.append({"q": bare})

    hits_by_id: dict[int, dict] = {}
    for params in queries:
        hits = _search_cached(params, cache_dir)
        for h in hits:
            hid = int(h.get("id") or 0)
            if hid and hid not in hits_by_id:
                hits_by_id[hid] = h
        # The structured query answered; the free-text one is only a net for
        # titles LRCLIB indexes under a decoration ("(Radio Edit)").
        if len([h for h in hits_by_id.values() if h.get("syncedLyrics")]) >= 3:
            break

    cands: list[tuple[float, dict]] = []
    for h in hits_by_id.values():
        dur = float(h.get("duration") or 0)
        if not dur:
            continue
        if live_duration and abs(dur - live_duration) < 4.0:
            continue
        if not include_live and _is_live(h):
            continue
        if not _sync_covers(h.get("syncedLyrics"), dur):
            continue
        cands.append((dur, h))
    if not cands:
        return []
    by_dur: dict[int, list[dict]] = {}
    for dur, h in cands:
        by_dur.setdefault(int(round(dur)), []).append(h)
    ordered: list[FetchedLyrics] = []
    for _, group in sorted(by_dur.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        for h in sorted(group, key=lambda h: -len(parse_lrc(h.get("syncedLyrics")))):
            ordered.append(_from_hit(h))
    return ordered


def fetch_studio(title: str, artist: str = "", live_duration: float = 0.0,
                 cache_dir: Optional[str] = None) -> Optional[FetchedLyrics]:
    """The single most likely studio entry — `fetch_studio_candidates()[0]`."""
    cands = fetch_studio_candidates(title, artist, live_duration, cache_dir=cache_dir)
    return cands[0] if cands else None


def _search_cached(params: dict, cache_dir: Optional[str]) -> list[dict]:
    """One LRCLIB search, served from `cache_dir` when it has been asked before."""
    import hashlib
    from pathlib import Path

    path = None
    if cache_dir:
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"search-{key}.json"
        if path.exists():
            try:
                cached = json.loads(path.read_text())
                if isinstance(cached, list):
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
    try:
        hits = _api("search", **params)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        logger.warning(f"LRCLIB search {params} failed: {e}")
        return []
    time.sleep(0.35)  # be polite to a free community API
    hits = hits if isinstance(hits, list) else []
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(hits))
        except OSError:
            pass
    return hits


def load_lrc(path, title: str = "", artist: str = "") -> FetchedLyrics:
    """Synced lyrics from an .lrc file on disk, for a song LRCLIB does not have.

    Honours the `[ti:]`, `[ar:]` and `[length:]` header tags when the caller
    gives nothing better; the duration falls back to the last stamp plus a
    tail, which is what `to_slides` would have assumed anyway.
    """
    from pathlib import Path

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    tags = dict(re.findall(r"^\[([a-z]+):\s*([^\]]*)\]\s*$", text, flags=re.M))
    lines = parse_lrc(text)
    duration = 0.0
    m = re.match(r"(\d+):(\d+(?:\.\d+)?)", tags.get("length", ""))
    if m:
        duration = int(m.group(1)) * 60 + float(m.group(2))
    if not duration and lines:
        duration = lines[-1].time_s + 8.0
    return FetchedLyrics(
        track=title or tags.get("ti", "") or Path(path).stem,
        artist=artist or tags.get("ar", ""),
        album=tags.get("al", ""),
        duration=duration,
        lines=lines,
        plain="\n".join(l.text for l in lines),
    )


def _main():
    import sys

    if len(sys.argv) < 3:
        raise SystemExit('usage: python -m src.lyrics_source "Track Name" <duration_seconds>')
    track, dur = sys.argv[1], float(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_TOLERANCE

    got = fetch(track, dur, tolerance=tol)
    if not got:
        raise SystemExit("no confident match")
    print(f"\n{got.artist} — {got.track}  [{got.album}]  {got.duration:.0f}s  "
          f"{'SYNCED' if got.synced else 'plain only'}")
    slides = to_slides(got, song_duration=dur)
    if not slides:
        print("\n(no synced lyrics; plain text follows)\n")
        print(got.plain[:800])
        return
    print(f"{len(slides)} slides\n")
    for s in slides:
        print(f"[{s.index:2}] {s.start_s:6.1f}-{s.end_s:6.1f}s  {s.section:<9} "
              f"{s.text.replace(chr(10), ' / ')[:60]}")


if __name__ == "__main__":
    _main()
