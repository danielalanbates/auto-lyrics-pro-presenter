# AutoLyrics — Operator Instructions

Sunday-morning steps, how to add songs, and how to re-verify after changes. For architecture and the reasoning behind the design, see [README.md](README.md).

There are three ways to run it, and picking the right one matters more than any setting:

- **Music from a file on this Mac** (pre-service playlist, walk-in music) → **baked timeline**. AutoLyrics writes the timing into the ProPresenter deck, and ProPresenter advances itself. Exact, and it keeps working with AutoLyrics closed.
- **Music playing in Spotify** → **Spotify timeline**. Reads the playhead and drives slides over the API. Exact, but AutoLyrics has to stay running and Spotify has to be signed in.
- **A live band** → **listening path**. Uses the microphone and follows whatever presentation is active in ProPresenter (`src.follow_listen --pp "Song"`, or the menu-bar "Follow the room"). Nothing plays from this Mac and nothing needs signing in. Best-effort — see §4.

---

## 1. One-time setup

1. Install Python 3.11+ and dependencies:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
   `ffmpeg` must be on the PATH — it is what decodes the audio files.
2. In ProPresenter: **Settings → Network → Enable Network**. Leave the port on auto — AutoLyrics discovers it.
3. *(Spotify path only)* Run it once from Terminal and click **Allow** when macOS asks *"Terminal wants access to control Spotify"*. Until that's granted every Spotify call times out (`-1712`).
4. *(Listening path only)* Check the mic:
   ```bash
   .venv/bin/python -m src.main --list-devices
   ```

---

## 2. Sunday: music from a file (the normal case)

**Before the service** — build the decks once:

```bash
.venv/bin/python -m src.autolyrics ~/Music/Sunday --all --bake
```

Each song becomes a ProPresenter presentation with its own timeline inside it. Check them in ProPresenter: they appear in the library as `AutoLyrics - <song>`.

**During the service** — two equally good options:

- **Hands off ProPresenter entirely.** Play the set through AutoLyrics and it starts the music and ProPresenter's timeline together:
  ```bash
  .venv/bin/python -m src.autolyrics ~/Music/Sunday --all
  ```
- **Start the timeline and play the music yourself.** The deck's timing lives in ProPresenter, so anything that starts that presentation's timeline sets it running — a single API call, which is what a Stream Deck button, a Companion module or a macro would send:
  ```bash
  curl "http://localhost:$PORT/v1/presentation/$UUID/timeline/rewind"
  curl "http://localhost:$PORT/v1/presentation/$UUID/timeline/play"
  ```
  ProPresenter also has its own timeline transport in the presentation editor. *(Verified here: the timeline runs and fires every cue on ProPresenter's own clock — `tests/standalone_deck.py`. Which control in the editor starts it has not been confirmed in this repo; the API call above has.)*

Either way the operator watches. Nothing needs to be pressed per slide.

**If a slide comes up at the wrong moment, just advance it yourself.** AutoLyrics notices a jump it did not plan and **pauses the timeline** rather than dragging the screen back and fighting you in front of the room. On the Spotify path it also records the moment you chose against that section hand-off — `chorus → bridge`, not "slide 14" — so one correction fixes every occurrence of that hand-off and still applies after somebody re-orders the arrangement.

**If a song has no timed lyrics**, AutoLyrics says so and *leaves the screen alone* rather than guessing. Check first with:

```bash
.venv/bin/python -m src.autolyrics "song.m4a" --plan   # cues only; touches nothing
```

To see what in your library can be followed at all:

```bash
.venv/bin/python -m tests.local_corpus
```

---

## 3. Sunday: Spotify

1. Start ProPresenter.
2. Launch **AutoLyrics.app** (or `.venv/bin/python -m src.follow_spotify`).
3. Press play on the playlist in Spotify.

`♪▶` in the menu bar means it's following; `♪` idle; `♪!` needs attention — usually the Automation grant.

---

## 4. Sunday: live band (listen-only)

The song's deck is already in ProPresenter — imported the normal way, or baked by §2. Nothing plays from this Mac; the band plays, the microphone listens, and AutoLyrics moves the slides of **whatever presentation is active**.

1. Start ProPresenter (**21.3, demo mode is fine — nothing needs signing in**, and no Spotify, no Automation grant). Settings → Network → Enable Network.
2. Click the song's deck in ProPresenter so it is the active presentation.
3. Either pick **Follow the room (microphone)** in the AutoLyrics menu-bar app (`♪●` while listening), or run it from Terminal:
   ```bash
   .venv/bin/python -m src.follow_listen --pp "Song Name As It Appears In ProPresenter"
   ```
   `--pp` names the presentation to follow; the menu-bar item fills it in from ProPresenter's active presentation. Add `--confirm` to have every fired slide read back from ProPresenter. The first run downloads the Whisper model (`distil-small.en`, ~1 GB on disk).
4. Watch. The follower finds the downbeat itself — it is deliberately not told when the band starts — and puts each slide up before its first word is sung. If it loses the band it leaves the screen where it is rather than guessing; if the band repeats a chorus or skips a verse it re-anchors (8–10 s on the word route, ~2 s on `--chroma` when the performance *is* the recording the lyrics came from).

If the run stops at once with `unrecognized arguments: --pp`, the checkout predates the listen-only path; `--play song.m4a` (which also plays the file) is the older form.

The legacy reactive listener (`src.main --song`, lyrics from `~/songs/*.txt`) is kept only for `--list-devices`; it put 1 slide of 22 up on time and is not the live-band path.

---

## 5. Verification

```bash
# Timing logic only — instant, no ProPresenter needed
.venv/bin/python -m tests.test_section_timing

# What in this Mac's library has usable synced lyrics
.venv/bin/python -m tests.local_corpus

# The proving ground — real songs out loud, judged on whether each slide was
# live BEFORE its first word was sung
.venv/bin/python -m tests.timeline_playback --songs 8

# The deck advances itself with nothing of ours running
.venv/bin/python -m tests.standalone_deck --song Volcano

# Are LRCLIB's stamps true? Transcribe the audio and compare
.venv/bin/python -m tests.stamp_audit --songs 5

# Spotify path
.venv/bin/python -m tests.stress_timeline --target 100
.venv/bin/python -m tests.live_playback --songs 10

# Listening path — pure logic, instant
.venv/bin/python -m tests.test_acoustic_position
.venv/bin/python -m tests.test_acoustic_chroma

# Listening path — offline replays against real lyrics (CPU only, no speakers)
.venv/bin/python -m tests.listen_replay --songs 14
.venv/bin/python -m tests.cover_replay --all      # studio lyrics, a different band

# Listening path — out loud, real microphone, real ProPresenter (30% cap)
.venv/bin/python -m tests.live_listen --songs 4 --confirm

# The hundred — the proving run (hours; nothing else may use the speakers or the CPU)
.venv/bin/python -m tests.live_hundred --check-pp
.venv/bin/python -m tests.live_hundred --chroma --save-capture      # --resume to continue
.venv/bin/python -m tests.rows workspace/hundred.jsonl --wrong
```

Every test and what it proves is in [docs/TESTING.md](docs/TESTING.md).

---

## 6. Rules and gotchas

- **ProPresenter cannot load third-party code — but it does load a timeline.** Its plugin machinery installs Renewed Vision's own Resi/FairPlay helper and nothing else. What it *will* run is a presentation's own `Presentation.Timeline`, and that is where AutoLyrics puts the timing. This is why the baked path needs nothing of ours running during the song.
- **Speaker volume is capped at 30%** (`MAX_OUTPUT_VOLUME` in `tests/harness.py`, set back to 30 on 2026-08-12 on purpose) — so the **listening** path has to work with the music at or below the noise this Mac's own fans make under Whisper (0.00422 RMS idle, ~8× that transcribing). Every out-loud number in the README was measured at 30%. Don't raise it, and don't change the system volume by hand during a run: `set_test_volumes()` pins output 30 / input 90 and a changed level makes the run incomparable. *(The timeline paths never listen, so for them this only sets how loud the room is.)*
- **Kill stale shells and background jobs before any timing run.** A leftover `follow_listen`, `timeline_playback`, `routine_loop` or a second AutoLyrics app holds the microphone or the speakers, fires triggers into the same ProPresenter, and loads the CPU so Whisper windows drop — the run's numbers then describe the contention, not the product. Check with `pgrep -fl "src\.|tests\.|AutoLyrics"` and `launchctl print gui/$(id -u)/org.batesai.autolyrics.routine` (must say "Could not find service"), and `rm -f workspace/state/routine.lock`. Never run two instances of ProPresenter or of the app.
- **ProPresenter 21.3 in demo mode is the supported target.** Nothing is signed in: no Renewed Vision account, no Spotify, no Planning Center. The network API, presentation timelines, `timeline/play` and slide read-back all work unlicensed; `tests/standalone_deck.py` is the proof. Both `timeline.cues` and `cues_v2` are written into baked decks because which one 21.3 reads was not isolated.
- **Don't run this from a LaunchAgent.** macOS attributes TCC grants to the *responsible* process, so a launchd-spawned binary has neither Automation (AppleScript fails **-609**) nor Screen Recording. Use a Login Item, which runs in the GUI session.
- **Rebuilt decks need a fresh name.** ProPresenter caches a deck's parse by name for its whole session, even across file deletion. Deck names hash the *slide text*, so changed lyrics get a new name automatically. If a deck ever comes up empty or shows last week's words, that cache is why — quit and reopen ProPresenter.
- **`slide_index` reports the last deck ProPresenter showed**, even one whose file has been deleted. Never read it without checking which presentation it belongs to.
- **Timing improves with use and lives outside the repo** — `~/Library/Application Support/AutoLyrics/timing.json`. Deleting it costs you the learned hand-offs, not the product.
- **Don't hand-author `.pro` protobufs.** Hand-built cues parse to zero slides even when structurally identical to real ones. The exporter clones a verified PP-authored template; keep it that way.
- **Lyrics are matched on duration, not title.** A title-only lookup returns the wrong song with complete confidence — "Freedom" finds Wham. If a song matches nothing, its release length probably differs from the catalogue version (live cuts usually do).
- **Memory pressure:** Whisper + ProPresenter on a 16 GB machine will swap. Close what you don't need before long listening-path runs. The timeline paths load no model and are cheap by comparison.
