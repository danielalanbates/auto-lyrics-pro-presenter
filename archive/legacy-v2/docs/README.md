# AutoLyrics — for whoever continues this

This folder is the hand-over: how the thing is built, what has been measured,
what has not, and where to pick up. The top-level [README](../README.md) is
the product's story and its numbers; [INSTRUCTIONS](../INSTRUCTIONS.md) is the
Sunday-morning sheet. Read those first, then this.

- [ROADMAP.md](ROADMAP.md) — the goal, where the work stands, the open
  problems, the pathways tried and the ones not yet tried.
- [TESTING.md](TESTING.md) — every test, what it proves, what it cannot.

## The shape of it

```
src/
  autolyrics.py         CLI: play a file, bake its timing into the .pro deck
  timeline_deck.py      the BAKED path: ProPresenter's own Timeline runs the cues
  timeline_driver.py    build_cues() — the one cue arithmetic every path uses
  section_timing.py     TimingModel — the per-section-transition lead that learns
  follow_listen.py      the LISTENING path: microphone → position → cues
  listen_driver.py      CueScheduler — walks cues against an estimated position
  acoustic_position.py  position from transcribed words (AcousticPosition)
  particle_position.py  position as a cloud of hypotheses (ParticlePosition)
  acoustic_chroma.py    position from harmony against a reference recording
  lyric_engine.py       faster-whisper, word timestamps, lyric priming
  lyrics_source.py      LRCLIB fetch, LRC parsing, slides, sections
  local_playback.py     LocalPlayer — plays audio on the DAC clock
  propresenter_bridge.py  the network API: trigger, read back, timeline
  pro_export.py / pro_reader.py   write and read native .pro decks
  deck_timing.py        align LRCLIB stamps onto a church's own .pro deck
  menubar_app.py        the AutoLyrics.app menu bar (rumps)
tests/
  live_hundred.py       THE proving run: 100 cases out loud, scored STRICT
  pool.py               which hundred — deterministic under a seed
  test_*.py             pure-logic suites (CI runs these)
  *_replay.py, *_flow.py  offline replays over cached transcriptions
  capture_replay.py     replay a saved microphone capture through the tracker
workspace/              gitignored: pools, rows, caches, captures, screenshots
private/                gitignored: anything personal (church library symlink)
```

## How a slide gets on the screen

1. **Lyrics.** `lyrics_source.fetch` asks LRCLIB by *duration* (never title)
   for synced lyrics; `to_slides` groups lines into slides and labels
   sections by repetition.
2. **Cues.** `timeline_driver.build_cues` turns slides into cue times: slide
   i fires at the **second-to-last word** of slide i−1's final line, pulled
   earlier by a per-section lead the `TimingModel` learns, never before the
   outgoing line has begun (`Cue.earliest`), never a sub-1.2 s flash, never
   under `MIN_LEAD` before its own first word.
3. **A position.** Baked path: ProPresenter's Timeline is the clock. Listening
   path: `follow_listen.ListenFollower` gets a position from harmony
   (`ChromaTracker`, when the performance *is* a recording we have) or from
   words (`make_estimator`: `AcousticPosition` or `ParticlePosition` by
   `AUTOLYRICS_ESTIMATOR`), and `CueScheduler.tick` fires cues against it.
4. **The screen.** `propresenter_bridge.go_to_slide`, then read-back
   (`live_slide`) dates what the room actually saw.

## Where the evidence lives

Everything measured is under `workspace/` (gitignored — copyrighted audio,
church material). The numbers quoted in the README come from:

- `workspace/hundred-pool.json` — the hundred cases, and `workspace/hundred*.jsonl`
  — one row per case per run (`tests.live_hundred`). The smoke and full runs
  of 2026-08-25 are `hundred-smoke.jsonl` and `hundred.jsonl`.
- `workspace/captures/` — what the microphone heard, per case (`--save-capture`).
- `workspace/cover-words/`, `workspace/flow-words/` — transcription caches;
  a policy question replays in seconds against them.
- `workspace/church-set/` — the church band's own set, with machine-aligned
  truth (`tests.church_set`) and `.audit.txt` files a person can check.

## The rules that cost the most to learn

They are all in the README's "Hard-won lessons" and in code comments beside
the constants they produced. The ones that matter most for continuing:

- Score **per line, two-sided**: a slide is right only if it is on the
  screen at the line's first word and was not put up before the outgoing
  line began. One-sided "up before its word" numbers flatter early firing.
- faster-whisper dates a sung word ~0.5 s before the LRCLIB stamp of the
  same word (`WORD_ONSET_BIAS_S`). Everything downstream is on the LRCLIB
  clock, because the cues are.
- A quiet harmony is not a lost one: coast (`STALE_CHROMA_S`).
- Never raise the 30 % speaker cap; never run a timing test with another
  Whisper alive (`pgrep -fl 'src\.|tests\.'` first).
