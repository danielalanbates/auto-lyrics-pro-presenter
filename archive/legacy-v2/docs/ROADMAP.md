# Roadmap — the hundred-song bar

**The goal (Daniel, 2026-08-25):** ProPresenter advances itself while music
plays out of the Mac's speakers; the operator only watches. Slides change at
the second-to-last word of the outgoing slide. A hundred songs in a row,
out loud, into a real ProPresenter, with no failures — including songs where
the deck holds the *studio* lyrics and a *live band's* recording plays. Then
publish, documented.

## Where it stands (2026-08-25, evening)

| piece | state |
|---|---|
| Baked timeline (file on this Mac) | done; cue plan scores STRICT on 68/68 corpus decks offline; 478 slides / 0 late out loud (README) |
| The hundred-case pool | built: 68 straight, 8 repeat, 8 skip, 7 vamp, 6 covers, 3 church band (`tests.pool`) |
| The harness | `tests.live_hundred` runs live, dry (cached transcriptions) or `--check-pp`; scoring rule unit-tested (15/15) |
| Harmony route (file cases) | out loud: Iris 46/46; after the fixes below, all four smoke-2 captures pass offline (`capture_replay --follow`): Indescribable 44/44, Stay Awhile 23/24 (recovery 3.0 s), Volcano 36/38 (recovery 3.5 s). Full 91-case run started 14:30 |
| Word route (covers, band) | out loud: Great Things 28/33 (first anchor 27 s after singing started); covers are heard from their captures (see 7); hearing experiments queued (base.en/distil × unprimed/vocabulary) |
| Publish | LICENSE (PolyForm-NC + revenue addendum), NOTICE, CI; push blocked on `gh auth login` |

Update this table from `python -m tests.live_hundred --resume` output
(`report()` prints STRICT / RECOVERY counts per kind).

## What was learned today, in the order it was found

1. The harness's own scoring rule had to be made true before anything else
   (four miscounted expectations, the recovery scan starting at the change
   instead of at the line that reveals it, a pool constant that shut out every
   five-slide deck).
2. **Early is a failure too.** 24 of the first 29 wrong lines were the next
   slide already up when the outgoing line was sung. `Cue.earliest` is the
   floor; the scheduler honours it.
3. **Whisper is ~0.5 s early against LRCLIB.** Constant, across songs, on
   first-of-line words. `WORD_ONSET_BIAS_S` folds it in.
4. The word route on clean file audio still misses one to three lines a song
   (its ±1 s noise against ~1.4 s windows). So the 91 file-based cases run on
   harmony; the word route is for the nine performances no recording matches.
5. Out loud, harmony readings vanish for tens of seconds through sparse
   verses at 30 %. The position now coasts; the captures from the next run
   (`--save-capture`, `tests.capture_replay`) will show why the readings drop.
6. **Two harness bugs the first smoke exposed** (smoke 1, 2026-08-25 13:21,
   `workspace/hundred-smoke.jsonl`, 0/6 STRICT): the band deck built by
   `pool._deck_from_pro` gave every chorus copy one stamp and re-sorted the
   church's arrangement (Great Things 18/33; via `deck_timing.align_deck`
   33/33 offline), and `drive_live` handed spliced cases the *performance*
   as their harmony reference, so the tracker reported performance time and
   ran a slide ahead after every repeat or hold (Indescribable 29/44, Stay
   Awhile 17/24). Both fixed before smoke 2. The cover (WYSIA 7/55) was the
   word route failing to anchor at all through the double room — the
   provisional onset clock, seeded 76 s late by a quiet intro, was never
   replaced; provisional fires are now gated off and the open question is
   hearing (see below).

7. **Cover material cannot be re-recorded.** The six cover cases' live cuts
   exist only as microphone captures made through this room at 30 %; played
   out loud and captured again, the first room's noise floor sits at the
   music's level and Whisper hears loops of nothing (WYSIA 2/55 out loud vs
   54/55 on the capture). So a cover case is *heard from its capture* in step
   with the playhead (`live_hundred.CaptureFeed`, rows say `mic:
   capture-replay`) while the audio still plays out loud; the band cases —
   the church's own line mix — are heard from the room like everything else.
8. **Priming with the lyric sheet makes Whisper echo it.** Through the room,
   base.en primed with the lines transcribed "He has done great things" four
   times where it was sung once. The prompt is now the song's vocabulary as a
   word list (`AUTOLYRICS_PROMPT_STYLE=words`), with the decoder's repetition
   penalty and no-repeat n-gram exposed for measurement.

9. **Nothing else may run during a live run — not even numpy.** Full run 1
   was started while offline chromagram replays ran alongside it; Iris came
   back 33/46 with 29 % of harmony readings over the bar, against 46/46 and
   76 % an hour earlier on identical code. Multi-core numpy starves
   CoreAudio's capture thread the way Whisper does. The run was stopped
   (`workspace/hundred-run1-contaminated.jsonl`) and restarted later with
   the machine idle.
10. **A words-on-screen corrective loses to the estimator** (three variants
    measured on the cached covers and band, `listen_driver.WORDS_ON_SCREEN`).
    The deck is meant to run ahead of the words, so a window's words are a
    poor witness against the slide on screen; on a deck whose chorus sits on
    eight slides the copy to relocate to is a coin toss. Kept behind a flag.
    What remains for repeats a band adds is the estimator itself (the
    particle cloud does better on Glory Honor Power, 48/60 vs 36/60, worse on
    Freedom) and, above all, hearing.

## Open problems, most valuable first

- **Covers at 100 %.** Three of the six cover cases are the real thing
  (Freedom, Glory Honor Power, Who You Say I Am: deck ≠ live cut); the other
  three resolved to the same release as their deck and are easier than they
  look — `pool.gather_covers` should flag `same_release`. The lever is
  hearing density: lyric priming (`LyricEngine.prime`) is in, unmeasured;
  next are `hotwords`, a shorter hop with `base.en`, and vocal isolation.
- **Harmony reading gaps.** Measure with saved captures; candidates are the
  z bar (4.0), the belief decay, and a flat landscape on repetitive
  progressions. A recording never changes tempo, so long coasting is safe
  for file cases and wrong for a band.
- **ProPresenter's transition tail.** Median 0.12 s, worst 0.55 s in one
  song. The tail is ProPresenter's; the lead must cover it.
- **The particle estimator's skip** (`tests.test_particle_position`): one
  crossing per step, hold/release probabilities not exponentiated, skip
  landing ahead of the band. Not on the live path until fixed.
- **Band decks in the church's order.** `pool._deck_from_pro` re-sorts the
  church's slides into studio order; `src/deck_timing.py` keeps the church's
  order and is the right tool, but the harness does not use it yet.
- **Truth resolution.** STRICT judges at ±0.1 s of stamps that are
  themselves ±0.3 s (LRCLIB) or machine-aligned (band). A pass proves the
  slide was there by the stamp's clock, not finer.

## Pathways not taken (yet), and why

- *Drive the straight cases with the baked timeline inside the run.* It
  would pass — the plan scores STRICT offline — but it does not listen, and
  the goal is following the room. Kept as the operator's path for files.
- *Play covers through Apple Music.* The playlist is gone (no sign-in);
  covers replay their own microphone captures from disk at a stated RMS
  (`PLAY_RMS`, calibrated so 30 % lands where the original did).
- *Vosk streaming ASR.* Two words in 120 s of singing. Dead end.
- *Whisper fingerprints.* Match only the capture they came from.

## Dead ends, measured (do not re-try without new evidence)

See the README's "Reading position out of the sound" and "When the band
changes the plan": bounding the incumbent's lead, penalising jump distance,
bin-interpolated chroma tuning, distinctiveness on every reading, the
threshold rewind rule.
