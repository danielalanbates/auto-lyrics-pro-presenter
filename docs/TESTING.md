# Testing and results

Everything here was measured on one Mac (8 GB, M1) with no sound played and no microphone opened. Re-run any of it
with the commands at the end. Numbers are copied from `results/` logs; nothing is rounded in our favour.

## 1. What was tested, and how it is scored

**Corpus.** [JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics): 20 English songs in 9 genres
with word-level timing (annotations MIT, audio Creative Commons; the audio is never redistributed, `tools/fetch_corpus.py`
re-downloads it). Each song's lyrics become a ProPresenter-shaped deck (sections and slides of a few lines).

**Replay.** The recording is fed through the real pipeline as if it were a live input, in 80 ms hops, with the same
6 s window the live app uses. Model output is cached so settings can be compared without re-running the model.

**Scoring (a "slide change").** For each change from slide A to slide B the target is the second-to-last word of A.
The change is **on time** if it happens no earlier than 0.2 s before that word starts and no later than 0.5 s after the
first word of B (the change must never come after the next slide's words have begun for more than half a second).
Otherwise it is **early**, **late**, **missed** (never happened) or **spurious** (a change that should not exist).
*Words on screen* is the share of sung words that were on the right slide while sung.

## 2. Headline results

| Condition | On time | Words on screen |
|---|---|---|
| Full studio mix, 20 songs | **339 / 460 = 73.7%** | 81.8% |
| ... 14 songs the model can place in hindsight (>= 95% of words within 1 s) | 268 / 323 = 83.0% | 90.5% |
| ... 6 dense mixes (hindsight < 95%) | 71 / 137 = 51.8% | 61.6% |
| Vocal stem only, 6 songs separated (Demucs) | 130 / 158 = 82.3% | 83.1% |
| ... same 6 songs as full mix | 124 / 158 = 78.5% | 79.8% |
| ... vocal stem, excluding the dense metal-rock song that fails even then | 128 / 136 = 94.1% | 96.7% |
| Through a real ProPresenter 22.1, vocal stem, 2 songs | 63 / 65 = 96.9% | 96-98% |

**100% was not reached, and is not reachable with this approach on loud full mixes.** Outcomes of the 460 changes:
early 6, late 46, missed 69, spurious 3. The dominant failure is *missed/late*: a passage the model barely hears
(ad-libs, fast rap, dense guitars, repeated hooks) leaves the tracker unsure, and it waits.

### Per song

Hindsight alignment = the same recorded frames aligned with knowledge of the whole song (an upper bound for any
online method). The live follower is what ships.

| Song | Genre | Hindsight alignment, words within 1 s | Live follower, full mix | Live follower, vocal stem | Words on screen (mix) |
|---|---|---|---|---|---|
| JASON MILLER - CROWD PLEASER | Hip-Hop | 100% | 44/44 | 44/44 | 99% |
| Lower Loveday - Is It Right | Indie | 98% | 12/12 | n/a | 100% |
| LUNABLIND - Vision Radio Edit | Pop | 99% | 25/26 | n/a | 96% |
| Explosive Ear Candy - Like The Sun | Pop | 100% | 23/24 | 23/24 | 98% |
| The.madpix.project - One Way Street | Electronic | 100% | 15/16 | n/a | 97% |
| Cortez - Feel Stripped | Pop | 100% | 19/21 | 19/21 | 96% |
| Quentin Hannappe - Keep On | Pop | 99% | 11/13 | n/a | 95% |
| Kinematic - Peyote | Rock | 100% | 5/6 | n/a | 98% |
| HILA - Give Me the Same | Pop | 100% | 23/28 | 25/28 | 96% |
| Wordsmith - The Statement | Hip-Hop | 99% | 12/15 | n/a | 97% |
| Tom Orlando - The One feat. Tina G | RNB | 98% | 29/37 | n/a | 89% |
| Color Out - Falling Star | Rock | 86% | 14/19 | 17/19 | 79% |
| Slingshot Miracle - Whistler | Blues | 93% | 11/15 | n/a | 86% |
| Rxbyn - Bad Side | RNB | 99% | 27/37 | n/a | 77% |
| Ridgway - Fire Inside | Reggae | 91% | 29/48 | n/a | 68% |
| Songwriterz - Back In Time | Pop | 92% | 13/24 | n/a | 74% |
| Moon I Mean - Wrong Concept | Reggae | 99% | 11/21 | n/a | 66% |
| The Rinn - Voices 2017 Version | Metal | 96% | 12/23 | n/a | 65% |
| Pure Mids - The Leader | Indie | 68% | 3/9 | n/a | 52% |
| Avercage - Embers | Rock | 68% | 1/22 | 2/22 | 10% |
| **All 20 songs** | | | **339/460 = 73.7%** | | |

### Why the gap between hindsight and live

Forced alignment of the *same* model output with hindsight places 91-100% of words within 1 s on 17 of 20 songs. So the
recogniser is good enough; a live system simply has no future. Every parameter sweep (advance threshold, time
pressure, skip-ahead, floors, activity gating; about 40 settings) lands at 72-74% on the full mixes, so further tuning
of this tracker is a dead end. What moves the number is a cleaner input: a vocal-only channel takes the six
separated songs from 78.5% to 82.3%, and to 94% when the song is intelligible at all. See [ROADMAP.md](ROADMAP.md).

## 3. Choice of acoustic model

Word-time error of each model's own CTC forced alignment against the annotated word onsets (smaller is better).

| Model | Songs | Median of per-song median error | Words within 0.3 s | within 1 s | CPU cost (x real time) | Verdict |
|---|---|---|---|---|---|---|
| **Parakeet-TDT-CTC 110M, int8** | 20 | **0.12 s** | **86%** | **92%** | 0.016 | **shipped** |
| FastConformer-CTC large, int8 | 20 | 0.07 s | 78% | 83% | 0.017 | collapses on hard songs (worst song median 43 s) |
| Streaming FastConformer 1040 ms, int8 | 20 | 0.40 s | 27% | 61% | 0.038 | too coarse for second-to-last-word timing |
| Parakeet-CTC 0.6B | 4 | 1.50 s | 53% | 54% | 0.059 | no better, 3.7x slower |

## 4. Gap learning (section hand-offs)

Question: can the system learn "the next section is not needed until N seconds after the last word", so that it holds
the slide instead of showing it early? Measured as *exposure* (how many seconds the next section's words were on
screen before being sung, over the 43 hand-offs with a true gap of 3 s or more, median).

| | Exposure (median) | On time (20 songs, mix) |
|---|---|---|
| Nothing learned (first time through a song) | 4.7 s | 73.7% |
| After one played-through pass (learned in hindsight) | 2.1 s | 72.8% |

Learning roughly halves the early exposure at a cost of 0.9 points of on-time accuracy (a held slide is occasionally
released late). Learning only happens after a song is played to its last slide in the written order. An earlier
design that estimated the gap *online* was wrong (it measured a 15 s instrumental as 2.2 s because belief creeps onto
the next slide) and was replaced. The dependable route is telling it: `autolyrics gaps set "Song" "Chorus 1" "Bridge 2" 2.0`.
Unit tests prove the gap is keyed by section names (the other direction is unaffected; reordering is safe).

## 5. Unplanned changes

The recording is cut at slide boundaries and rebuilt into a performance the deck does not describe; the deck stays as
written. Vocal stems, two songs (Cortez, a 22-slide pop song; Jason Miller, a 45-slide rap).

| Scenario | Cortez | Jason Miller |
|---|---|---|
| Skip: band jumps from verse 1 to the chorus (Jason's song opens with its chorus, so this scenario is a return to the top) | 10 / 14 | 43 / 50 |
| Repeat: chorus sung one extra time | 19 / 23 | 43 / 50 |
| Back: jump from near the end back to the first chorus | 16 / 23 | 41 / 50 |
| Vamp: last two slides repeated | 19 / 23 | 44 / 46 |
| **All 8 performances** | **235 / 279 = 84.2%**, 11 spurious | |

Honest reading: it **does** notice a repeat or a jump, but it takes about one line of singing of sustained evidence
to move, so the jump itself and the next one or two changes are usually late or missed; after that it is back on
track (words on screen 78-99%). Returning to the very top of the song after an ending was the weakest case (the
replayed opening was followed late). Lowering the jump thresholds (6 settings tried) moved nothing: 81-85% for all.
An operator's click in ProPresenter re-syncs it instantly and is never overridden.

## 6. End to end through ProPresenter 22.1 (no audio)

`tools/live_test.py` imports a deck, feeds the recording in software and reads back what ProPresenter reports after
every trigger. Demo mode, no sign-in.

| Song | Slides | Changes on time | Words on screen | Trigger to ProPresenter confirms (median / max) | Final slide matches |
|---|---|---|---|---|---|
| Cortez, vocal stem | 22 | 19 / 21 (2 late) | 96% | 179 ms / 271 ms | yes |
| Jason Miller, vocal stem | 45 | 44 / 44 | 98% | 222 ms / 365 ms | yes |

The deck's text imported identically in both runs, and the arrangement (sections and their order) is what the
follower used.

## 7. Not tested

- **A real room.** Everything above replays studio recordings through software. A live microphone in a room with a PA,
  reverb and a crowd has not been measured; expect it to be worse than the studio-mix figure unless a vocal-only
  feed is used. The microphone permission flow was never exercised.
- **The installed app's menu-bar item** starts, runs and holds its single instance but its icon could not be seen on the
  test machine (the menu bar was full); use `python -m autolyrics follow` if it does not show.
- Songs in other languages, choirs, call-and-response, spoken word.
- Long sessions (hours) and several songs back to back through the live microphone path.

## 8. Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -I -m unittest discover -s tests                                   # 35 tests, seconds
.venv/bin/python tools/fetch_corpus.py jamendo                                      # public corpus, local only
.venv/bin/python -c "from autolyrics import fetch; print(fetch.ensure())"           # the speech model; note its path
M="$HOME/Library/Application Support/AutoLyrics/models/parakeet110m"
.venv/bin/python tools/bench_models.py jamendo "$M"                                  # section 3 (more model dirs to compare)
.venv/bin/python tools/eval_follow.py jamendo "$M" --source mix --json results/final_mix.json        # sections 2 (per song)
.venv/bin/python tools/eval_follow.py jamendo "$M" --source mix --set follower.passes=2              # section 4
MODEL="$M" tools/run_splice.sh                                                      # section 5 (needs vocal stems: tools/separate.py)
.venv/bin/python tools/live_test.py jamendo "$M" Cortez --source vocals             # section 6, needs ProPresenter running
.venv/bin/python tools/make_report.py results jamendo                               # the per-song table
```

`tools/check_window.py DATA MODEL NAME[,NAME...] [mix|vocals]` produces the hindsight column. Before comparing settings,
`tools/sweep.py DATA MODEL "" "aligner.stay=0.5"` reuses cached model output, so a sweep takes seconds per song
instead of minutes.

Vocal stems come from `tools/separate.py` (Demucs); run it for any song you want to test as a vocal feed.
