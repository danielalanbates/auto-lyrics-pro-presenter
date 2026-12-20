# Testing — every test, and what it proves

Rule of the house: **nothing timing-related runs while another Whisper is
alive.** `pgrep -fl 'src\.|tests\.'` must be empty and
`launchctl print gui/$(id -u)/org.batesai.autolyrics.routine` must say "Could
not find service" before any out-loud run. The speaker cap is 30 %
(`tests/harness.py MAX_OUTPUT_VOLUME`) and is pinned by the harness.

## Pure logic — instant, CI runs these

| command | proves |
|---|---|
| `python -m tests.test_section_timing` | cue arithmetic, per-section leads, persistence, 400 synthetic decks' invariants |
| `python -m tests.test_timeline_deck` | the baked path's report: what "late" means |
| `python -m tests.test_acoustic_position` | the word-route estimator's policy (anchoring, repeats, jumps) |
| `python -m tests.test_acoustic_chroma` | the harmony tracker (transposition, repeats, silence); the follower end to end with recordings present |
| `python -m tests.test_live_hundred` | the hundred-song harness: STRICT scoring, the pool mix, resume/streak bookkeeping |
| `python -m tests.test_particle_position` | the particle estimator — **known failing on the skip case** |

## Offline replays — seconds, from caches

| command | proves |
|---|---|
| `python -m tests.bench_estimators` | both word estimators over every cached cover and splice, one table |
| `python -m tests.cover_replay --all-mic [--prime]` | studio lyrics on the deck, the live cut in the room; `--prime` primes Whisper with the deck |
| `python -m tests.listen_replay --songs 14` | the word route over library songs |
| `python -m tests.live_flow` / `tests.chroma_flow` | recovery from a spliced repeat/skip/vamp, word route vs harmony |
| `python -m tests.live_hundred --dry-run [--transcribe]` | every pool case through a fake ProPresenter from cached transcriptions |
| `python -m tests.capture_replay --rows workspace/hundred.jsonl` | a saved microphone capture back through the harmony tracker |

## Out loud — real speakers, microphone, ProPresenter

| command | proves |
|---|---|
| `python -m tests.live_hundred --check-pp` | ProPresenter reachable, a deck indexes, read-back answers |
| `python -m tests.live_hundred --chroma --save-capture` | **the hundred**, STRICT; `--resume` continues, `--only` / `--kinds` narrow |
| `python -m tests.timeline_playback --songs 8` | the baked path out loud |
| `python -m tests.standalone_deck --song X` | the deck advances with nothing of ours running |
| `python -m tests.live_listen --songs 4 --confirm` | the listening path, older harness |

Screenshots: `tests/shot_verify.py` captures ProPresenter by window id
(`capture(path, window_id())`); during the smoke of 2026-08-25 the live
output matched the API read-back slide for slide (`workspace/shots/smoke/`).

## The pass rule

A case passes on **STRICT** — every scored line's slide on the screen at its
first word, and the next slide never up before the outgoing line began — or,
when the performance contains an unplanned change (repeat / skip / vamp), on
**RECOVERY**: lines inside eight seconds of the change becoming audible are
exempt and the screen must come right within them. The first line of a
section the band goes back to is judged at the instant they went, before
anyone can hear that they did; no follower can be right there, so STRICT
alone would fail every repeat by construction. Both counts are printed;
`status` and the exit code follow the rule.

Cover cases are heard from their own microphone capture in step with the
playhead (`mic: capture-replay` in the row) because the captures were made
through this room at 30 % and cannot be re-recorded without burying the
music in the first room's noise; band and file cases are heard from the
room (`mic: room`).

## Reading a row of `workspace/hundred*.jsonl`

`status` pass/fail/error; `right/scored` lines; `wrong[]` the first eight
misses with what was wanted and shown; `median_lead` how early slides went
up before their first word; `median_delay` how long after the outgoing
second-to-last word (the goal wants this small, positive); `pp_delay_*`
ProPresenter's trigger→visible time; `position_error_*` estimate vs playhead;
`chroma_readings/chroma_rejected` how much the room gave the tracker;
`capture` the saved microphone audio.
