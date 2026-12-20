# Roadmap and alternate pathways

Ordered by expected value. Each item says what was learned so a future person (or AI) does not repeat it.

## 1. Feed it a vocal-only channel (biggest, cheapest win)

Separating the vocal from a full mix with Demucs improved alignment on the hardest song from 56% to 88% of words
within 1 s. A worship console can send a **vocal bus** to a spare USB input for free. AutoLyrics should be pointed
at that. Everything in TESTING.md is reported for the full mix *and* the vocal-only condition. A live Demucs inside
the app was rejected: about 2 minutes per song-length under load on an 8 GB M1, and 1+ GB of memory.

## 2. Room validation

All numbers so far come from studio recordings played through software. Still to do, on a real stage: a
measured run with a PA, room reverb and a vocal bus, and a recording of the operator's corrections.
A software room simulation (reverb + noise at several signal-to-noise ratios) is the missing middle step.

## 3. Better information in unheard passages

- A **tempo prior** that coasts the belief through a passage the model does not hear, bounded by the learned
  singing rate. Time pressure (`stay`) and skip-ahead (`leak`) were the cheap version and moved full-mix accuracy
  from 57% to about 73%; a rate-aware version should do better in rap and fast rock.
- **Word-level ensembling** of two acoustic models, and the larger `parakeet-ctc-0.6b` (tested offline: no better on
  the hard songs, 3.7x slower, so not adopted; the 1.1B was not tried).
- `MMS_FA` was not tried: CC-BY-NC, which conflicts with this project's licence.

## 4. Product

- Read the transition time from the deck instead of asking for `--lead`.
- A settings window (gaps per section, lead, input meter) instead of menu items.
- Per-venue "vamp" handling: repeat the last slide while the band vamps instead of re-advancing.
- Notarized, signed builds (needs an Apple developer account: not available).

## Dead ends (do not repeat)

| Tried | Result |
|---|---|
| Whisper windowed transcription + fuzzy slide matching (legacy v2) | Slow, and wrong in the middle of a line; archived in `archive/legacy-v2/` |
| NeMo FastConformer-CTC large | Median 0.07 s on easy songs but collapses on hard ones (43 s error on one) |
| Streaming FastConformer 480 ms / 1040 ms | Median 0.40 s, 27% within 0.3 s; collapses on hard songs |
| Larger jump probabilities (>= 1e-3) between slides | Much worse (10-20%): every repeated phrase attracts belief |
| Local re-normalisation of the advance rule around the current slide | No gain |
| Raising/lowering `viterbi`, `temperature`, `filler` | Within noise |
| Running Demucs in the live path | Too slow and too large for an 8 GB machine |
