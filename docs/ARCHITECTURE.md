# How AutoLyrics works

```
audio in ──> Emitter ──> Aligner (HMM over the song's tokens) ──> Follower (decisions) ──> ProPresenter API
 (input        re-runs      "which token of the lyrics                "which slide should        trigger +
  device or    the speech   is being sung right now?"                 be on screen?"             read-back
  a file)      model on a   one belief, updated every 80 ms           advance / jump / hold
               6 s window                                                  ^
                                                                           |
                                     operator clicks, song changes <── poll slide_index every 0.5 s
```

Nothing in this pipeline can produce sound: the only audio objects are input streams, and test recordings are
decoded to memory and fed through a software "microphone" (`audio.FileSource`).

## 1. Acoustics (`features.py`, `model.py`, `emitter.py`)

- Model: NVIDIA **Parakeet-TDT-CTC-110M**, CTC head, int8 ONNX (131 MB), 80 ms output frames, 1024 sub-word
  pieces plus blank. Chosen from a benchmark of five candidates (see TESTING.md): the best on hard songs, and about
  1/60 of real time on CPU.
- Features are NeMo's log-mel (16 kHz, 80 Slaney mels, 25 ms window, 10 ms hop, pre-emphasis 0.97) implemented
  in numpy so the app needs no audio library beyond `numpy`.
- `Vocabulary.fold` merges upper/lower-case pieces and folds punctuation into blank, so a punctuating model
  behaves like a plain lower-case one.
- The **Emitter** re-runs the model on the newest 6 s every 0.32 s. Frames older than 0.4 s are *final* (handed out
  once and committed); the newest are *provisional* (recomputed next hop; the follower only peeks at them).
  Whole-window models see context on both sides, which is why they beat the streaming models tried.

## 2. Tracking (`song.py`, `text.py`, `aligner.py`)

The song is flattened into model tokens (`text.words` lower-cases, drops `[Chorus]` / `(x2)`, spells numbers,
keeps apostrophes; `text.tokenize` picks the fewest-pieces segmentation). The **Aligner** is an HMM over the
CTC topology of that token sequence (blank, token, blank, token, ...), run as an online forward filter: after each
80 ms frame it holds P(state), from which `reached_distribution()` gives P(the latest token reached is k).

What makes it work on real music rather than clean speech:

| Mechanism | Why it exists |
|---|---|
| Emission floor `max(p, floor)`, with `floor = floor_min + floor_gain * (1 - P(blank))`, capped | A word the model mis-hears must not zero the belief. The floor is generous only where something non-blank is happening, so silence cannot drag the belief forward. |
| `filler` bonus on blanks at slide starts | Non-lyric sound (an ad-lib, "oh", a drum fill) between slides is absorbed. |
| `stay < 1` (time pressure) | Waiting for a word nobody can hear must not be free, or the belief parks behind the singer. |
| `leak` (skip ahead up to `leak_span` tokens) | Lets the belief bridge an unheard phrase instead of paying the floor per token. |
| Both gated by a smoothed activity signal (`act`) | Time pressure and skipping only run while something is being sung, otherwise an instrumental break walks the belief into the next verse. |
| Tiny jump probabilities to line / slide / section starts | A skipped verse or a repeated chorus is reachable, but only on sustained evidence. |

`seed(lo, hi)` is used when an operator clicks a slide: the belief is reset to "somewhere inside that slide".

## 3. Decisions (`follower.py`)

The rule asked for: **move on as soon as the second-to-last word of the slide has been sung.**

- *Advance*: when P(latest token reached is between the end of the second-to-last word and the end of the next
  slide) is at least `advance` (0.5). `lead_s` moves the trigger earlier by that many seconds (converted to tokens
  with the singing rate learned from the belief) to hide ProPresenter's transition time.
- *Jump* (an unplanned change: skipped verse, repeated chorus, back to the bridge): when some other slide holds at
  least `jump` (0.85) of the belief for `jump_hold` (3) hops in a row; backwards needs `back_hold` (5). The slide
  just *left* only counts if the belief has **restarted** in its first half, because belief resting on the
  end of the slide we just left is normal (we change early on purpose).
- *Hold* (section-specific delay): if a hand-off between two *different sections* has a known gap of at least
  `min_gap_s` (1.5 s), the next slide is held back and shown at `end of last word + gap - delay_lead_s - lead_s`,
  or immediately if the next section's words are heard sooner. Gaps live in `timing.GapModel`, keyed by
  song + from-section + to-section (never a slide number), persisted in
  `~/Library/Application Support/AutoLyrics/gaps.json`. A gap the operator **told** (`GapModel.set`, CLI
  `autolyrics gaps set`) always wins. Otherwise it is **learned in hindsight**: the Follower keeps the model output
  of the whole performance and, when the song has been followed to its last slide without leaving the written
  order, `Follower.learn()` force-aligns all of it (`offline.py`, a CTC Viterbi, the same method that places words
  within 1 s on 17 of 20 songs) and records last word of one section to first word of the next. The median of the
  last 8 observations is used. Online belief is *not* used for this: it creeps onto the next slide during long
  instrumentals (a 15 s gap was observed as 2 s), which is why learning waits for the end of the song.
- *Resync*: an operator's click calls `Follower.seed(slide)`.

## 4. Session, runner and ProPresenter (`engine.py`, `propresenter.py`)

- `Session` feeds audio blocks to the Emitter, hands frames to the Follower and sends each decision as
  `GET /v1/presentation/{uuid}/{index}/trigger`.
- `Runner` runs a session for whatever ProPresenter has on screen: it polls `slide_index`; a different
  presentation means a new session; a slide we did not send (after a 2 s settle window) means the operator took
  over, so the session re-seeds and **never fights the operator**.
- `ProPresenter.song()` builds the slide list in arrangement order with section names from the group names.

## 5. Front ends

`__main__.py` (command line) and `app.py` (menu bar, `rumps`). The app is packaged by `tools/build_app.py`
into `/Applications/AutoLyrics.app` (menu-bar only, ad-hoc signed, not notarized), running from a virtualenv in
`~/Library/Application Support/AutoLyrics/venv`.

## Design decisions worth knowing

- **Whole-window re-run instead of a streaming model.** The two streaming FastConformer variants tried were
  far less accurate (median 0.40 s word error, 27% within 0.3 s, collapsing on hard songs).
- **A probabilistic belief instead of a "last matched word" pointer.** It degrades gracefully, gives a
  confidence for free, and makes repeats and skips ordinary hypotheses rather than special cases.
- **The recogniser is not the bottleneck; causality is.** Forced alignment of the *same* online frames with
  hindsight gets 92-99% of words within 1 s on most test songs. What an online system lacks is the future, which is
  why the work in the tracker (skip-ahead, time pressure, gating) targets passages the model barely hears.
- **No lyrics, audio or timing leaves the machine.** The only network access is the one-time model download
  and the ProPresenter API on localhost.
