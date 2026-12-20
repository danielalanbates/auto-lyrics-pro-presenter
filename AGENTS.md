# AGENTS.md: continuing this project (for AI agents, including Muse)

You can continue this project **remotely**: everything needed is in this repo and two fetch scripts. The only thing
that needs a Mac with ProPresenter is the end-to-end test (`tools/live_test.py`); everything else runs on any
machine with Python 3.12.

## Mission (from the owner)

Get ProPresenter to **auto-advance slides while following live music**, so the operator just listens.
Advance when the **second-to-last word** of a slide is sung. Delay the next slide by **song-section-specific**
amounts (for example "Bridge 2 is not needed until 2 s after the end of Chorus 1"), never by slide number, because
arrangements are re-ordered. Always assume natural song flow and respond to unplanned changes. Test on a variety
of songs, aim for 100%. Ship it as an extension ProPresenter can use (it cannot load plug-ins; see
docs/PROPRESENTER.md), documented well.

## Standing rules from the owner (follow them)

- **Never play sound** or touch the Mac's speakers. Everything here feeds recordings to the tracker in software.
  (`audio.FileSource`, `tools/live_test.py`.) Only input devices may be opened.
- ProPresenter runs in **demo mode, never signed in**. Do not sign in.
- Never close the owner's other apps, never leave duplicate instances of an app, no auto-restart loops, no scripts that
  repeatedly take over the Mac. The machine has **8 GB of RAM**: run one heavy job at a time.
- No emojis in the UI. Custom-drawn graphics only (`tools/make_icons.py`).
- No personal information in the repo; recordings of real services are never committed (`.gitignore`).
- GitHub: PRs for repo work; **do not use GitHub Actions compute** (the old auto-merge workflow was removed for that
  reason); releases are public, so mark anything not fully verified as a pre-release.
- Default licence stays PolyForm Noncommercial + the 10% commercial rider; refer to batesai.org / help@batesai.org.

## Repo map

| Path | What |
|---|---|
| `autolyrics/` | The product: `features`, `model`, `emitter` (acoustics); `text`, `song`, `aligner` (tracking); `follower`, `timing` (decisions); `engine`, `propresenter`, `audio` (I/O); `deck`; `fetch`; `__main__`, `app` |
| `tests/` | Pure-logic unit tests on synthetic audio and a fake ProPresenter. `cd` to the repo, then `python -m unittest discover -s tests`. Fast (seconds). |
| `tools/` | Evaluation (`eval_follow`, `sweep`, `trace`, `splice_test`, `check_window`, `bench_models`, `live_test`), data (`fetch_corpus`, `separate`), packaging (`build_app`, `make_icons`) |
| `docs/` | ARCHITECTURE, PROPRESENTER, TESTING (results), ROADMAP (including dead ends) |
| `archive/legacy-v2/` | The previous generation (Whisper, baked timelines, Spotify). Reference only. |

## Reproduce the numbers

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tools/fetch_corpus.py jamendo            # 20 English songs, annotations MIT, audio CC (local only)
.venv/bin/python -c "from autolyrics import fetch; print(fetch.ensure())"   # the speech model
# one-time per song: cache the acoustic frames (this is the slow part: about 0.3x real time)
.venv/bin/python tools/eval_follow.py jamendo "$HOME/Library/Application Support/AutoLyrics/models/parakeet110m" --source mix
.venv/bin/python tools/sweep.py jamendo <model dir> "" "aligner.stay=0.5"    # compare settings on cached frames
```

`--source vocals` needs stems: `tools/separate.py` (Demucs, slow and memory-heavy; one song at a time).

## Where the headroom is (read docs/ROADMAP.md for the long list)

1. The acoustics are fine; **causality is the limit**. `tools/check_window.py` shows offline forced alignment of the
   same online frames is 92-99% within 1 s on most songs, while the online tracker is far lower. Passages the model
   barely hears (ad-libs, rap, dense rock) strand the belief. The `stay`/`leak`/activity-gating changes closed part of
   the gap; a tempo-aware prior is the next step.
2. Every parameter sweep on the full mix plateaus near the same number. Further parameter tuning is not worthwhile;
   change what information the tracker uses, or feed it a vocal-only channel.

## Gotchas (each cost real time)

- macOS **BSD `sed -i` needs a backup-suffix argument** (`sed -i '' ...`); `sed -i 's/a/b/' file` treats the file as a
  script. Edit with Python instead.
- ProPresenter caches a deck's parse **by name** for a session: a deck whose content *or arrangement* changed needs a new
  name (`deck.deck_name` hashes both).
- `/v1/presentation/slide_index` can still show the previous slide for about 1 s after a trigger; the runner ignores
  read-backs for 2 s after its own trigger.
- ProPresenter's library lists an imported deck as `"<name> - [ <Arrangement> ]"`; match with `startswith`.
- A library entry can appear with an empty uuid while it is still importing: wait until `GET /v1/presentation/{uuid}` works.
- Parallel evaluation: each worker is light (about 20 MB) but the model runs are not; never run model inference
  in parallel on an 8 GB machine.
- `eval_follow` caches model output under `cache/<model>-w6.0-m0.4-h0.32/`; changing window/margin/hop needs a rebuild.

## How the owner wants results reported

Brutally honest, condensed, tables and bullets. State failures in one line with the evidence. Never claim "done" without a
verification you ran.
