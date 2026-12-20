<p align="center"><img src="docs/icon.png" width="96" alt="AutoLyrics"></p>

# AutoLyrics for ProPresenter

**ProPresenter that follows the band.** AutoLyrics listens to the music and advances your lyric slides as the
second-to-last word of each slide is sung. The operator listens and watches; nothing needs clicking.

> **Status: v3.0.0 pre-release.** It works end to end against a real ProPresenter 22 and is measured on 20 songs
> in 9 genres, but it is **not 100% accurate**, and it has not yet been tested in a real room. The honest numbers
> are below and in [docs/TESTING.md](docs/TESTING.md). Treat it as an assistant with a manual override, not an
> autopilot, until it has had a Sunday of use.

## What it does

| | |
|---|---|
| **Follows the singing** | A small speech model (NVIDIA Parakeet 110M, CPU only, about 1/60 of real time) hears the song; a probabilistic tracker works out *where in your lyrics* the band is. |
| **Advances at the second-to-last word** | The next slide goes up as soon as the second-to-last word of the current one has been sung. |
| **Section-aware delays** | A section hand-off can wait: "Bridge 2 is not needed until 2 s after Chorus 1 ends". Gaps are keyed by **section name** (the ProPresenter group), never slide number, so re-ordering the arrangement is safe. They can be set by hand or learned from a played-through song. |
| **Transition lead** | "Change Early By" fires each change early to cover a slide transition. |
| **Copes with unplanned changes** | A repeated chorus, a skipped verse or a return to the bridge is followed after about a line of evidence. An operator's own click is always accepted and never undone. |
| **Never makes a sound** | It only opens *input* devices. Tests run recordings through software; no speaker is ever used. |
| **Private** | Everything runs on the Mac. The only downloads are the 131 MB speech model (once) and nothing else; ProPresenter is reached on `127.0.0.1`. |

### About the word "extension"

ProPresenter has **no plug-in interface for third-party code** (verified in 22.1; see
[docs/PROPRESENTER.md](docs/PROPRESENTER.md)). AutoLyrics is therefore a companion: a menu-bar app and command
line that drive ProPresenter through its official network API, the same way Renewed Vision's own Stream Deck
plug-in does. It works in **demo mode without signing in**.

## How accurate is it

Measured on 20 English songs from the public JamendoLyrics corpus (pop, rock, electronic, hip-hop, indie, reggae,
blues, metal, R&B), replayed through the whole pipeline in software. A slide change counts as *on time* when it
lands between 0.2 s before the second-to-last word starts and 0.5 s after the next slide's first word.

| Condition | Slide changes on time | Sung words on the right slide |
|---|---|---|
| Full studio mix, all 20 songs | **339 / 460 = 73.7%** | 81.8% |
| ... the 14 songs whose words the model can place (hindsight alignment >= 95% within 1 s) | 268 / 323 = 83.0% | 90.5% |
| ... the 6 dense mixes (hindsight < 95%) | 71 / 137 = 51.8% | 61.6% |
| Vocal stem only, the 6 songs separated so far | 130 / 158 = 82.3% | 83.1% |
| ... same 6 songs as full mix | 124 / 158 = 78.5% | 79.8% |
| ... vocal stem without the one dense metal-rock song that fails even then | 128 / 136 = 94.1% | 96.7% |
| Songs with every change on time and none spurious | 2 of 20 (mix), 1 of 6 (stem) | |

What fails, plainly: dense rock, metal and fast rap where the singer is buried or the words cannot be heard
(one metal-rock song scores 1/22 even from a separated vocal). The recogniser is not the limit: aligning the same
audio *with hindsight* places 17 of 20 songs' words within 1 s at 91-100%. The limit is that a live system has no
future to look at. A **vocal-only channel from the soundboard** is the recommended input and the cheapest way to
close most of the gap. Per-song results, unplanned-change tests and the live ProPresenter test are in
[docs/TESTING.md](docs/TESTING.md); the plan for closing the rest is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Install (macOS, Apple Silicon or Intel)

```bash
brew install python@3.12                     # if you do not have Python 3.11+
git clone https://github.com/danielalanbates/auto-lyrics-pro-presenter.git
cd auto-lyrics-pro-presenter
python3 tools/build_app.py --install         # private venv + /Applications/AutoLyrics.app
```

In ProPresenter turn on **Settings > Network > Enable Network**. Open AutoLyrics, pick the **Input**, press
**Start Listening**. Full steps, settings and troubleshooting: [INSTRUCTIONS.md](INSTRUCTIONS.md).

Command line, no app needed:

```bash
python -m autolyrics status
python -m autolyrics follow --device 2 --lead 0.3 --learn-gaps
python -m autolyrics follow --file rehearsal.wav          # silent rehearsal against the live ProPresenter
python -m autolyrics gaps set "Song" "Chorus 1" "Bridge 2" 2.0
python -m autolyrics deck lyrics.txt --import             # lyric sheet -> ProPresenter deck
```

## How it works, in one paragraph

Audio goes through a 6 s sliding window to the speech model, which gives a probability for every sub-word token
every 80 ms. A hidden-Markov tracker over the *tokens of your slides* turns that into "the band is probably at this
word". Time pressure, skip-ahead over unheard words, and gating by whether anything is being sung keep it from
stalling behind a singer or drifting through an instrumental. A small decision layer moves the slide on at the
second-to-last word, holds it for a known section gap, follows jumps once the evidence is sustained, and re-syncs
whenever the operator clicks. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository

| Path | |
|---|---|
| `autolyrics/` | the product |
| `tests/` | 35 unit tests on synthetic audio and a stand-in ProPresenter (`python -m unittest discover -s tests`) |
| `tools/` | evaluation, corpus and model fetchers, app builder, icon generator |
| `docs/` | architecture, ProPresenter notes, test results, roadmap and dead ends |
| `AGENTS.md` | for AI agents continuing the work remotely |
| `archive/legacy-v2/` | the previous generation (Whisper, baked timelines, Spotify), unmaintained |

## Licence

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. PolyForm Noncommercial License 1.0.0 plus the BatesAI
Commercial Use Addendum (10% of revenue); see [LICENSE](LICENSE). Third-party notices, including the CC-BY-4.0
attribution for NVIDIA Parakeet, are in [NOTICE](NOTICE). More at [batesai.org](https://batesai.org), questions to
help@batesai.org. ProPresenter is a product of Renewed Vision, LLC, which is not affiliated with this project.
