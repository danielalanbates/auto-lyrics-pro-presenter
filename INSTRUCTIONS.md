# AutoLyrics: operator instructions

For the person running slides on a Sunday. Technical background is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## One-time setup (about 5 minutes, needs internet once)

1. Install Python 3.12 if the Mac does not have it: `brew install python@3.12`.
2. In ProPresenter: **Settings > Network > Enable Network**. Leave the port alone; AutoLyrics finds it. Demo mode is
   fine; you do not need to sign in.
3. In a Terminal, from this folder: `python3 tools/build_app.py --install`. This creates a private Python
   environment under `~/Library/Application Support/AutoLyrics`, installs `AutoLyrics.app` into Applications, and
   archives any older version.
4. Open **AutoLyrics** from Applications. A small waveform-in-a-slide icon appears in the menu bar (there is no Dock icon).
5. Click the icon > **Input** and choose where the sound comes from (see "What to plug in"). The first Start
   downloads the 131 MB speech model once and asks macOS for microphone access.

## What to plug in

| Source | Accuracy | Notes |
|---|---|---|
| **A vocal-only bus from the soundboard** into a USB input | Best | Worship-leader and backing-vocal mics only, no band. Recommended. |
| The full mix from the board | Good on clear songs, weaker on dense rock and fast rap | See [docs/TESTING.md](docs/TESTING.md) for the measured difference |
| A room microphone | Not yet measured | Room tests are on the roadmap |

AutoLyrics only ever **listens**. It has no output stream and cannot make sound.

## Running a service

1. Put the song's presentation live in ProPresenter (click its first slide, or any slide).
2. Menu bar icon > **Start Listening**. The first line of the menu shows `Listening: <song> - slide 3 of 12`.
3. Do nothing. Slides advance as the second-to-last word of each slide is sung.
4. Next song: just take it live in ProPresenter. AutoLyrics switches by itself.
5. Click a slide yourself at any time. AutoLyrics takes your click as the truth, adopts it, and carries on from there.
   It never undoes an operator's click.
6. **Stop Listening** when the service ends (or just quit).

## Settings (menu bar icon)

| Item | What it does |
|---|---|
| Input | Which input device to listen to. |
| Change Early By | Makes every slide change this much earlier. Set it to your slide transition's length so the new words are fully on screen when they are sung. Default Off. |
| Learn Section Gaps | Remembers, per song, how long the band waits between sections (for example the quiet 2 seconds between Chorus 1 and Bridge 2) and holds the next slide until it is needed. Learned when a song is played through to its last slide in the written order (it is worked out afterwards, with hindsight), and used from the next time. Keyed by section name, so reordering the arrangement does not break it. |
| Follow a Recording (Silent)... | Rehearse: runs a recording through AutoLyrics against the live ProPresenter without any sound. |
| Open Log | Shows `~/Library/Logs/AutoLyrics/autolyrics.log`. |

## When the band does something unplanned

- **Repeats the chorus, skips a verse, goes back to the bridge:** AutoLyrics follows once it has heard about
  one line of the new place (about 1 to 3 seconds). Until then the previous slide stays up. This is by design: it
  will not jump on a single misheard word.
- **A long instrumental:** the belief rests where the singing stopped; nothing advances. When singing resumes
  on the next slide it catches up.
- **It is wrong:** click the right slide. That is both the fix and the signal.

## Command line

```
python -m autolyrics status                       # is ProPresenter reachable, what is on screen
python -m autolyrics devices                      # list inputs
python -m autolyrics follow [--device N] [--lead 0.3] [--learn-gaps]
python -m autolyrics follow --file rehearsal.wav  # silent rehearsal, real time (add --fast to skip waiting)
python -m autolyrics deck lyrics.txt --import     # lyric sheet -> ProPresenter deck
python -m autolyrics gaps list                    # what it knows about each section hand-off
python -m autolyrics gaps set "Song" "Chorus 1" "Bridge 2" 2.0   # Bridge 2 is not needed until 2 s after Chorus 1
python -m autolyrics gaps clear "Song" "Chorus 1" "Bridge 2"
```

`gaps set` is the dependable route: what you tell it beats anything it learned. Names are the ProPresenter group
names (the section labels on the slides), and the song name is the presentation name.

Lyric sheet format for `deck`: `[Verse 1]` style headers, one blank line between slides, and a repeated header
(`[Chorus]`) with nothing under it repeats the earlier section in the arrangement.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "ProPresenter's network API was not found" | Settings > Network > Enable Network in ProPresenter. |
| Menu says "Problem: ..." | Open Log. The last lines say what failed. |
| Nothing advances | Wrong input (check **Input**), input level too low, or the song's slides contain no lyrics text. |
| Advances early in long instrumentals | Turn on **Learn Section Gaps** and run the song once; or use a vocal-only bus. |
| Microphone permission prompt names "Python" | The app runs from a Python environment, so macOS may attribute the grant to it. Allow it. |

## Safety

No audio is played, recorded to disk, or sent anywhere. The only network traffic is the one-time model download and
calls to ProPresenter on this Mac (127.0.0.1).
