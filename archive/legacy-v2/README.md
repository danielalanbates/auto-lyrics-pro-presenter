<p align="center">
  <img src="assets/logo.svg" alt="AutoLyrics for ProPresenter" width="560">
</p>

# AutoLyrics for ProPresenter

**Hands-free lyric slides.** AutoLyrics puts the timing *inside* ProPresenter, so ProPresenter advances itself in step with the music and the operator watches instead of pressing space.

```bash
python -m src.autolyrics "song.m4a"        # play it; ProPresenter follows
python -m src.autolyrics "song.m4a" --bake # build the deck and stop
```

`--bake` is the part worth understanding. It writes a ProPresenter presentation that **carries its own timeline** — a cue per slide, at the second it is due — and then exits. Open that deck in ProPresenter tomorrow, press play, and it advances itself with AutoLyrics not running at all.

## Project status (2026-08-25, v2.2.0)

| | state |
|---|---|
| **Baked timeline** (file on this Mac) | Done and measured: 24 plays / 478 slides / 0 late out loud; the cue plan scores STRICT on all 68 corpus decks offline. |
| **Spotify timeline** | Done: 439 slides / 18 songs out loud, 100/100 stepped. Needs a sign-in, so not the default here. |
| **Listening — harmony** (the performance *is* a recording we have) | Out loud: Iris 46/46 STRICT; the spliced cases (repeat / skip / vamp) recover in 3–3.5 s and pass on the saved captures. The hundred-case run is in [docs/ROADMAP.md](docs/ROADMAP.md) as it lands. |
| **Listening — words** (a live band, studio lyrics on the deck) | The church's own band, heard through the room: Great Things 33/33 on the capture, 28/33 out loud. Covers by other bands: 43–54 of 55–65 lines on their captures; where the live arrangement repeats a tag the record does not, the deck still runs ahead. Honest numbers and the open problems are in the roadmap. |
| **The hundred** | `tests/live_hundred.py`: 68 straight, 23 spliced, 6 covers, 3 band, out loud at 30 %, scored per line two-sided; a case passes on STRICT, or on RECOVERY across an unplanned change. Every case saves what the microphone heard. |
| **The extension** | `AutoLyrics.app` (menu bar: Follow Spotify / Follow the room / Play a file) built by `tools/build_app.py --install`; baked `.pro` decks carry their own timeline. ProPresenter 21.3, demo mode, nothing signed in. |
| **Licence** | PolyForm Noncommercial 1.0.0 + a commercial revenue-share addendum — [LICENSE](LICENSE). |

Docs for whoever continues the work: [docs/README.md](docs/README.md) (architecture, roadmap, measured dead ends, every test). Operator steps: [INSTRUCTIONS.md](INSTRUCTIONS.md).

## Three ways, because there are three situations

| | **Baked timeline** | **Spotify timeline** | **Listening** |
|---|---|---|---|
| the music is | a file on this Mac | playing in Spotify | a live band |
| the playhead is | ours — we play it | Spotify's, over AppleScript | there isn't one |
| what advances the slide | **ProPresenter itself** | AutoLyrics, over the API | AutoLyrics, over the API |
| needs AutoLyrics running | no | yes | yes |
| needs a sign-in | no | yes | no |
| accuracy | exact | exact | estimated — see below |
| entry point | `src.autolyrics` | `src.follow_spotify` | `src.follow_listen` |

The listening path has two ways of deciding where in the song it is. `--chroma`
follows the *harmony* against the recording the lyrics came from and reacts in
about two seconds; without it the words are transcribed instead, which is slower
by more than an order of magnitude but does not need the performance to resemble
the record. See [reading position out of the sound](#reading-position-out-of-the-sound-instead-of-the-words).

If the music is a file, use the baked timeline. It is the most accurate, needs nothing signed in, and is the only one that keeps working when the laptop running AutoLyrics is closed.

## Why this *is* a ProPresenter extension

ProPresenter has no third-party code-loading plugin point, and not for want of looking:

- There is no `PlugIns` directory in `ProPresenter.app` and nothing plugin-shaped under `~/Library/Application Support/RenewedVision`.
- The binary does contain plugin machinery — `installPluginAction:`, `pluginDownloadURL` — but the surrounding strings give it away: `com.renewedvision.resiPluginHelper`, `Install FairPlay Plugin`. It installs Renewed Vision's own streaming helper, not anyone else's code.
- Renewed Vision's own [Stream Deck plugin](https://support.renewedvision.com/hc/en-us/articles/5284750340371-How-to-use-the-Stream-Deck-Plugin-with-ProPresenter7) is an external app talking to the network API.

So "load our code into ProPresenter" is not available to anybody. But there is a second thing ProPresenter loads, and it turns out to be enough: **a presentation document can carry a timeline**, and ProPresenter's own scheduler runs it.

```
rv.data.Presentation.Timeline
  duration            how long the timeline runs
  cues / cues_v2      repeated Timeline.Cue
                        trigger_time   seconds
                        cue_id         which slide to fire
  timecode_enable     follow SMPTE instead of the internal clock
```

AutoLyrics writes the lyric timings straight into that structure. After that the advancing happens *inside* ProPresenter — which is what an extension is for — and the API is used only to press play.

That is not merely tidier, it is more accurate. Triggering a slide from outside costs an HTTP round trip plus ProPresenter's transition, measured at ~230 ms on this Mac, and the poll loop notices each cue late on top of that. A baked cue costs none of it:

| | slides fired by | cue error |
|---|---|---|
| external triggering | AutoLyrics, per slide | ~230 ms transition + poll lateness |
| **baked timeline** | **ProPresenter's scheduler** | **under 100 ms, most of it the measurement** |

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# ProPresenter: Settings -> Network -> Enable Network (leave the port on auto)

.venv/bin/python -m src.autolyrics "~/Music/Set/01 Song.m4a"          # play + follow
.venv/bin/python -m src.autolyrics ~/Music/Set --all --bake           # decks only
.venv/bin/python -m src.autolyrics "song.m4a" --plan                  # show the cues
```

AutoLyrics reads the file's own tags and exact duration, asks [LRCLIB](https://lrclib.net) for that release's timestamped lyrics, builds a deck of the real words with a timeline baked in, plays the music out of this Mac's speakers, and starts ProPresenter's timeline in step with it.

No Spotify, no account, no Automation grant, and no AppleScript in the loop.

## How the timing is decided

```
┌────────────┐   ┌──────────────┐   ┌───────────────────┐   ┌──────────────────┐
│ audio file │──▶│    LRCLIB    │──▶│ cue construction  │──▶│  .pro deck with  │
│ tags + len │   │ synced lyrics│   │ (timeline_driver) │   │ a baked timeline │
└────────────┘   └──────────────┘   └───────────────────┘   └──────────────────┘
                                                                     │
                                            ProPresenter runs it ◀───┘
```

A cue is the later of two things, and each rule came from a real failure:

- **Fire on the second-to-last word.** That word is inside the slide's *final line*, and it is located using the song's own sung word rate — not by interpolating across the span to the next slide, which for exactly the transitions that matter runs through an instrumental and puts the word in the wrong place.
- **Don't put a slide up before it's needed.** A single line held across a 42-second bridge puts its second-to-last word 11 seconds before the next lyric; without a cap the congregation reads the bridge through the whole break. How much lead each hand-off gets is **learned** — see below.

Slides never flash (`min_display`), and the first slide goes up as the timeline starts — it has nothing to displace, and the intro is exactly when a congregation wants to see line one.

### Timing that learns, per section — not per slide number

How long a slide should be up before its first word isn't a constant. A bridge after a long instrumental wants a different lead than a chorus landing straight on the end of a verse. So the lead is learned, keyed on the **section transition** — `chorus → bridge` — never on a slide number:

```
                        ┌─ seed: how much text is on the incoming slide
   lead for this ───────┼─ prior: what transitions of this shape usually want
   hand-off             └─ history: what this hand-off did the last few times
                                    ↑
                    operator override — ground truth, weighted 3×
```

Because the key is the section pair, correcting `chorus → bridge` once fixes every occurrence of it in that song **and survives someone re-ordering the arrangement next week**. Keying on slide 14 would be wrong the moment a group is dragged.

Sections are found from the words themselves: slides are clustered by text similarity, so anything sung more than once gets one stable identity. In *Death Was Arrested* that put `section b` at 58.3 s / 120.4 s / 192.0 s — the chorus, from repetition alone. When a song was imported into ProPresenter properly, `src/pp_song_source.py` reads ProPresenter's own groups and arrangements instead and you get real `Verse 1` / `Chorus` names.

The model lives in `~/Library/Application Support/AutoLyrics/timing.json`.

### Starting the music and the timeline together

ProPresenter's timeline always starts from zero and cannot be seeked, so the music is started against *its* clock rather than the other way round:

1. cues are baked with a **lead-in** (3 s), so timeline time = track time + 3;
2. the audio is decoded first — a five-minute song takes about a second, and decoding after the timeline started would put the music behind the slides;
3. `timeline/play`, then ProPresenter's clock is sampled three times and the median taken, giving the wall-clock instant at which it read zero;
4. the music starts when that clock reaches the lead-in, minus the output device's own start latency.

The playhead itself is anchored to the audio device's DAC clock, not to wall time, because wall time drifts against the sound card over a five-minute song.

## Measured, out loud

Songs played through this Mac's speakers in real time, driving real ProPresenter, on 2026-08-13. Every slide is scored on one question: **was it live on the screen before its first word was sung?**

| | |
|---|---|
| song plays, across two independently-selected runs | **24** (21 distinct songs) |
| plays where every slide was live before its first word | **24** |
| slides fired, in order, each confirmed by ProPresenter | **478** |
| slides late | **0** |
| tightest lead of all 478 | **0.38 s** |
| median lead | **1.5 s** |
| music-to-timeline sync error | **−36 to +6 ms** |
| clock drift over a whole song | **≤ 119 ms** (typically ~25 ms) |

The two runs used different random selections spread across genre, length, slide count and artist: 10 genres in the corpus overall, songs from 167 s to 390 s, decks from 9 to 32 slides — rock, alternative, pop, country, R&B, singer/songwriter, gospel, holiday, electronic.

Two more checks, because playing songs cannot cover everything:

- **Every song's arithmetic, not just the played ones.** `tests/cue_invariants.py` builds the cues for all **68** songs in the corpus — **1363 slides** — and checks that each one is in order, fires before its own first word, is never a flash, and never runs past the track. All 68 pass. A rule that breaks on the 40th song shouldn't be waiting for someone to happen to play it.
- **The deck really does advance itself.** `tests/standalone_deck.py` plays ProPresenter's own timeline with no player, no driver and no trigger being sent. Nine cues fired at their baked times with a worst error of **0.26 s** and most under **0.06 s**.

### Are the timestamps themselves true?

Every measurement above compares the slide against LRCLIB's *stamp*. If a song's stamps ran a second late, all of it would still pass and every slide would still be late in front of the congregation. So `tests/stamp_audit.py` transcribes the audio with word-level timestamps and compares when each slide's opening words are **actually sung** against when LRCLIB said they would be:

| song | openings located | median offset |
|---|---|---|
| U2 — Sleep Like a Baby Tonight | 9/16 | +0.61 s |
| Third Day — How Do You Know | 14/23 | +0.39 s |
| U2 — California (There Is No End to Love) | 12/25 | −0.02 s |
| Benjamin Booker — Violent Shiver | 2/15 | −0.48 s |
| U2 — Iris (Hold Me Close) | 12/23 | +0.07 s |

Median across the five songs: **+0.07 s**, and positive is the safe direction — the words arrive slightly *after* the stamp, so the slide is already up. Only about half of each song's openings can be located, because Whisper transcribes sung lyrics imperfectly; that is a limit of the audit, not of the timing.

Getting this measurement honest took two goes. The first version filtered the audio with Silero VAD, which compresses what it keeps, so word timestamps came back in *that* timeline and a line sung at 22.6 s was reported at 0.1 s. The second matched a slide's opening words to the *earliest* good match in a ±20 s window, so a repeated chorus matched a previous occurrence and reported LRCLIB as 19 s early. A candidate must now begin on the phrase's own first word, and among equally good matches the one closest to the stamp wins.

## Testing

```bash
# 1. Timing model and cue arithmetic — pure logic, instant
.venv/bin/python -m tests.test_section_timing

# 2. What can be followed at all, from this Mac's own library
.venv/bin/python -m tests.local_corpus

# 3. The proving ground: real songs, out loud, driving real ProPresenter
.venv/bin/python -m tests.timeline_playback --songs 8

# 4. The deck advances itself, with nothing of ours running
.venv/bin/python -m tests.standalone_deck --song Volcano

# 5. Are LRCLIB's stamps true? Transcribe the audio and check
.venv/bin/python -m tests.stamp_audit --songs 5

# 6. Listening path, against REAL lyrics — the honest offline score
.venv/bin/python -m tests.listen_replay --songs 14
.venv/bin/python -m tests.listen_replay --track "Indescribable" --trace
.venv/bin/python -m tests.listen_replay --reactive --track "Indescribable"  # the old engine

# 7. How much time a reactive matcher ever had
.venv/bin/python -m tests.gap_analysis --songs 40

# 8. Listening, out loud, driving real ProPresenter
.venv/bin/python -m tests.live_listen --songs 4 --confirm

# 9. Position estimation and cue scheduling — pure logic, instant
.venv/bin/python -m tests.test_acoustic_position

# 10. When the band does something that isn't on the record
.venv/bin/python -m tests.live_flow --track Indescribable
.venv/bin/python -m tests.live_flow --track Indescribable --mutation skip --debug /tmp/why.log

# 11. The same question asked of harmony instead of words, through a real room
.venv/bin/python -m tests.chroma_flow
.venv/bin/python -m tests.test_acoustic_chroma

# 12. THE HUNDRED — a hundred performances in a row, out loud, into ProPresenter
.venv/bin/python -m tests.pool --show                       # which hundred
.venv/bin/python -m tests.live_hundred --check-pp           # ProPresenter answers
.venv/bin/python -m tests.live_hundred --chroma --save-capture   # the run (hours)
.venv/bin/python -m tests.rows workspace/hundred.jsonl --wrong   # one line per case
.venv/bin/python -m tests.capture_replay --rows workspace/hundred.jsonl --follow   # replay a run's captures
.venv/bin/python -m tests.live_hundred --dry-run --hear-captures workspace/hundred.jsonl --model base.en --prime
```

`tests/live_hundred.py` is the proving run the goal asks for: the hundred
cases of `tests/pool.py` — sixty-eight library songs played straight, twenty-
three of them spliced into a repeat, a skip or a vamp the deck does not know
about, six covers where the deck holds the **studio** lyrics and a **live**
cut by a different band plays, and three recordings of the church's own band
against its own ProPresenter decks — played out of this Mac's speakers at the
30 % cap, heard on the built-in microphone, driving real ProPresenter, which is
then asked what it showed. Scored per sung line, two-sided: the slide with
those words had to be on the screen at the line's first word, and the next
slide may not have gone up before the outgoing line began. A case passes on
that everywhere except inside eight seconds of an unplanned change, where no
follower can be right at the instant the band changes its mind and the bar is
that the screen comes right. Every case saves what the microphone heard, so
`tests/capture_replay.py --follow` can run the whole follower over a real
capture and score it the same way in seconds — which is how the harmony
route's settings were chosen (query length, bar, coasting, the nearest-copy
tie-break), each against every saved capture at once.

`tests/listen_replay.py` replaced a test that could not fail for the reason the room fails. `harness.build_reference` derives its deck from Whisper's transcription of the audio and `harness.simulate` then scores Whisper against Whisper, which measures self-consistency; this one matches against the LRCLIB slides that get exported into the `.pro` file, and charges transcription latency against every fire time. `--reactive` runs the old window-by-window engine over the same audio for comparison.

`tests/live_flow.py` asks the question every other test avoids. Everything else
plays a recording start to finish, and a congregation's band does not: they go
round the chorus again because the room is singing, they drop a verse because
the service is running long, and they vamp on the last chord until the pastor
walks up. So it splices the song's own audio into performances that are
deliberately not the record — `repeat`, `skip`, `vamp` — and because the
performance is assembled here, every second of it maps to a known second of the
song and "the right slide" is not a matter of opinion. Transcription is cached
per window, so a question about *policy* costs a second rather than two and a
half minutes.

`tests/live_listen.py` is the one that cannot be fooled: songs play out of the speakers at the operator's volume, come back through the built-in microphone, and move slides in real ProPresenter, which is then asked what it is actually showing. The follower is deliberately **not** told when playback starts — it finds the downbeat itself, because a band will not tell it either.

`tests/timeline_playback.py` judges the product rather than the pipeline: songs play out loud and every slide is scored on the only question a room cares about — **was it live on the screen before its first word was sung?** The selection is deliberately spread across genre, length, slide count and artist, because eight tracks off one album share an engineer and a lyric style and pass or fail together.

`tests/stamp_audit.py` exists because every other test measures the slide against the *stamp*. If a song's timestamps ran a second late, every other test would still pass and every slide would still be late in front of the congregation. So it transcribes the audio with word-level timestamps and compares when each slide's opening words were **actually sung** against when LRCLIB said they would be.

## Hard-won lessons

- **`.pro` export clones a ProPresenter-authored template.** Hand-built protobuf cues parse to *zero* slides even when structurally identical. The exporter embeds a verified PP-authored skeleton and swaps in UUIDs and lyric RTF.
- **Deck names are content-hashed.** ProPresenter caches a deck's parse by name for its whole session, even across file deletion — so a rebuilt deck must get a new name or PP serves back the old words.
- **`slide_index` keeps reporting the last deck it showed**, including one whose file has been deleted. Anything deciding whether an operator has taken over has to check *which* presentation first.
- **Read ProPresenter's timeline clock only once it is running.** Read too eagerly and the answer describes whatever presentation was active a moment ago — a stopped timeline sitting at 0.0 — and the music gets started against a zero that never happened. That single bug put every slide in a song 2.8 s late.
- **Match lyrics on duration, never on title.** LRCLIB returns wrong songs with total confidence *and* synced lyrics — "Freedom" finds Wham, "For All My Days" finds Bullet For My Valentine.
- **Check that timestamps span the track.** One LRCLIB entry for "Who You Say I Am" has all 55 lines stamped inside the first 79 seconds of a 329-second song. It parses cleanly and would fire the whole deck before the first chorus.
- **Spotify reports duration in milliseconds and position in seconds.** Mixing them is a silent 1000× error.
- **Our own transcription is the loudest thing in the room.** Idle, this Mac's microphone reads 0.00422 RMS; with the fans up under faster-whisper it reads about eight times that. The speakers are capped at 30 % on purpose, so the music arrives *at or below* the noise the program itself is generating. A broadband "has the music started" test never fires under that load — which is exactly how a live run lost its opening slides.
- **Fan noise is nearly all low frequency, and music is not.** The same quiet room reads 0.00422 broadband but 0.00110 through a first-difference high pass, so three quarters of the "room" is rumble nothing has to compete with. Onset detection measures the high-frequency content for that reason, and a first difference is enough: no filter design, no FFT, one `np.diff`.
- **A recording has no pre-roll, so it cannot test onset detection.** Every capture in `tests/recordings` starts with the music already playing — head and body levels are within 30 % of each other — so the detector learns the *music* as its floor and never sees a rise. The live test leaves six seconds of room before pressing play, which is also what a service looks like.
- **macOS attributes TCC grants to the *responsible* process.** A launchd-spawned binary has neither Automation nor Screen Recording, so AppleScript to System Events fails with **-609**. Anything needing those must run from a GUI session.

## The other two paths

### Spotify timeline

```bash
.venv/bin/python -m src.follow_spotify            # follow whatever plays
.venv/bin/python -m src.follow_spotify --dry-run
```

Reads Spotify's playhead over AppleScript and drives slides over the API. Needs Spotify signed in and a one-time Automation grant; until "Terminal wants access to control Spotify" is allowed, every Apple Event times out with **-1712**. Verified at 439 slides across 18 songs, median lead 1.84 s, ProPresenter transition latency median 233 ms.

Also available as a menu-bar app:

```bash
.venv/bin/python tools/build_app.py --install    # -> /Applications/AutoLyrics.app
```

### Listening — live band

```bash
.venv/bin/python -m src.follow_listen --play song.m4a --chroma --verify --confirm
.venv/bin/python -m src.follow_listen --play song.m4a --verify --confirm  # words
.venv/bin/python -m tests.live_listen --songs 4 --confirm   # out loud, real ProPresenter
```

A band has no playhead. There is no file to read a position from, no Spotify to ask, nothing but sound in the air — so this is the path Sunday actually needs, and it is the one that was wrong the longest.

**The measurement was wrong first.** The old harness built its reference deck out of Whisper's own transcription of the recording and then scored Whisper against it. That deck reads:

> *"I want to send you a minute here, you've done. My city, you can't pull me on."*

The song is "For All My Days". A matcher can ace that and never once find the real words, which are the only words a ProPresenter deck ever contains. Scored against **real lyrics**, the old engine put **1 slide of 22** up on time.

**The design was wrong second, and not for the reason it looked.** Transcription is fine — Whisper hears *"From the highest of heights to the depths of the sea"* cleanly at 30 % volume. The engine asked the wrong question. Every three seconds it asked *should I advance?*, and that question cannot be answered in time: the window has to close and be transcribed before the answer exists, so the earliest possible reaction to a word is `hop + transcribe` ≈ **4.6 s** after it is sung. Across 40 real decks, **16.6 % of slide hand-offs are closer together than that** (`python -m tests.gap_analysis`). No threshold or scoring change reaches them, because at the moment the decision is due the information does not exist.

So the microphone now answers a question that tolerates a late answer:

> **where in the song are we?**

Whisper is asked for word-level timestamps, so every heard word carries a wall clock. The lyrics carry LRCLIB stamps. Each matched word gives one estimate of `offset = song_time − wall_time`, and a window yields ten to thirty of them; the median survives the mondegreens a band produces (*"awestruck"* → *"our stroke"*) because a misheard word simply fails to match. Position is fitted as a line — `song = rate × wall + offset` — so a band playing slower than the release is tracked rather than lost.

Once position is known, **every remaining timestamp is known**, and slides fire *ahead* of their words through the same `build_cues` arithmetic the baked timeline uses. Latency stops being a deadline and becomes lag on an estimate.

Three failures were worth the trouble they caused, and each has a test:

- **A repeated tag hijacked the anchor.** Two windows heard only *"you are amazing God"* — sung six times — both matched the *earlier* chorus, and because they agreed with each other they satisfied the re-anchor rule and threw the estimate 15 s into the past. Matched runs are now weighted by `1/(times that run occurs in the song)`: agreement between two ambiguous readings is not evidence.
- **That fix, over-applied, starved the estimator.** Requiring distinctiveness of *every* observation threw away correct readings in songs that repeat a whole verse; "Your Love Oh Lord" coasted off the song and reached 11 of 17 slides. Distinctiveness now gates *moving* the anchor, not *refining* it — once a prior exists it has already chosen which copy you are near.
- **Collapsing a burst dropped slides the room still needed.** When the estimate jumps, several cues come due at once; showing only the last silently skipped words somebody had to sing. A cue is skipped only when the one after it was already due a full display ago.

### When the band changes the plan

Everything above measures a follower against the record. `tests/live_flow.py`
measures it against a band, and the first thing it found was that the harness
was flattering us: `recovered_s` took the first sample within 1.5 s of the truth
and a vamp diverges *gradually*, so the estimate is still perfect at the instant
the hold begins. A vamp the estimator never recovered from at all scored **"back
in 0.0 s"** while the trace showed it 12 s out and mis-matching by up to a
minute for the rest of the song. The measurement is fixed first: a recovery has
to hold for 15 s, and the worst error in the following minute is reported
alongside it.

Against a 19.3 s chorus of "Indescribable" — the length of thing a band actually
repeats — the fixes below move it like this. Nothing here is bought at the
straight-through case's expense: the six-song soak passes 6/6 with all 100
slides on time, and the five songs that passed before do so with median leads
within 0.4 s of what they had.

| the band… | estimate back, before | after | right slide back, before | after |
|---|---|---|---|---|
| skips the chorus | never | **21.3 s** | never | **22.2 s** |
| vamps before it | 91.8 s | **41.0 s** | 0.0 s | 0.0 s |
| repeats it | 78.2 s | 75.2 s | never | never |

- **The deck could not follow the song backwards.** A scheduler that only walks forward stops dead when the band goes round again: every cue it has fired is behind it, so nothing is due until the repeat catches back up. On a short repeat the estimator re-anchored 8.6 s after the change and the right slide still took 17.5 s. The first attempt at a fix was a threshold — go back far enough in seconds and follow — and it never fired once, because it watched the wrong quantity: the *estimate* had moved back 7.3 s but the *deck* had only walked to a cue 1.7 s ahead, and any threshold coarse enough to ignore wander was far too coarse to catch that. The estimator already publishes the right signal. Wander is smoothed into the fit and never moves the position by more than `JUMP_S`; a genuine relocation increments `re_anchors`. So the deck follows the song backwards exactly when the estimator says it has re-established position, and never otherwise — no threshold to tune.
- **A reading too weak to believe was still strong enough to destroy what had been believed.** On a skipped verse, two readings had already agreed the song was 8 s further on and one more would have acted, when a mis-hit weighing 0.4 against a 2.5 bar arrived pointing backwards and cleared them both; the same answer had to be found again from nothing 28 s later. Rival explanations are now kept side by side and age out on their own, and a reading that cannot carry a jump simply does not join one.
- **Distinctiveness is asked of the hypothesis, not of each reading.** Demanding it of every reading refused the commonest thing a band does. On a vamp the correct 12 s correction was offered seven times and refused seven times, because a held section is one the song has already sung and every single reading weighed 1.3 to 2.7 against a 2.5 bar. Summing is not counting: two readings of the same six-times tag still total about one and a third and still clear nothing, but six readings drawn from six different stretches of lyric, agreeing with a hypothesis that kept its own clock across half a minute, have genuinely been argued for.
- **The same audio heard twice is not two pieces of evidence.** Summing weight across readings is only sound if the readings are independent, and the buffer is 12 s wide against a 3 s hop, so two windows closing within a second of each other are very nearly the same sound transcribed twice. Letting them sum re-anchored "Say My Name" 8.4 s backwards on a pair weighing 1.9 and 1.6 — each correctly refused alone against a 2.5 bar — across a span of *minus* six tenths of a second, and put the last three slides of a song that had gone 30 for 30 up late. A hypothesis now has to span a hop before it may be acted on. This one was caught only because the change was A/B'd against the same audio: the song is not in the five-song set that was passing before, so the soak alone would have reported it as a pre-existing failure.
- **A repeat is never measured at the instant it happens.** Recognising one by where it *lands* — within 4 s of a section start — cannot work, because two readings a hop apart plus the transcription behind them puts the band 8-10 s into the section before the jump can be measured at all. Every repeat worth following was therefore guaranteed to be classified "not a repeat" and held to the bar meant for arbitrary backward jumps. How far back they are does not decay with noticing late: it is the length of the section they went back to the top of.
- **Re-anchoring no longer blinds the follower.** A re-anchor used to reset the estimate to one confirming observation, so the screen froze for several seconds immediately after we finally worked out where the band was — exactly when it was most wrong. A re-anchor has already been argued for by a run of readings that kept their own clock and cleared a weight bar, which is strictly more evidence than an ordinary anchor is asked for.

**What still does not work, and why.** A band repeating a chorus in a song whose
chorus recurs four times with identical words is not followed, in either arm of
the measurement. The words are genuinely ambiguous and the tie-break makes it
worse rather than better: the estimate has run on past the band, so the *later*
copy of the chorus is the nearer one, and the mis-match is systematically biased
forwards. Three ambiguous readings agreeing on it dragged the anchor onto a copy
of the chorus the band had not reached. Charging forward jumps for
distinctiveness does not rescue it — swept at 0, 2, 3, 4, 5, 6, 8 and 12, every
value up to 6 is identical and 8 and above only make the *skip* worse (21.3 s →
27.3 s → 43.6 s) while the repeat stays unrecovered at every setting. This needs
a tie-break that prefers the section we can prove we were in seconds ago, and
that is not written yet.

There is also a floor that no policy reaches. A backward correction needs two
readings a hop apart plus the transcription that produced them, so the earliest
the deck can *know* is 8-10 s. Anything shorter than that is over before it can
be followed: a 7.6 s verse repeat measures the same 17.5 s to the right slide
however the policy is set. `--section middle` reproduces it deliberately.

### Reading position out of the sound instead of the words

Everything above is bounded by a floor that is arithmetic rather than tuning. A
word reading needs enough sung lyric to identify a place, then needs
transcribing, and two readings have to agree before the anchor may move — eight
to ten seconds before the deck can know the band has done anything. Measured on
this machine, transcription alone is **3.47 s** for a 12-second window with
`distil-small.en`, against a 3-second hop it therefore cannot keep up with.

Two things came out of measuring that. The first is that the buffer is not what
costs: shrinking it from 12 s to 4 s changes nothing (3.47 → 3.79 s), because
faster-whisper pads every input to thirty seconds internally. The model is what
costs — `base.en` runs the same window in **1.46 s** and `tiny.en` in **0.74 s**,
and `base.en` passed the same six-song soak with all 100 slides on time. That is
a real 2.4× for the word route, and it is still two orders of magnitude short of
what follows.

The second is that the words are not the only thing in the air. A chorus and a
verse differ in their harmony long before they differ in any transcribed word,
and harmony costs a few milliseconds to measure. `src/acoustic_chroma.py`
matches a second of microphone against a chromagram of the reference recording
and answers the same question `acoustic_position` asks — *where in the song are
we* — in about **12 ms**, roughly three hundred times faster than transcribing.

Both routes were then run over **the same six spliced performances**, so this is
a comparison and not two separate claims:

| | word route | chroma route |
|---|---|---|
| cost per reading | 3.47 s | **0.012 s** |
| position error while tracking | 0.36 s, or lost (up to 30.5 s) | **0.01–0.02 s** |
| right slide back within 3 s | 1 of 6 | **5 of 6** |
| median time to the right slide | 33.75 s | **2.25 s** |
| worst | 44.25 s | **3.50 s** |
| changes it never recovered from | 4 of 6 | 0 of 6 |

Nothing in that comparison matches audio against itself — the reference is one
microphone capture of a song and the performance is spliced out of a *different*
capture of it, two separate passes through the speakers, the room and the
microphone at levels six times apart. It is also harder ground for the word
route than `live_flow` is: those are live worship recordings with a band, a
congregation and a room in them, and transcription loses the song outright on
one of the two.

Two captures is a strong test of the *channel* and a weak one of everything
else, so `--corpus` runs the same measurement over library songs — the song's
own recording as the reference, a copy of it under real room noise at a stated
signal-to-noise ratio as the performance. That arm tests structure rather than
acoustics, and the two together cover **66 unplanned changes across 22 songs**:

| | changes | back within 3 s | median | worst |
|---|---|---|---|---|
| capture pairs, real room | 6 | **6/6** | 1.75 s | 2.75 s |
| corpus, 20 songs at 20 dB | 60 | **52/60** | 2.06 s | 20.25 s |
| **together** | **66** | **58/66** | **1.75 s** | 20.25 s |

Median position error while tracking was 0.010 s on the corpus arm and 0.015 s
through the room. The eight changes that took longer than three seconds are not
spread evenly: two of them are one song, "Let It Go", where the tracker is lost
outright at a median error of 65 s and the recovery number is meaningless. The
other six sit in songs it tracks to within 0.016 s and are all the same failure
— a section repeated verbatim, where the material after a change matches the
other copy at least as well.

Three things had to be true before any of it worked, and each was a measurement
rather than a guess:

- **A chroma frame has to be centred before it is normalised.** Real music puts
  some energy in all twelve pitch classes once harmonics are counted, so raw
  frames are nearly uniform vectors and every cosine similarity comes out at
  0.996. The entire score landscape of a room capture spanned 0.9912 to 0.9992,
  the right answer beat the best rival by five ten-thousandths, and no
  confidence built on that difference could mean anything. Centring turns the
  similarity into a correlation and gives back the range from −1 to 1.
- **Evidence has to accumulate.** A single window of a song that repeats itself
  is genuinely several places at once, and taking its argmax throws away the
  fact that it was a close call. Curves are carried forward on the wall clock
  and summed with a short memory, so a place has to keep being the best answer.
  Bounding how big a lead the incumbent may build sounded right and measured
  wrong at every value tried — 3, 4, 6, 10, 20 — with median error going from
  0.04 s unbounded to 18 s at 20 and 50–60 s below that.
- **Staying has to be cheaper than leaving.** Reading the bare argmax off the
  belief let a vamp — where the band holds on the least distinctive bar in the
  song — alternate between the held bar at 118 s and a spurious match at 281 s
  on consecutive windows, driving the deck to another verse and back twice a
  second. A margin on *leaving* fixed it, and cost nothing elsewhere.

**Where it does not work, measured.** This is not a replacement for the word
route; it is a different instrument with different failures.

- **It needs a good reference.** Using the quieter of two captures as the
  reference instead of the louder cost an order of magnitude — a median error
  of 31.9 s against 0.07 s on the same pair. A studio recording is cleaner than
  either, so deployment is the easy end of this, but a reference recorded off a
  phone would not work.
- **It does not survive a different arrangement.** Across genuine cover versions
  — Pentatonix against Bublé, James Bay against Saint Saviour — alignment fails
  outright, with near-zero inliers. What is validated is a performance that *is*
  the reference recording, heard through a room. A band playing their own
  rendition is untested and probably somewhere in between.
- **Tempo is fine, tuning is not.** A pure tempo change of ±10 % barely moves it
  (91–95 % of windows still within a second). A third of a semitone of detuning
  takes it from 95 % to 36 %, and half a semitone to nothing. Interpolating
  between chroma bins does not fix that and was removed after measuring; the fix
  that would work is to bin the *reference* against several tunings, which costs
  nothing at query time and is not written.
- **A verbatim repeat can capture a forward jump.** Across seven spliced room
  captures, a band *repeating* a section was followed 7 times out of 7 (median
  2.50 s) and a band *skipping* one 5 times out of 7 — the two failures being
  songs that sing a section twice, where the material after the skip genuinely
  matches the later copy better. The tracker locks onto it smoothly and
  confidently, at a z of 5 where 4 is a good reading, because the audio really
  is the same. This is the same ambiguity the word route has with a repeated
  chorus, arrived at from the other direction, and confidence cannot resolve it.
  Penalising implausibly large jumps was tried and measured worse — see the note
  in `acoustic_chroma.py`; it traps a follower that locked on wrongly during an
  intro, which cost three of seven songs everything.

## Modules

| Module | Purpose |
|--------|---------|
| `src/autolyrics.py` | Entry point: bake a self-advancing deck, play the music, keep them in step |
| `src/timeline_deck.py` | The baked timeline: export, sync, watch, learn |
| `src/local_playback.py` | Plays audio out of this Mac with a DAC-anchored playhead |
| `src/pro_export.py` | Writes `.pro` presentations, including `Presentation.Timeline` |
| `src/lyrics_source.py` | LRCLIB fetch, LRC parsing, slide grouping, section labelling |
| `src/timeline_driver.py` | Cue construction; and the external driver for the Spotify path |
| `src/section_timing.py` | Learned per-transition leads, word rate, latency, overshoot |
| `src/deck_loader.py` | Track → timed lyrics → deck in ProPresenter's library |
| `src/propresenter_bridge.py` | ProPresenter API: port discovery, triggers, timeline, read-back |
| `src/pp_song_source.py` | Read slides / groups / arrangements *out of* ProPresenter |
| `src/follow_spotify.py`, `src/spotify_source.py` | The Spotify path |
| `src/acoustic_position.py` | Where in the song we are, from heard words; onset detection |
| `src/acoustic_chroma.py` | Where in the song we are, from harmony — ~12 ms a reading |
| `src/listen_driver.py` | Estimated position → slide changes, shared by the follower and the tests |
| `src/follow_listen.py` | The listening path: microphone in, ProPresenter out |
| `src/main.py`, `src/lyric_engine.py`, `src/audio_capture.py` | Transcription and capture |
| `src/menubar_app.py`, `tools/build_app.py` | `AutoLyrics.app` |

## Requirements

- macOS with **ProPresenter 21.3** (developed and measured there; the v1 network API and `Presentation.Timeline` also exist in 7.x but are untested here). **Demo mode is enough — nothing needs signing in**, no Renewed Vision account. **Settings → Network → Enable Network**, port on auto.
- Python 3.11+, and `ffmpeg` on PATH for decoding
- Baked timeline path: nothing else
- Spotify path: the Spotify desktop app, signed in, plus the Automation grant
- Listening path: a microphone that hears the room

## License and contact

Copyright (c) 2026 Daniel Bates, BatesAI (https://batesai.org). All rights reserved.

Licensed under the **PolyForm Noncommercial License 1.0.0** with a **Commercial Use Addendum**: noncommercial use (churches, charities, personal and research use) is free; commercial use — building it into a product or service you charge for — is granted on payment of **10% of gross revenue attributable to the software** to Daniel Bates / BatesAI. Full terms in [LICENSE](LICENSE); third-party notices in [NOTICE](NOTICE). This is not an OSI-approved open-source licence.

Commercial licensing, questions, help: **https://batesai.org** · **help@batesai.org**

The `.pro` protobuf schema is from [greyshirtguy/ProPresenter7-Proto](https://github.com/greyshirtguy/ProPresenter7-Proto) (MIT). Lyrics come from [LRCLIB](https://lrclib.net) at runtime and are not redistributed here; test recordings are copyrighted audio and are not distributed with this repository. ProPresenter is a product of Renewed Vision, LLC, which is not affiliated with this project.
