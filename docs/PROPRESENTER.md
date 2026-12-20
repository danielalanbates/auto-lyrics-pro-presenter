# ProPresenter: what AutoLyrics relies on

Verified against **ProPresenter 22.1** (build 369164326) in **demo mode, never signed in**, on macOS.

## There is no plug-in interface

ProPresenter does not load third-party code. The only bundles inside the app are Renewed Vision's own
(for example `Communications_MIDI.bundle`); the release notes up to 22.1 mention no plug-in API; Renewed
Vision's own Stream Deck plug-in is an external program that talks to ProPresenter's network API.

So AutoLyrics is built the same way: a **companion app** (menu bar, plus a command line) that drives
ProPresenter through its documented network API. It is the supported shape, not a workaround. "Extension"
in this project means exactly that.

## Network API (Settings > Network > Enable Network)

- Demo mode keeps the API available: the port in the preferences is `62595` by default, and AutoLyrics
  finds it by itself (preferences, then `lsof`, then the default).
- The full OpenAPI description is published at <https://openapi.propresenter.com/swagger.json>
  (194 paths in 22.1). There is no endpoint to create or import presentations and none to set a transition.

Endpoints AutoLyrics uses, all verified live:

| Purpose | Call | Notes |
|---|---|---|
| Is it there | `GET /version` | `host_description`, `api_version` |
| Find decks | `GET /v1/libraries`, `GET /v1/library/{id}` | each item: `uuid`, `name` |
| Read a deck | `GET /v1/presentation/{uuid}` | `groups` (name + slides with `text`), `arrangements` (ordered group uuids), `current_arrangement` |
| What is on screen | `GET /v1/presentation/slide_index` | `presentation_index.{index, presentation_id}`; can lag about 1 s after a trigger |
| Show a slide | `GET /v1/presentation/{uuid}/{index}/trigger` | 204; `index` counts slides in arrangement order |

Slide indices follow the **current arrangement**, repeats included. AutoLyrics builds its song model from the
arrangement, so "Chorus" sung twice is two slide visits that share one section name.

## Section names, not slide numbers

Every delay or hold AutoLyrics learns is keyed by the **ProPresenter group name** of the section being left
and the one being entered ("Chorus" to "Bridge 2"), never by slide index, so re-ordering the arrangement next
week does not invalidate anything.

## Getting test decks into ProPresenter 22

v22 keeps presentations in a SQLite workspace, not loose files, and a `.pro` dropped into the old library
folder is ignored. What works, with no GUI interaction:

```
open -g -a /Applications/ProPresenter.app deck.pro
```

The deck then appears in `/v1/library/...` as `"<name> - [ <ArrangementName> ]"`, while the presentation's own
name (`/v1/presentation/{uuid}`) is the plain name. `autolyrics/deck.py` writes such decks (sections, arrangement,
repeats). Hard-won rules, all in the code:

- Clone a ProPresenter-authored template cue and swap uuids and text. Cues built field by field parse to
  zero slides.
- ProPresenter caches a deck's parse by **name** for the whole session. The name carries a hash of the
  content *and* the arrangement, so a rebuilt deck is never served stale.
- A presentation whose arrangement repeats a group is read back correctly by the API (verified: 22 slides for a
  9-section arrangement).

## First run in demo mode (what had to be accepted)

A first launch asks for the licence agreement and offers to upgrade an older workspace. Both are one-time
dialogs. They were answered with accessibility presses (no mouse movement). The legacy workspace is left
untouched and older ProPresenter versions can still open it.

## What the API cannot do (and the consequences)

- No transition control: the lead AutoLyrics applies for a slide transition is a setting here (`--lead`,
  menu "Change Early By"); the deck's own `Presentation.transition` is not readable over the API.
- No push notification of slide changes that is simple to use: AutoLyrics polls `slide_index` every 0.5 s to notice
  an operator's own clicks, and ignores read-backs for 2 s after its own trigger because the first read-back
  after a trigger can still show the previous slide.
