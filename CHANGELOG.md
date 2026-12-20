# Changelog

## 3.0.0 (pre-release) - 2026-12-20

A rewrite around live following. The previous generation (Whisper transcription, baked timelines, Spotify) is kept
unmaintained in `archive/legacy-v2/`.

### Added
- Live follower: Parakeet 110M CTC acoustic model (CPU, int8 ONNX, pinned revision and checksum) feeding a
  probabilistic tracker over the tokens of the slides. Advances at the second-to-last word of each slide.
- Section-specific hand-off gaps keyed by song and section names, never slide numbers; set by hand
  (`autolyrics gaps set`) or learned from a performance played to its end (hindsight forced alignment).
- "Change Early By" lead for slide transitions.
- Recovery from unplanned changes: repeated sections, skipped sections, going back, vamping. Operator clicks in
  ProPresenter are accepted and never overridden.
- ProPresenter 22 network API client (verified against 22.1) and a lyric-sheet to `.pro` deck builder.
- Menu-bar app (`AutoLyrics.app`, no Dock icon), CLI (`status`, `follow`, `deck`, `gaps`, `app`), silent file
  follower for rehearsal and testing.
- Evaluation suite: 20-song public corpus fetcher, model benchmark, online-versus-hindsight diagnostic, parameter
  sweeps, splice (unplanned change) tests, and an end-to-end test through a real ProPresenter.
- 35 unit tests.

### Known limits
- Not 100%. 73.7% of slide changes on time on full studio mixes, 94% from a clean vocal. See docs/TESTING.md.
- Not tested in a room with a microphone; the status-item icon of the installed app was not visually confirmed
  (the menu bar on the test machine was full).
- English lyrics only.

### Removed
- The GitHub Actions auto-merge workflow (this project does not use hosted CI).
- Venue-specific test fixtures from the legacy archive.
