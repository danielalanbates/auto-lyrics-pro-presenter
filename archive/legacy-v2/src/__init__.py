# Copyright (c) 2026 Daniel Bates, BatesAI (https://batesai.org). All rights reserved. See LICENSE.
"""AutoLyrics for ProPresenter — hands-free lyric slides.

Baked timelines (ProPresenter advances itself), a Spotify follower, and a
listening path that follows a live band by ear. See docs/ARCHITECTURE.md.
"""

# The single source of truth for the version. pyproject.toml repeats it (PEP
# 621 has no dynamic import at build time without extra tooling), src/main.py
# imports it, and tools/build_app.py reads this file for the .app's
# CFBundleShortVersionString. Bump all of pyproject + here together.
__version__ = "2.2.0"
