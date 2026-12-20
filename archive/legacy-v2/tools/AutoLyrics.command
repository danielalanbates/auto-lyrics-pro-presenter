#!/bin/zsh
# Launch AutoLyrics in the menu bar, straight from the checkout.
#
# For everyday use prefer the real app — `python tools/build_app.py --install`
# then its own "Start at login" toggle. A proper bundle gets its own privacy
# grants under its own name instead of borrowing the terminal's. This script
# stays for development, and for running without building anything.
#
# Either way it must run from a GUI session, not launchd: macOS attributes TCC
# grants to the responsible process, and a launchd-spawned binary has neither
# the Automation grant it needs to talk to Spotify (-609 / -1712) nor Screen
# Recording.

cd "$(dirname "$0")/.." || exit 1
exec "$PWD/.venv/bin/python" -m src.menubar_app
