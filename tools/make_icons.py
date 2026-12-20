"""Draw AutoLyrics' icons (menu-bar template and app icon) from shapes: no stock art.

    make_icons.py OUT_DIR      # writes menubar.png, menubar@2x.png, AutoLyrics.icns

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np


def png(path: Path, rgba: np.ndarray) -> None:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def grid(n, ss):
    m = n * ss
    ys, xs = np.mgrid[0:m, 0:m]
    return (xs + 0.5) / m, (ys + 0.5) / m


def rrect(x, y, cx, cy, hw, hh, r):
    qx, qy = np.abs(x - cx) - (hw - r), np.abs(y - cy) - (hh - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def capsule(x, y, ax, ay, bx, by, r):
    px, py, dx, dy = x - ax, y - ay, bx - ax, by - ay
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
    return np.hypot(px - t * dx, py - t * dy) - r


def cover(d, soft):
    return np.clip(0.5 - d / soft, 0, 1)


def down(a, ss):
    n = a.shape[0] // ss
    return a.reshape(n, ss, n, ss, *a.shape[2:]).mean(axis=(1, 3))


BARS = [0.30, 0.55, 0.85, 0.60, 0.40]


def menubar(n):
    ss = 4
    x, y = grid(n, ss)
    soft = 1.0 / (n * ss)
    ink = np.zeros_like(x)
    # the slide: an outlined rounded rectangle
    outer = rrect(x, y, 0.5, 0.5, 0.47, 0.34, 0.12)
    ink = np.maximum(ink, cover(np.abs(outer + 0.045) - 0.045, soft))
    # the voice: five bars inside it
    for i, h in enumerate(BARS):
        cx = 0.27 + i * 0.115
        ink = np.maximum(ink, cover(capsule(x, y, cx, 0.5 - h * 0.17, cx, 0.5 + h * 0.17, 0.035), soft))
    a = down(ink, ss)
    out = np.zeros((n, n, 4), np.uint8)
    out[..., 3] = np.round(a * 255)
    return out


def app_icon(n):
    ss = 3 if n >= 512 else 4
    x, y = grid(n, ss)
    soft = 1.0 / (n * ss)
    body = cover(rrect(x, y, 0.5, 0.5, 0.45, 0.45, 0.2), soft)
    top, bot = np.array([0.10, 0.20, 0.42]), np.array([0.03, 0.07, 0.19])
    t = np.clip((y - 0.05) / 0.9, 0, 1)[..., None]
    col = top * (1 - t) + bot * t
    # soft highlight on the upper edge
    col = col + 0.07 * np.clip(1 - (y - 0.05) / 0.35, 0, 1)[..., None]
    img = np.concatenate([col, body[..., None]], axis=-1)
    def paint(mask, rgb):
        m = (mask * body)[..., None]
        img[..., :3] = img[..., :3] * (1 - m) + np.array(rgb) * m
    # the slide
    paint(cover(rrect(x, y, 0.5, 0.48, 0.32, 0.22, 0.045), soft), [0.96, 0.97, 0.99])
    # the voice
    for i, h in enumerate(BARS):
        cx = 0.27 + i * 0.085
        paint(cover(capsule(x, y, cx, 0.48 - h * 0.15, cx, 0.48 + h * 0.15, 0.022), soft), [0.10, 0.22, 0.48])
    # the advance: a chevron
    for (a, b) in (((0.70, 0.38), (0.77, 0.48)), ((0.77, 0.48), (0.70, 0.58))):
        paint(cover(capsule(x, y, a[0], a[1], b[0], b[1], 0.018), soft), [0.95, 0.60, 0.12])
    # the next slide peeking underneath
    paint(cover(rrect(x, y, 0.5, 0.80, 0.24, 0.045, 0.02), soft) * 0.55, [0.80, 0.86, 0.96])
    a = down(img, ss)
    out = np.zeros((n, n, 4), np.uint8)
    out[..., :3] = np.round(np.clip(a[..., :3], 0, 1) * 255)
    out[..., 3] = np.round(np.clip(a[..., 3], 0, 1) * 255)
    return out


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    png(out / "menubar.png", menubar(18))
    png(out / "menubar@2x.png", menubar(36))
    iconset = out / "AutoLyrics.iconset"
    iconset.mkdir(exist_ok=True)
    for size in (16, 32, 128, 256, 512):
        png(iconset / f"icon_{size}x{size}.png", app_icon(size))
        png(iconset / f"icon_{size}x{size}@2x.png", app_icon(size * 2))
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out / "AutoLyrics.icns")], check=True)
    shutil.rmtree(iconset)
    png(out / "icon-preview.png", app_icon(512))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
