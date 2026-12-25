#!/usr/bin/env python3
"""Generate the synthetic demo assets (scenes, logo, BGM) and demo timelines.

Everything is drawn procedurally with Pillow + NumPy and a pure-Python WAV
writer — no external photos, fonts or audio downloads.  Run from the repo root:

    python examples/make_sample.py            # writes examples/assets + examples/demo_*.json

The generated files are committed so ``forge render examples/demo_showreel.json``
works immediately after cloning.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"


# --------------------------------------------------------------------------- painting helpers
def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def linear_gradient(w: int, h: int, stops: list[tuple[float, str]], angle_deg: float = 180.0) -> Image.Image:
    rad = math.radians(angle_deg)
    dx, dy = math.sin(rad), -math.cos(rad)
    xs = (np.arange(w, dtype=np.float32) + 0.5 - w / 2.0)[None, :]
    ys = (np.arange(h, dtype=np.float32) + 0.5 - h / 2.0)[:, None]
    proj = xs * dx + ys * dy
    extent = abs(dx) * w / 2.0 + abs(dy) * h / 2.0
    t = np.clip(proj / max(extent, 1e-6) * 0.5 + 0.5, 0, 1)
    st = sorted([(a, _hex(c)) for a, c in stops])
    ts = np.array([a for a, _ in st], dtype=np.float32)
    out = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        vals = np.array([c[ch] / 255.0 for _, c in st], dtype=np.float32)
        out[..., ch] = np.interp(t, ts, vals)
    return Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")


def add_grain(img: Image.Image, amount: float = 6.0, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32)
    arr += rng.normal(0.0, amount, arr.shape[:2])[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def vignette(img: Image.Image, strength: float = 0.35) -> Image.Image:
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2) / (w / 2)
    ny = (yy - h / 2) / (h / 2)
    r = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
    mask = 1.0 - strength * np.clip((r - 0.45) / 0.55, 0, 1) ** 1.6
    arr = np.asarray(img, dtype=np.float32) * mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def scene_bridge(w: int, h: int) -> Image.Image:
    """Dusk bridge silhouette over water (synthetic aerial-ish scene)."""
    img = linear_gradient(w, h, [(0.0, "#0B1026"), (0.35, "#1E2A4A"), (0.62, "#B4532A"), (0.78, "#F59E0B"), (1.0, "#0B1320")], 180)
    d = ImageDraw.Draw(img, "RGBA")
    # sun glow
    cx, cy = int(w * 0.68), int(h * 0.62)
    for r, a in ((int(h * 0.30), 26), (int(h * 0.20), 42), (int(h * 0.11), 70)):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 196, 120, a))
    # distant ridges
    for k, (base, col) in enumerate([(0.66, (18, 26, 44, 200)), (0.70, (12, 18, 32, 235))]):
        pts = [(0, int(h * base))]
        for i in range(0, w + 40, 40):
            yy = h * base - 0.06 * h * (0.5 + 0.5 * math.sin(i * 0.011 + k * 2.1)) - 0.02 * h * math.sin(i * 0.037 + k)
            pts.append((i, int(yy)))
        pts += [(w, h), (0, h)]
        d.polygon(pts, fill=col)
    # water band
    d.rectangle([0, int(h * 0.72), w, h], fill=(8, 14, 26, 255))
    for i in range(16):
        y = int(h * (0.74 + i * 0.016))
        x0 = int(w * (0.55 + 0.1 * math.sin(i * 1.7)))
        d.line([(x0, y), (x0 + int(w * 0.28), y)], fill=(245, 158, 11, max(10, 70 - i * 4)), width=2)
    # bridge deck
    deck_y = int(h * 0.56)
    d.rectangle([-10, deck_y, w + 10, deck_y + int(h * 0.022)], fill=(14, 18, 28, 255))
    d.line([(-10, deck_y), (w + 10, deck_y)], fill=(251, 191, 36, 90), width=2)
    # pylons + cables
    for px in (0.18, 0.42, 0.66, 0.90):
        x = int(w * px)
        d.rectangle([x - 7, deck_y - int(h * 0.20), x + 7, h * 0.74], fill=(12, 16, 24, 255))
        for side in (-1, 1):
            for j in range(1, 7):
                x2 = x + side * j * int(w * 0.035)
                if 0 <= x2 <= w:
                    d.line([(x, deck_y - int(h * 0.19)), (x2, deck_y)], fill=(160, 170, 185, 110), width=2)
    # deck lamps
    for i in range(9):
        x = int(w * (0.06 + i * 0.11))
        d.ellipse([x - 4, deck_y - 12, x + 4, deck_y - 4], fill=(255, 235, 180, 220))
    img = add_grain(img, 5.0, 11)
    return vignette(img, 0.38)


def scene_wall(w: int, h: int) -> Image.Image:
    """Concrete wall with a diagonal crack, form-tie holes and a survey cross."""
    img = linear_gradient(w, h, [(0.0, "#6E7176"), (0.45, "#8B8E92"), (1.0, "#5D6065")], 160)
    d = ImageDraw.Draw(img, "RGBA")
    # panel joints
    for i in range(1, 4):
        x = int(w * i / 4)
        d.line([(x, 0), (x, h)], fill=(40, 42, 46, 90), width=3)
    d.line([(0, int(h * 0.52)), (w, int(h * 0.52))], fill=(40, 42, 46, 70), width=3)
    # form-tie holes
    for gy in range(2):
        for gx in range(6):
            cx = int(w * (0.08 + gx * 0.168))
            cy = int(h * (0.25 + gy * 0.50))
            d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(38, 40, 44, 200))
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(120, 122, 126, 120), width=2)
    # crack: jagged diagonal polyline
    rng = np.random.default_rng(42)
    pts = []
    x, y = w * 0.20, h * 0.12
    while x < w * 0.86 and y < h * 0.92:
        pts.append((x, y))
        x += rng.uniform(w * 0.018, w * 0.032)
        y += rng.uniform(h * 0.02, h * 0.055) + (h * 0.02 if rng.random() < 0.25 else 0)
    d.line(pts, fill=(22, 23, 26, 235), width=5, joint="curve")
    # hairline branch
    bx, by = pts[len(pts) // 2]
    d.line([(bx, by), (bx + w * 0.10, by - h * 0.05), (bx + w * 0.18, by - h * 0.06)], fill=(30, 31, 34, 200), width=2)
    # moisture streak
    d.polygon([(w * 0.62, 0), (w * 0.68, 0), (w * 0.66, h * 0.36), (w * 0.63, h * 0.30)], fill=(50, 58, 66, 60))
    # survey cross marker
    mx, my = int(w * 0.50), int(h * 0.78)
    d.line([(mx - 18, my), (mx + 18, my)], fill=(56, 189, 248, 220), width=3)
    d.line([(mx, my - 18), (mx, my + 18)], fill=(56, 189, 248, 220), width=3)
    img = add_grain(img, 8.0, 5)
    return vignette(img, 0.30)


def scene_tower(w: int, h: int) -> Image.Image:
    """Portrait facade view for the Shorts preset."""
    img = linear_gradient(w, h, [(0.0, "#0C4A6E"), (0.45, "#38BDF8"), (0.62, "#E0F2FE"), (1.0, "#334155")], 180)
    d = ImageDraw.Draw(img, "RGBA")
    # main tower
    x0, x1 = int(w * 0.22), int(w * 0.80)
    y0, y1 = int(h * 0.16), int(h * 0.88)
    d.rectangle([x0, y0, x1, y1], fill=(24, 34, 50, 255))
    d.rectangle([x0 + 10, y0 + 10, x1 - 10, y1 - 10], outline=(71, 85, 105, 255), width=3)
    cols, rows = 5, 12
    cw = (x1 - x0 - 40) // cols
    rh = (y1 - y0 - 40) // rows
    rng = np.random.default_rng(3)
    for r in range(rows):
        for c in range(cols):
            wx = x0 + 24 + c * cw
            wy = y0 + 24 + r * rh
            lit = rng.random() < 0.28
            col = (253, 224, 71, 230) if lit else (30, 58, 88, 220)
            d.rectangle([wx, wy, wx + cw - 10, wy + rh - 12], fill=col)
    # side block
    d.rectangle([int(w * 0.04), int(h * 0.42), int(w * 0.24), int(h * 0.88)], fill=(15, 23, 42, 255))
    for r in range(7):
        d.rectangle([int(w * 0.07), int(h * 0.46) + r * int(h * 0.055), int(w * 0.21), int(h * 0.46) + r * int(h * 0.055) + int(h * 0.03)],
                    fill=(51, 65, 85, 230))
    # worker on a rope (tiny)
    rx, ry = int(w * 0.86), int(h * 0.34)
    d.line([(rx, 0), (rx, ry - 14)], fill=(226, 232, 240, 200), width=2)
    d.ellipse([rx - 7, ry - 12, rx + 7, ry + 4], fill=(249, 115, 22, 255))
    img = add_grain(img, 5.0, 9)
    return vignette(img, 0.34)


def logo_image(w: int = 420, h: int = 120) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 26, 62, 94], radius=14, fill=(56, 189, 248, 255))
    d.polygon([(20, 66), (34, 44), (48, 66)], fill=(11, 18, 32, 255))
    d.rectangle([28, 66, 40, 78], fill=(11, 18, 32, 255))
    for i, (wd, col) in enumerate([(150, (230, 237, 245, 255)), (108, (148, 163, 184, 255)), (128, (56, 189, 248, 255))]):
        y = 34 + i * 22
        d.rounded_rectangle([78, y, 78 + wd, y + 10], radius=5, fill=col)
    return img


def write_bgm(path: Path, seconds: float = 12.0, sr: int = 32000) -> None:
    """A soft four-chord pad loop (pure NumPy), 16-bit mono WAV."""
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    chords = [
        (110.00, 164.81, 261.63, 329.63),  # Am7
        (87.31, 174.61, 261.63, 349.23),   # Fmaj7
        (130.81, 196.00, 329.63, 493.88),  # Cmaj7
        (98.00, 196.00, 293.66, 493.88),   # G6
    ]
    out = np.zeros(n, dtype=np.float64)
    seg = seconds / len(chords)
    for i, freqs in enumerate(chords):
        a = int(i * seg * sr)
        b = int(min(n, (i + 1) * seg * sr))
        lt = np.arange(b - a) / sr
        env = np.minimum(1.0, lt / 0.6) * np.minimum(1.0, (seg - lt) / 0.6)
        env = np.clip(env, 0, 1) ** 1.5
        for k, f in enumerate(freqs):
            amp = 0.18 / (1 + 0.35 * k)
            out[a:b] += amp * env * (np.sin(2 * math.pi * f * lt) + 0.25 * np.sin(2 * math.pi * 2 * f * lt))
    # gentle arpeggio pulse
    for i in range(int(seconds * 2)):
        a = int(i * 0.5 * sr)
        f = chords[i // 2 % len(chords)][i % 4] * 2
        b = min(n, a + int(0.45 * sr))
        lt = np.arange(b - a) / sr
        out[a:b] += 0.06 * np.exp(-lt * 6) * np.sin(2 * math.pi * f * lt)
    out = out / max(np.max(np.abs(out)), 1e-6) * 0.55
    pcm = (out * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- demo timelines
def demo_showreel() -> dict:
    return {
        "version": 1,
        "meta": {"title": "Bridge & wall inspection — demo showreel", "preset": "drone-showreel"},
        "clips": [
            {"id": "bridge", "type": "image", "source": "assets/scene_bridge.jpg", "duration": 4.0,
             "transition_in": {"type": "fade", "duration": 0.5},
             "ken_burns": {"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.18, "x": 0.58, "y": 0.56}, "easing": "ease-in-out"},
             "titles": [{"text": "Dusk bridge sweep", "position": "lower-third", "start": 0.5, "end": 3.4}]},
            {"id": "wall", "type": "image", "source": "assets/scene_wall.jpg", "duration": 4.0,
             "transition_in": {"type": "crossfade", "duration": 0.6},
             "ken_burns": {"from": {"zoom": 1.06, "x": 0.35, "y": 0.25}, "to": {"zoom": 1.30, "x": 0.62, "y": 0.70}, "easing": "ease-out"},
             "titles": [{"text": "0.5 mm crack · grade B", "position": "top", "start": 0.6, "end": 3.2, "size": 48}]},
            {"id": "data", "type": "gradient", "colors": ["#0B1220", "#1E3A5F", "#0EA5E9"], "angle": 135, "duration": 3.0,
             "transition_in": {"type": "wipe", "duration": 0.5, "direction": "right"},
             "titles": [{"text": "GSD 0.25 mm/px\nGrade B ±0.10 mm", "position": "center", "subtext": "measured, not guessed", "start": 0.5, "end": 2.6}]},
        ],
        "subtitles": [
            {"start": 0.6, "end": 3.4, "text": "교량 하부와 외벽을 드론으로 점검합니다."},
            {"start": 3.8, "end": 7.2, "text": "균열 폭은 보정값과 신뢰구간을 함께 적습니다."},
            {"start": 7.3, "end": 10.2, "text": "모든 수치는 감사 로그와 함께 재현됩니다."},
        ],
        "endcard": {"duration": 2.5, "title": "DRONE INSPECTION", "subtitle": "bridge · facade · crack metrology",
                    "cta": "your.link/contact", "logo": "assets/logo.png",
                    "transition_in": {"type": "fade", "duration": 0.4}},
        "audio": {"bgm": "assets/bgm.wav", "volume": 0.8, "fade_in": 0.6, "fade_out": 1.2, "loop": True},
    }


def demo_shorts() -> dict:
    return {
        "version": 1,
        "meta": {"title": "Crack check — Shorts demo", "preset": "shorts-vertical"},
        "clips": [
            {"id": "hook", "type": "image", "source": "assets/scene_tower.jpg", "duration": 3.0,
             "transition_in": {"type": "fade", "duration": 0.3},
             "ken_burns": {"from": {"zoom": 1.05, "x": 0.5, "y": 0.35}, "to": {"zoom": 1.22, "x": 0.5, "y": 0.45}, "easing": "ease-out"},
             "titles": [{"text": "외벽 균열,\n눈으로 보이시나요?", "position": "top", "start": 0.2, "end": 2.6}]},
            {"id": "wall", "type": "image", "source": "assets/scene_wall.jpg", "duration": 3.6,
             "transition_in": {"type": "wipe", "duration": 0.35, "direction": "up"},
             "ken_burns": {"from": {"zoom": 1.25, "x": 0.40, "y": 0.30}, "to": {"zoom": 1.38, "x": 0.58, "y": 0.62}, "easing": "ease-in-out"},
             "titles": [{"text": "0.5 mm", "position": "top", "start": 0.5, "end": 3.0}]},
            {"id": "end", "type": "gradient", "colors": ["#0B1220", "#0EA5E9"], "angle": 180, "duration": 2.2,
             "transition_in": {"type": "wipe", "duration": 0.35, "direction": "up"},
             "titles": [{"text": "지금 점검받으세요", "position": "center"}]},
        ],
        "subtitles": [
            {"start": 0.4, "end": 2.7, "text": "드론으로 5분 만에 확인합니다"},
            {"start": 3.5, "end": 6.2, "text": "균열 폭 0.5 mm, 등급 B"},
            {"start": 6.3, "end": 8.0, "text": "프로필 링크로 문의하세요"},
        ],
        "audio": {"bgm": "assets/bgm.wav", "volume": 0.7, "fade_in": 0.3, "fade_out": 0.8, "loop": True},
    }


def demo_product() -> dict:
    return {
        "version": 1,
        "meta": {"title": "Launch — square demo", "preset": "product-launch"},
        "clips": [
            {"id": "hero", "type": "gradient", "colors": ["#111827", "#4C1D95", "#A78BFA"], "angle": 135, "duration": 3.0,
             "transition_in": {"type": "fade", "duration": 0.4},
             "titles": [{"text": "Launch Day", "subtext": "a new inspection pipeline", "position": "center"}]},
            {"id": "detail", "type": "image", "source": "assets/scene_wall.jpg", "duration": 3.2,
             "transition_in": {"type": "crossfade", "duration": 0.5},
             "ken_burns": {"from": {"zoom": 1.1, "x": 0.45, "y": 0.4}, "to": {"zoom": 1.25, "x": 0.55, "y": 0.55}, "easing": "ease-in-out"},
             "titles": [{"text": "±0.1 mm precision", "position": "lower-third"}]},
            {"id": "cta", "type": "gradient", "colors": ["#0A0A0B", "#1E1B4B"], "angle": 180, "duration": 2.6,
             "transition_in": {"type": "fade", "duration": 0.4},
             "titles": [{"text": "Available now", "position": "center"}]},
        ],
        "subtitles": [
            {"start": 0.4, "end": 2.7, "text": "Meet the inspection pipeline."},
            {"start": 3.4, "end": 5.9, "text": "Crack widths with honest error bars."},
            {"start": 6.1, "end": 7.85, "text": "Links in the description."},
        ],
        "audio": {"bgm": "assets/bgm.wav", "volume": 0.65, "fade_in": 0.4, "fade_out": 1.0, "loop": True},
    }


def demo_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HTML data-clip timeline demo</title>
</head>
<body>
<div data-title="HTML data-clip timeline demo" data-preset="drone-showreel"
     data-bgm="assets/bgm.wav" data-bgm-volume="0.7" data-bgm-fade-in="0.5" data-bgm-fade-out="1.0">
  <section data-clip="image" data-id="bridge" data-src="assets/scene_bridge.jpg" data-duration="3.5"
           data-transition-in="fade:0.5" data-ken-burns="1.0,0.5,0.5;1.15,0.56,0.54;ease-in-out"
           data-title="Bridge sweep" data-title-position="lower-third" data-title-start="0.4" data-title-end="3.0">
    <p data-subtitle data-start="0.4" data-end="3.2">HTML markup becomes one timeline spec.</p>
  </section>
  <section data-clip="image" data-id="wall" data-src="assets/scene_wall.jpg" data-duration="3.5"
           data-transition-in="crossfade:0.5" data-ken-burns="1.05,0.4,0.3;1.25,0.6,0.65;ease-out"
           data-title="Crack 0.5 mm" data-title-position="top" data-title-start="0.5" data-title-end="3.0">
    <p data-subtitle data-start="3.4" data-end="6.0">Relative times inside each clip.</p>
  </section>
  <section data-clip="endcard" data-id="endcard" data-duration="2.5" data-title="THANK YOU"
           data-subtitle="your.link/contact" data-logo="assets/logo.png" data-transition-in="fade:0.4"></section>
</div>
</body>
</html>
"""


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    scene_bridge(1280, 720).save(ASSETS / "scene_bridge.jpg", "JPEG", quality=86, optimize=True)
    scene_wall(1280, 720).save(ASSETS / "scene_wall.jpg", "JPEG", quality=86, optimize=True)
    scene_tower(720, 1280).save(ASSETS / "scene_tower.jpg", "JPEG", quality=86, optimize=True)
    logo_image().save(ASSETS / "logo.png", "PNG", optimize=True)
    write_bgm(ASSETS / "bgm.wav", seconds=12.0)
    (HERE / "demo_showreel.json").write_text(json.dumps(demo_showreel(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "demo_shorts.json").write_text(json.dumps(demo_shorts(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "demo_product.json").write_text(json.dumps(demo_product(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "demo_html.html").write_text(demo_html(), encoding="utf-8")
    for p in sorted(ASSETS.iterdir()):
        print(f"wrote {p.relative_to(HERE.parent)}  ({p.stat().st_size / 1024:.0f} KB)")
    for name in ("demo_showreel.json", "demo_shorts.json", "demo_product.json", "demo_html.html"):
        print(f"wrote examples/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
