"""Shared fixtures: tiny synthetic assets (image, logo, WAV) and spec helpers."""
from __future__ import annotations

import json
import math
import shutil
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from timeline_video_forge.fonts import discover_font
from timeline_video_forge.schema import parse_timeline_dict

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
CJK_FONT = discover_font(None, "bold").has_cjk


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def write_tone(path: Path, seconds: float = 3.0, sr: int = 16000, freq: float = 220.0) -> Path:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    samples = (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return path


def write_scene(path: Path, width: int = 240, height: int = 160) -> Path:
    """Patterned test image: left half dark, right half bright, coloured corners."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, : width // 2] = (30, 60, 90)
    arr[:, width // 2:] = (200, 180, 100)
    arr[: height // 4, : width // 4] = (255, 0, 0)
    arr[-height // 4:, -width // 4:] = (0, 255, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(path)
    return path


def write_logo(path: Path, width: int = 120, height: int = 40) -> Path:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    px = img.load()
    for x in range(width):
        for y in range(height):
            if 10 < x < width - 10 and 8 < y < height - 8:
                px[x, y] = (56, 189, 248, 255)
    img.save(path)
    return path


def build(spec: dict, base_dir: Path):
    return parse_timeline_dict(spec, base_dir)


def tiny_spec(**overrides) -> dict:
    """A small valid timeline: red solid (1 s) → gradient with fade → endcard. 96x54 @ 8 fps."""
    spec = {
        "version": 1,
        "meta": {"title": "tiny test", "width": 96, "height": 54, "fps": 8},
        "style": {
            "safe_zone": {"top": 0.05, "bottom": 0.12, "left": 0.05, "right": 0.05},
            "subtitle": {"font_size": 12, "margin_v": 8, "box_pad": 3, "box_radius": 2, "stroke_width": 0,
                         "max_lines": 2, "max_cps": 30, "warn_cps": 25, "box_color": "#000000CC"},
        },
        "clips": [
            {"id": "a", "type": "solid", "color": "#C80000", "duration": 1.0},
            {"id": "b", "type": "gradient", "colors": ["#000000", "#FFFFFF"], "angle": 90, "duration": 1.0,
             "transition_in": {"type": "fade", "duration": 0.2}},
        ],
        "subtitles": [{"start": 0.1, "end": 0.9, "text": "hi"}],
    }
    spec.update(overrides)
    return spec


@pytest.fixture
def tiny_spec_factory():
    return tiny_spec


@pytest.fixture
def assets(tmp_path):
    d = tmp_path / "assets"
    d.mkdir()
    write_scene(d / "scene.png")
    write_logo(d / "logo.png")
    write_tone(d / "bgm.wav", seconds=3.0)
    return d


@pytest.fixture
def tiny_tl():
    tl, issues = build(tiny_spec(), Path("."))
    assert not issues, issues
    return tl


def make_tl(tmp_path: Path, spec: dict):
    tl, issues = parse_timeline_dict(spec, tmp_path)
    return tl, issues


@pytest.fixture
def tl_factory(tmp_path):
    def _f(spec: dict):
        return parse_timeline_dict(spec, tmp_path)

    return _f
