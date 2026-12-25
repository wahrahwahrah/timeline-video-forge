"""Built-in format presets: ``drone-showreel`` (16:9), ``shorts-vertical`` (9:16), ``product-launch`` (1:1).

A preset fills in the frame geometry and the default look (safe zone, subtitle
style, suggested transition and Ken Burns move) for anything the spec leaves
out.  Presets never mutate clip content: clips stay explicit so that a render
is a pure function of the spec.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List

PRESETS: Dict[str, Dict[str, Any]] = {
    "drone-showreel": {
        "description": "16:9 landscape showreel for drone inspection / aerial footage: wide cinematic frames, bottom captions in a soft dark box, cross-dissolves, slow push-in.",
        "aspect": "16:9",
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "background": "#000000",
        "accent_color": "#38BDF8",
        "safe_zone": {"top": 0.06, "bottom": 0.09, "left": 0.06, "right": 0.06},
        "subtitle": {
            "font_size": 52,
            "margin_v": 104.0,
            "max_cps": 17.0,
            "warn_cps": 12.0,
            "box_color": "#0B1220CC",
            "box_pad": 18.0,
            "box_radius": 12.0,
            "stroke_width": 0.0,
            "stroke_color": "#000000",
            "anchor": "bottom",
            "max_lines": 2,
            "line_spacing": 0.12,
            "fade": 0.0,
        },
        "transition": {"type": "crossfade", "duration": 0.6, "easing": "ease-in-out"},
        "ken_burns": {"from_zoom": 1.0, "to_zoom": 1.12, "easing": "ease-in-out"},
        "endcard": {"background": "#0B1220", "title_size": 96, "subtitle_size": 44, "cta_size": 36},
    },
    "shorts-vertical": {
        "description": "9:16 vertical Shorts / Reels / TikTok format: captions lifted above the platform UI safe zone, bolder type, fast wipes, punchier zoom.",
        "aspect": "9:16",
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "background": "#000000",
        "accent_color": "#FDE047",
        "safe_zone": {"top": 0.10, "bottom": 0.18, "left": 0.06, "right": 0.06},
        "subtitle": {
            "font_size": 66,
            "margin_v": 380.0,
            "max_cps": 15.0,
            "warn_cps": 11.0,
            "box_color": "#000000B3",
            "box_pad": 22.0,
            "box_radius": 14.0,
            "stroke_width": 2.0,
            "stroke_color": "#000000",
            "anchor": "bottom",
            "max_lines": 2,
            "line_spacing": 0.10,
            "fade": 0.0,
        },
        "transition": {"type": "wipe", "direction": "up", "duration": 0.35, "easing": "ease-out"},
        "ken_burns": {"from_zoom": 1.04, "to_zoom": 1.16, "easing": "ease-out"},
        "endcard": {"background": "#0B1220", "title_size": 110, "subtitle_size": 56, "cta_size": 44},
    },
    "product-launch": {
        "description": "1:1 square product launch / social card format: centred headline titles, clean lower captions, gentle fades.",
        "aspect": "1:1",
        "width": 1080,
        "height": 1080,
        "fps": 30.0,
        "background": "#0A0A0B",
        "accent_color": "#A78BFA",
        "safe_zone": {"top": 0.06, "bottom": 0.07, "left": 0.06, "right": 0.06},
        "subtitle": {
            "font_size": 44,
            "margin_v": 92.0,
            "max_cps": 18.0,
            "warn_cps": 13.0,
            "box_color": "#111111D9",
            "box_pad": 16.0,
            "box_radius": 8.0,
            "stroke_width": 0.0,
            "stroke_color": "#000000",
            "anchor": "bottom",
            "max_lines": 2,
            "line_spacing": 0.12,
            "fade": 0.0,
        },
        "transition": {"type": "fade", "duration": 0.4, "easing": "ease-in-out"},
        "ken_burns": {"from_zoom": 1.0, "to_zoom": 1.08, "easing": "ease-out"},
        "endcard": {"background": "#0A0A0B", "title_size": 84, "subtitle_size": 40, "cta_size": 32},
    },
}


def list_presets() -> List[str]:
    return list(PRESETS.keys())


def get_preset(name: str) -> Dict[str, Any]:
    k = (name or "").strip().lower()
    if k not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {list_presets()}")
    return copy.deepcopy(PRESETS[k])


def starter_spec(name: str) -> Dict[str, Any]:
    """A ready-to-render starter timeline for the preset (no external assets needed)."""
    p = get_preset(name)
    tr = p["transition"]
    vertical = name == "shorts-vertical"
    square = name == "product-launch"

    def transition(duration: float | None = None) -> Dict[str, Any]:
        t = dict(tr)
        if duration is not None:
            t["duration"] = duration
        return t

    opening_title = {
        "drone-showreel": "DRONE INSPECTION REEL",
        "shorts-vertical": "BRIDGE CRACKS?\nCHECK FROM THE AIR",
        "product-launch": "NEW PRODUCT",
    }[name]

    return {
        "version": 1,
        "meta": {"title": f"{name} starter", "preset": name},
        "clips": [
            {
                "id": "opening",
                "type": "gradient",
                "colors": ["#0F2027", "#203A43", "#2C5364"],
                "angle": 135,
                "duration": 3.0,
                "transition_in": {"type": "fade", "duration": 0.5},
                "titles": [
                    {"text": opening_title, "position": "center", "start": 0.3, "end": 2.8, "fade_in": 0.3, "fade_out": 0.3},
                ],
            },
            {
                "id": "shot-a",
                "type": "gradient",
                "colors": ["#1E293B", "#334155", "#0EA5E9"],
                "angle": 90,
                "duration": 3.5,
                "transition_in": transition(),
                "titles": [
                    {"text": "Facade & bridge inspection", "position": "top" if vertical else "lower-third", "start": 0.7, "end": 3.0},
                ],
            },
            {
                "id": "shot-b",
                "type": "solid",
                "color": "#111827",
                "duration": 3.0,
                "transition_in": transition(),
                "titles": [
                    {"text": "4K · Orthomosaic · Crack metrology", "position": "center", "start": 0.4, "end": 2.5},
                ],
            },
        ],
        "subtitles": [
            {"start": 3.4, "end": 5.3, "text": "Short captions only."},
            {"start": 6.1, "end": 7.6, "text": "Rendered locally."},
        ],
        "endcard": {
            "duration": 2.5,
            "title": "GET IN TOUCH",
            "subtitle": "hello@example.com",
            "cta": "your.link/here",
            "transition_in": {"type": "fade", "duration": 0.4},
        },
        "audio": None,
    }
