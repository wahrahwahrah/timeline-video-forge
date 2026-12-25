"""Declarative timeline specification: ``timeline.json`` and HTML ``data-clip`` markup.

Two equivalent input syntaxes are normalized into one :class:`Timeline`:

* **JSON** (``timeline.json``) — ``meta``, ``style``, ``clips``, ``subtitles``,
  optional ``endcard`` shorthand and ``audio``.
* **HTML** — any element carrying ``data-clip="<type>"`` is a clip; nested
  ``<p data-subtitle>`` / ``<p data-title>`` elements become subtitles / title
  blocks; root attributes (``data-width``, ``data-fps``, ``data-preset``,
  ``data-bgm`` ...) define the frame and audio.

The loader never raises on bad *content*: it returns ``(timeline, issues)`` so
that ``forge validate`` can report every problem at once.  ``load_timeline_strict``
raises :class:`SpecError` for render paths that need a valid spec.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from html.parser import HTMLParser

from .easing import EASING_NAMES
from .presets import PRESETS, get_preset
from .util import is_number, is_valid_color, parse_color

SPEC_VERSION = 1
SCENE_TYPES = ("image", "solid", "gradient", "video", "endcard")
TRANSITION_TYPES = ("fade", "crossfade", "wipe")
TRANSITION_ALIASES = {
    "dissolve": "crossfade",
    "cross-dissolve": "crossfade",
    "cross_dissolve": "crossfade",
    "crossfade": "crossfade",
    "x-fade": "crossfade",
}
WIPE_DIRECTIONS = ("left", "right", "up", "down")
TITLE_POSITIONS = ("center", "top", "bottom", "lower-third", "custom")
ANCHORS = ("bottom", "top", "center")
ALIGNS = ("left", "center", "right")
FITS = ("cover", "contain", "stretch")

MAX_DIMENSION = 8192
MIN_DIMENSION = 16


# --------------------------------------------------------------------------- issues
def make_issue(code: str, message: str, severity: str = "error", **extra: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {"code": code, "severity": severity, "message": message}
    for k, v in extra.items():
        if v is not None:
            d[k] = v
    return d


class SpecError(ValueError):
    """Raised by ``load_timeline_strict`` when the spec has error-level issues."""

    def __init__(self, issues: List[Dict[str, Any]], source: Optional[str] = None):
        self.issues = issues
        self.source = source
        msgs = [f"[{i['code']}] {i['message']}" for i in issues if i.get("severity") == "error"]
        head = f"invalid timeline spec{f' ({source})' if source else ''}: {len(msgs)} error(s)"
        super().__init__(head + ("\n  " + "\n  ".join(msgs) if msgs else ""))


# --------------------------------------------------------------------------- data model
@dataclass
class KenBurns:
    from_zoom: float = 1.0
    from_x: float = 0.5
    from_y: float = 0.5
    to_zoom: float = 1.0
    to_x: float = 0.5
    to_y: float = 0.5
    easing: str = "ease-in-out"

    def is_identity(self) -> bool:
        return (abs(self.from_zoom - 1.0) < 1e-9 and abs(self.to_zoom - 1.0) < 1e-9
                and abs(self.from_x - 0.5) < 1e-9 and abs(self.to_x - 0.5) < 1e-9
                and abs(self.from_y - 0.5) < 1e-9 and abs(self.to_y - 0.5) < 1e-9)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "from": {"zoom": self.from_zoom, "x": self.from_x, "y": self.from_y},
            "to": {"zoom": self.to_zoom, "x": self.to_x, "y": self.to_y},
            "easing": self.easing,
        }

    def to_flat(self) -> Dict[str, Any]:
        return {
            "from_zoom": self.from_zoom, "from_x": self.from_x, "from_y": self.from_y,
            "to_zoom": self.to_zoom, "to_x": self.to_x, "to_y": self.to_y, "easing": self.easing,
        }


@dataclass
class Transition:
    type: str = "fade"  # fade | crossfade | wipe
    duration: float = 0.5
    direction: str = "right"  # wipe only: direction the wipe edge travels
    easing: str = "ease-in-out"

    @property
    def overlaps_previous(self) -> bool:
        return self.type in ("crossfade", "wipe")

    def to_dict(self) -> Dict[str, Any]:
        d = {"type": self.type, "duration": self.duration, "easing": self.easing}
        if self.type == "wipe":
            d["direction"] = self.direction
        return d


@dataclass
class TitleBlock:
    text: str
    start: float = 0.0  # relative to the clip start (seconds)
    end: float = 0.0
    position: str = "center"
    x: Optional[float] = None  # custom position: block centre as a fraction of the frame
    y: Optional[float] = None
    size: Optional[float] = None  # px font size (None -> derived from frame height)
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: float = 0.0
    align: str = "center"
    max_width: Optional[float] = None  # fraction of frame width
    fade_in: float = 0.0
    fade_out: float = 0.0
    box_color: Optional[str] = None
    box_pad: float = 0.0
    box_radius: float = 0.0
    subtext: Optional[str] = None
    subtext_size: Optional[float] = None

    def to_dict(self, clip_duration: Optional[float] = None) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "text": self.text, "start": self.start, "end": self.end, "position": self.position,
            "color": self.color, "stroke_color": self.stroke_color, "stroke_width": self.stroke_width,
            "align": self.align, "fade_in": self.fade_in, "fade_out": self.fade_out,
        }
        if self.x is not None:
            d["x"] = self.x
        if self.y is not None:
            d["y"] = self.y
        if self.size is not None:
            d["size"] = self.size
        if self.max_width is not None:
            d["max_width"] = self.max_width
        if self.box_color is not None:
            d["box_color"] = self.box_color
            d["box_pad"] = self.box_pad
            d["box_radius"] = self.box_radius
        if self.subtext is not None:
            d["subtext"] = self.subtext
            if self.subtext_size is not None:
                d["subtext_size"] = self.subtext_size
        return d


@dataclass
class Clip:
    id: str
    type: str
    start: float = 0.0
    duration: float = 0.0
    auto_start: bool = False
    source: Optional[str] = None
    source_path: Optional[Path] = None
    color: Optional[str] = None
    colors: Optional[List[str]] = None
    stops: Optional[List[Dict[str, Any]]] = None
    angle: float = 180.0
    fit: str = "cover"
    ken_burns: KenBurns = field(default_factory=KenBurns)
    ken_burns_explicit: bool = False
    transition_in: Optional[Transition] = None
    titles: List[TitleBlock] = field(default_factory=list)
    # endcard-only fields
    title: Optional[str] = None
    subtitle: Optional[str] = None
    cta: Optional[str] = None
    logo: Optional[str] = None
    logo_path: Optional[Path] = None
    logo_scale: float = 1.0
    logo_height: Optional[float] = None  # fraction of frame height (None -> derived)
    background_colors: Optional[List[str]] = None
    background_angle: float = 180.0
    title_size: Optional[float] = None
    subtitle_size: Optional[float] = None
    cta_size: Optional[float] = None

    @property
    def end(self) -> float:
        return self.start + self.duration

    def is_active(self, t: float, eps: float = 1e-9) -> bool:
        return self.start - eps <= t < self.end - eps

    def overlap_in_duration(self) -> float:
        tr = self.transition_in
        return tr.duration if (tr is not None and tr.overlaps_previous) else 0.0

    def gradient_stops(self) -> List[Tuple[float, str]]:
        if self.stops:
            return [(float(s["at"]), str(s["color"])) for s in self.stops]
        cols = self.colors or []
        if len(cols) == 1:
            return [(0.0, cols[0]), (1.0, cols[0])]
        n = len(cols)
        return [(i / (n - 1), c) for i, c in enumerate(cols)]

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"id": self.id, "type": self.type, "start": self.start, "duration": self.duration}
        if self.type in ("image", "video"):
            d["source"] = self.source
            d["fit"] = self.fit
        if self.type in ("image", "video") and not self.ken_burns.is_identity():
            d["ken_burns"] = self.ken_burns.to_dict()
        if self.type == "solid":
            d["color"] = self.color
        if self.type == "gradient":
            d["colors"] = list(self.colors or [])
            d["angle"] = self.angle
            if self.stops:
                d["stops"] = [dict(s) for s in self.stops]
        if self.type == "endcard":
            d["title"] = self.title
            d["subtitle"] = self.subtitle
            d["cta"] = self.cta
            if self.logo:
                d["logo"] = self.logo
                d["logo_scale"] = self.logo_scale
            if self.logo_height is not None:
                d["logo_height"] = self.logo_height
            if self.background_colors:
                d["background_colors"] = list(self.background_colors)
                d["background_angle"] = self.background_angle
            elif self.color:
                d["color"] = self.color
            if self.title_size is not None:
                d["title_size"] = self.title_size
            if self.subtitle_size is not None:
                d["subtitle_size"] = self.subtitle_size
            if self.cta_size is not None:
                d["cta_size"] = self.cta_size
        if self.transition_in is not None:
            d["transition_in"] = self.transition_in.to_dict()
        if self.titles:
            d["titles"] = [t.to_dict() for t in self.titles]
        return d


@dataclass
class Subtitle:
    index: int
    start: float
    end: float
    text: str
    style: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"start": self.start, "end": self.end, "text": self.text}
        if self.style:
            d["style"] = dict(self.style)
        return d


@dataclass
class AudioTrack:
    bgm: str
    bgm_path: Optional[Path] = None
    volume: float = 1.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    start: float = 0.0
    loop: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {"bgm": self.bgm, "volume": self.volume, "fade_in": self.fade_in,
                "fade_out": self.fade_out, "start": self.start, "loop": self.loop}


@dataclass
class SafeZone:
    top: float = 0.05
    bottom: float = 0.05
    left: float = 0.05
    right: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return {"top": self.top, "bottom": self.bottom, "left": self.left, "right": self.right}

    def rect(self, width: int, height: int) -> Tuple[float, float, float, float]:
        return (self.left * width, self.top * height, width - self.right * width, height - self.bottom * height)


@dataclass
class SubtitleStyle:
    font: Optional[str] = None
    font_weight: str = "bold"
    font_size: int = 52
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: float = 0.0
    box_color: Optional[str] = "#000000B0"
    box_pad: float = 16.0
    box_radius: float = 10.0
    anchor: str = "bottom"
    margin_v: float = 96.0
    align: str = "center"
    max_lines: int = 2
    line_spacing: float = 0.12
    max_cps: float = 17.0
    warn_cps: float = 12.0
    fade: float = 0.0
    uppercase: bool = False
    min_font_scale: float = 0.55

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: Dict[str, Any], base: Optional["SubtitleStyle"] = None) -> "SubtitleStyle":
        src = base.to_dict() if base is not None else {}
        src.update({k: v for k, v in d.items() if v is not None and k in cls.__dataclass_fields__})
        # font_size must stay an int
        src["font_size"] = int(round(float(src.get("font_size", 52))))
        return cls(**{k: src[k] for k in cls.__dataclass_fields__ if k in src})


STYLE_SUBTITLE_KEYS = set(SubtitleStyle.__dataclass_fields__.keys())


@dataclass
class Style:
    font: Optional[str] = None
    accent_color: str = "#38BDF8"
    subtitle: SubtitleStyle = field(default_factory=SubtitleStyle)
    safe_zone: SafeZone = field(default_factory=SafeZone)

    def to_dict(self) -> Dict[str, Any]:
        return {"font": self.font, "accent_color": self.accent_color,
                "subtitle": self.subtitle.to_dict(), "safe_zone": self.safe_zone.to_dict()}


@dataclass
class Timeline:
    version: int = SPEC_VERSION
    title: str = "Untitled"
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    background: str = "#000000"
    preset: Optional[str] = None
    style: Style = field(default_factory=Style)
    clips: List[Clip] = field(default_factory=list)
    subtitles: List[Subtitle] = field(default_factory=list)
    audio: Optional[AudioTrack] = None
    base_dir: Path = field(default_factory=lambda: Path("."))
    source_path: Optional[Path] = None
    source_format: str = "json"
    issues: List[Dict[str, Any]] = field(default_factory=list)  # load-time issues (non-fatal)

    # ------------------------------------------------------------- derived values
    @property
    def duration(self) -> float:
        return max((c.end for c in self.clips), default=0.0)

    @property
    def frame_count(self) -> int:
        return max(1, int(round(self.duration * self.fps)))

    @property
    def output_size(self) -> Tuple[int, int]:
        """Frame size padded to even dimensions (required by yuv420p / libx264)."""
        return (self.width + (self.width % 2), self.height + (self.height % 2))

    @property
    def size_is_odd(self) -> bool:
        return self.width % 2 == 1 or self.height % 2 == 1

    def clip_by_id(self, clip_id: str) -> Optional[Clip]:
        for c in self.clips:
            if c.id == clip_id:
                return c
        return None

    def active_clips(self, t: float) -> List[Clip]:
        return [c for c in self.clips if c.is_active(t)]

    def subtitle_style_for(self, sub: Subtitle) -> SubtitleStyle:
        """Effective style of one subtitle: timeline style merged with per-subtitle overrides."""
        if not sub.style:
            return self.style.subtitle
        return merge_subtitle_style(self.style.subtitle, sub.style)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "meta": {"title": self.title, "width": self.width, "height": self.height,
                     "fps": self.fps, "background": self.background, "preset": self.preset},
            "style": self.style.to_dict(),
            "clips": [c.to_dict() for c in self.clips],
            "subtitles": [s.to_dict() for s in self.subtitles],
            "audio": self.audio.to_dict() if self.audio is not None else None,
        }


SUBTITLE_STYLE_ALIASES = {
    "size": "font_size", "fontsize": "font_size", "size_px": "font_size",
    "box": "box_color", "bg": "box_color", "background": "box_color",
    "pad": "box_pad", "radius": "box_radius", "stroke": "stroke_color",
    "weight": "font_weight", "max_width": "max_lines_unused",
}


def _normalize_subtitle_overrides(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if k in ("box", "background") and isinstance(v, dict):
            if "color" in v:
                out["box_color"] = v["color"]
            if "pad" in v:
                out["box_pad"] = v["pad"]
            if "radius" in v:
                out["box_radius"] = v["radius"]
            continue
        key = SUBTITLE_STYLE_ALIASES.get(k, k)
        if key in STYLE_SUBTITLE_KEYS:
            out[key] = v
    return out


def merge_subtitle_style(base: SubtitleStyle, overrides: Dict[str, Any]) -> SubtitleStyle:
    norm = _normalize_subtitle_overrides(overrides or {})
    merged = base.to_dict()
    merged.update(norm)
    merged["font_size"] = int(round(float(merged["font_size"])))
    if norm.get("box") is None and "box_color" in norm and norm["box_color"] in (None, "none"):
        merged["box_color"] = None
    return SubtitleStyle(**{k: merged[k] for k in SubtitleStyle.__dataclass_fields__ if k in merged})


# --------------------------------------------------------------------------- parsing helpers
def _num(v: Any) -> Optional[float]:
    if is_number(v):
        return float(v)
    return None


def _parse_color_field(v: Any, name: str, issues: List[Dict[str, Any]], where: str, severity: str = "error") -> Optional[str]:
    if v is None:
        return None
    if not isinstance(v, str) or not is_valid_color(v):
        issues.append(make_issue("E_SCHEMA", f"{where}: '{name}' is not a valid color ({v!r})", severity=severity, field=name))
        return None
    return v.strip()


def _parse_transition(v: Any, issues: List[Dict[str, Any]], where: str) -> Optional[Transition]:
    if v is None:
        return None
    if isinstance(v, str):
        parts = [p.strip() for p in v.split(":")]
        if parts[0].lower() in ("none", "cut", ""):
            return None
        d: Dict[str, Any] = {"type": parts[0]}
        if len(parts) > 1 and parts[1]:
            try:
                d["duration"] = float(parts[1].rstrip("s"))
            except ValueError:
                issues.append(make_issue("E_SCHEMA", f"{where}: transition duration {parts[1]!r} is not a number"))
        if len(parts) > 2 and parts[2]:
            d["direction"] = parts[2]
        if len(parts) > 3 and parts[3]:
            d["easing"] = parts[3]
        v = d
    if not isinstance(v, dict):
        issues.append(make_issue("E_SCHEMA", f"{where}: transition must be an object or 'type:duration' string"))
        return None
    t_raw = str(v.get("type", "fade")).strip().lower()
    t_raw = TRANSITION_ALIASES.get(t_raw, t_raw)
    if t_raw in ("none", "cut"):
        return None
    if t_raw not in TRANSITION_TYPES:
        issues.append(make_issue("E_TRANSITION", f"{where}: unknown transition type {v.get('type')!r}; choose from {list(TRANSITION_TYPES)}"))
        return None
    dur = _num(v.get("duration", 0.5))
    if dur is None:
        issues.append(make_issue("E_TRANSITION", f"{where}: transition duration must be a number"))
        dur = 0.5
    direction = str(v.get("direction", "right")).lower()
    if t_raw == "wipe" and direction not in WIPE_DIRECTIONS:
        issues.append(make_issue("E_TRANSITION", f"{where}: wipe direction {direction!r} not in {list(WIPE_DIRECTIONS)}"))
        direction = "right"
    easing = str(v.get("easing", "ease-in-out")).lower()
    if easing not in EASING_NAMES:
        issues.append(make_issue("E_SCHEMA", f"{where}: unknown easing {easing!r}"))
        easing = "ease-in-out"
    return Transition(type=t_raw, duration=float(dur), direction=direction, easing=easing)


def _parse_ken_burns(v: Any, issues: List[Dict[str, Any]], where: str) -> Tuple[Optional[KenBurns], bool]:
    if v is None:
        return None, False
    if isinstance(v, str):
        # "z0,x0,y0;z1,x1,y1[;easing]"
        parts = [p.strip() for p in v.split(";") if p.strip()]
        d: Dict[str, Any] = {}
        if len(parts) >= 1:
            a = [p.strip() for p in parts[0].split(",")]
            if len(a) == 3:
                d["from"] = {"zoom": a[0], "x": a[1], "y": a[2]}
        if len(parts) >= 2:
            b = [p.strip() for p in parts[1].split(",")]
            if len(b) == 3:
                d["to"] = {"zoom": b[0], "x": b[1], "y": b[2]}
            elif len(b) == 1 and not re.match(r"^-?\d", b[0]):
                d["easing"] = b[0]
        if len(parts) >= 3:
            d["easing"] = parts[2]
        v = d
    if not isinstance(v, dict):
        issues.append(make_issue("E_SCHEMA", f"{where}: ken_burns must be an object"))
        return None, False

    def take(side: str, flat_prefix: str, dflt: Tuple[float, float, float]) -> Tuple[float, float, float]:
        node = v.get(side)
        if isinstance(node, dict):
            z = node.get("zoom", dflt[0]); x = node.get("x", dflt[1]); y = node.get("y", dflt[2])
        else:
            z = v.get(flat_prefix + "_zoom", dflt[0])
            x = v.get(flat_prefix + "_x", dflt[1])
            y = v.get(flat_prefix + "_y", dflt[2])
        vals = []
        for name, raw, dv in (("zoom", z, dflt[0]), ("x", x, dflt[1]), ("y", y, dflt[2])):
            try:
                val = float(raw)
            except (TypeError, ValueError):
                issues.append(make_issue("E_SCHEMA", f"{where}: ken_burns {side}.{name} is not a number ({raw!r})"))
                val = dv
            if not math.isfinite(val):
                issues.append(make_issue("E_SCHEMA", f"{where}: ken_burns {side}.{name} must be finite"))
                val = dv
            vals.append(val)
        return vals[0], vals[1], vals[2]

    fz, fx, fy = take("from", "from", (1.0, 0.5, 0.5))
    tz, tx, ty = take("to", "to", (fz, fx, fy))
    easing = str(v.get("easing", "ease-in-out")).lower()
    if easing not in EASING_NAMES:
        issues.append(make_issue("E_SCHEMA", f"{where}: unknown easing {easing!r} in ken_burns"))
        easing = "ease-in-out"
    kb = KenBurns(fz, fx, fy, tz, tx, ty, easing)
    if kb.from_zoom < 1.0 - 1e-9 or kb.to_zoom < 1.0 - 1e-9:
        issues.append(make_issue("E_KEN_BURNS", f"{where}: ken_burns zoom must be >= 1.0 (got {kb.from_zoom:g} -> {kb.to_zoom:g})", clip_id=where))
    if not all(-0.001 <= q <= 1.001 for q in (kb.from_x, kb.to_x, kb.from_y, kb.to_y)):
        issues.append(make_issue("E_KEN_BURNS", f"{where}: ken_burns centre x/y must be within [0, 1]"))
    return kb, True


def _parse_titles(v: Any, clip_duration: float, issues: List[Dict[str, Any]], where: str) -> List[TitleBlock]:
    if v is None:
        return []
    if isinstance(v, dict):
        v = [v]
    if not isinstance(v, list):
        issues.append(make_issue("E_SCHEMA", f"{where}: 'titles' must be a list"))
        return []
    out: List[TitleBlock] = []
    for i, raw in enumerate(v):
        if isinstance(raw, str):
            raw = {"text": raw}
        if not isinstance(raw, dict):
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}] must be an object or string"))
            continue
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].text must be a non-empty string"))
            continue
        pos = str(raw.get("position", "center")).lower()
        if pos not in TITLE_POSITIONS:
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].position {pos!r} not in {list(TITLE_POSITIONS)}"))
            pos = "center"
        start = _num(raw.get("start", 0.0))
        end = _num(raw.get("end", clip_duration if clip_duration > 0 else 0.0))
        if start is None or end is None:
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}] start/end must be numbers"))
            start = start or 0.0
            end = end if end is not None else (clip_duration if clip_duration > 0 else 0.0)
        size = _num(raw.get("size", raw.get("font_size"))) if raw.get("size", raw.get("font_size")) is not None else None
        if size is not None and (size < 6 or size > 4000):
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].size out of range (6..4000 px): {size}"))
        align = str(raw.get("align", "center")).lower()
        if align not in ALIGNS:
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].align {align!r} not in {list(ALIGNS)}"))
            align = "center"
        color = _parse_color_field(raw.get("color", "#FFFFFF"), f"titles[{i}].color", issues, where) or "#FFFFFF"
        stroke_color = _parse_color_field(raw.get("stroke_color", "#000000"), f"titles[{i}].stroke_color", issues, where) or "#000000"
        stroke_width = _num(raw.get("stroke_width", 0.0)) or 0.0
        max_width = _num(raw.get("max_width")) if raw.get("max_width") is not None else None
        if max_width is not None and not (0.1 <= max_width <= 1.0):
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].max_width is a fraction of frame width in [0.1, 1.0]"))
            max_width = None
        box_color = _parse_color_field(raw.get("box_color", raw.get("box") if isinstance(raw.get("box"), str) else None), f"titles[{i}].box_color", issues, where)
        box_pad = _num(raw.get("box_pad", 0.0)) or 0.0
        box_radius = _num(raw.get("box_radius", 0.0)) or 0.0
        fade_in = _num(raw.get("fade_in", 0.0)) or 0.0
        fade_out = _num(raw.get("fade_out", 0.0)) or 0.0
        if fade_in < 0 or fade_out < 0:
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}] fade_in/fade_out must be >= 0"))
            fade_in = max(0.0, fade_in); fade_out = max(0.0, fade_out)
        x = _num(raw.get("x")) if raw.get("x") is not None else None
        y = _num(raw.get("y")) if raw.get("y") is not None else None
        if pos == "custom" and (x is None or y is None):
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}] with position 'custom' needs x and y (0..1)"))
            pos = "center"
        subtext = raw.get("subtext")
        if subtext is not None and not isinstance(subtext, str):
            issues.append(make_issue("E_SCHEMA", f"{where}: titles[{i}].subtext must be a string"))
            subtext = None
        subtext_size = _num(raw.get("subtext_size")) if raw.get("subtext_size") is not None else None
        out.append(TitleBlock(
            text=text, start=float(start), end=float(end), position=pos, x=x, y=y, size=size, color=color,
            stroke_color=stroke_color, stroke_width=float(stroke_width), align=align, max_width=max_width,
            fade_in=float(fade_in), fade_out=float(fade_out), box_color=box_color, box_pad=float(box_pad),
            box_radius=float(box_radius), subtext=subtext, subtext_size=subtext_size,
        ))
    return out


def _parse_gradient_fields(raw: Dict[str, Any], issues: List[Dict[str, Any]], where: str,
                           colors_key: str = "colors") -> Tuple[Optional[List[str]], Optional[List[Dict[str, Any]]], Optional[float]]:
    colors_v = raw.get(colors_key)
    stops_v = raw.get("stops")
    colors: Optional[List[str]] = None
    stops: Optional[List[Dict[str, Any]]] = None
    if stops_v is not None:
        if not isinstance(stops_v, list) or len(stops_v) < 2:
            issues.append(make_issue("E_SCHEMA", f"{where}: 'stops' must be a list of at least 2 {{at, color}} objects"))
        else:
            stops = []
            for i, s in enumerate(stops_v):
                if not isinstance(s, dict) or not isinstance(s.get("color"), str) or not is_valid_color(s.get("color")):
                    issues.append(make_issue("E_SCHEMA", f"{where}: stops[{i}] needs a valid 'color'"))
                    continue
                at = s.get("at", i / (len(stops_v) - 1))
                at_f = _num(at)
                if at_f is None or not (0.0 <= at_f <= 1.0):
                    issues.append(make_issue("E_SCHEMA", f"{where}: stops[{i}].at must be within [0, 1]"))
                    at_f = 0.5
                stops.append({"at": float(at_f), "color": s["color"]})
            if len(stops) < 2:
                stops = None
            else:
                stops.sort(key=lambda s: s["at"])
    if colors_v is not None:
        if isinstance(colors_v, str):
            colors_v = [c.strip() for c in re.split(r"[,;]", colors_v) if c.strip()]
        if not isinstance(colors_v, list) or len(colors_v) < 2:
            issues.append(make_issue("E_SCHEMA", f"{where}: '{colors_key}' must list at least 2 colors"))
        else:
            good: List[str] = []
            for i, c in enumerate(colors_v):
                if not isinstance(c, str) or not is_valid_color(c):
                    issues.append(make_issue("E_SCHEMA", f"{where}: '{colors_key}'[{i}] is not a valid color ({c!r})"))
                else:
                    good.append(c.strip())
            if len(good) >= 2:
                colors = good
    angle = _num(raw.get("angle", 180.0))
    if angle is None:
        issues.append(make_issue("E_SCHEMA", f"{where}: gradient 'angle' must be a number (degrees, CSS convention: 0 = to top, 90 = to right, 180 = to bottom)"))
        angle = 180.0
    return colors, stops, float(angle)


def _resolve_rel(base_dir: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _reject_remote(raw: str, issues: List[Dict[str, Any]], where: str, field_name: str) -> bool:
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) and not raw.lower().startswith("file://"):
        issues.append(make_issue(
            "E_REMOTE_ASSET",
            f"{where}: '{field_name}' points to a remote URL ({raw}); download it first — the renderer is offline and deterministic",
            field=field_name))
        return True
    return False


def _parse_duration_field(raw: Any) -> Optional[float]:
    if is_number(raw):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return float(raw.strip().rstrip("s"))
        except ValueError:
            return None
    return None


def _validate_subtitle_overrides(raw: Dict[str, Any], base: SubtitleStyle, where: str,
                                 sub_index: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Normalize + validate a per-subtitle style override block; returns (clean_overrides, issues)."""
    issues: List[Dict[str, Any]] = []
    norm = _normalize_subtitle_overrides(raw)
    clean: Dict[str, Any] = {}
    for key, val in norm.items():
        if key in ("font_size", "box_pad", "box_radius", "margin_v", "stroke_width", "line_spacing", "max_cps",
                   "warn_cps", "fade", "min_font_scale"):
            if not is_number(val) or float(val) < 0:
                issues.append(make_issue("E_SCHEMA", f"{where}.{key} must be a non-negative number (got {val!r})", subtitle_index=sub_index))
                continue
            clean[key] = int(round(float(val))) if key == "font_size" else float(val)
        elif key == "max_lines":
            if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 6):
                issues.append(make_issue("E_SCHEMA", f"{where}.max_lines must be an integer 1..6 (got {val!r})", subtitle_index=sub_index))
                continue
            clean[key] = val
        elif key == "anchor":
            if str(val).lower() not in ANCHORS:
                issues.append(make_issue("E_SCHEMA", f"{where}.anchor must be one of {list(ANCHORS)} (got {val!r})", subtitle_index=sub_index))
                continue
            clean[key] = str(val).lower()
        elif key == "align":
            if str(val).lower() not in ALIGNS:
                issues.append(make_issue("E_SCHEMA", f"{where}.align must be one of {list(ALIGNS)} (got {val!r})", subtitle_index=sub_index))
                continue
            clean[key] = str(val).lower()
        elif key in ("color", "stroke_color"):
            if not isinstance(val, str) or not is_valid_color(val):
                issues.append(make_issue("E_SCHEMA", f"{where}.{key} is not a valid color ({val!r})", subtitle_index=sub_index))
                continue
            clean[key] = val
        elif key == "box_color":
            if val is None or (isinstance(val, str) and val.lower() in ("none", "transparent")):
                clean[key] = None
            elif isinstance(val, str) and is_valid_color(val):
                clean[key] = val
            else:
                issues.append(make_issue("E_SCHEMA", f"{where}.box_color is not a valid color ({val!r})", subtitle_index=sub_index))
        elif key == "font_weight":
            if str(val).lower() not in ("regular", "bold"):
                issues.append(make_issue("E_SCHEMA", f"{where}.font_weight must be 'regular' or 'bold' (got {val!r})", subtitle_index=sub_index))
                continue
            clean[key] = str(val).lower()
        elif key == "uppercase":
            clean[key] = bool(val)
        elif key == "font":
            if val is not None and not isinstance(val, str):
                issues.append(make_issue("E_SCHEMA", f"{where}.font must be a string path", subtitle_index=sub_index))
                continue
            clean[key] = val
    try:
        merged = merge_subtitle_style(base, clean)
        if not (8 <= merged.font_size <= 2000):
            raise ValueError(f"font_size {merged.font_size} is outside 8..2000 px")
    except Exception as exc:
        issues.append(make_issue("E_SCHEMA", f"{where} cannot be applied: {exc}", subtitle_index=sub_index))
        return {}, issues
    return clean, issues


# --------------------------------------------------------------------------- JSON -> Timeline
def parse_timeline_dict(data: Any, base_dir: Path, source_path: Optional[Path] = None,
                        source_format: str = "json") -> Tuple[Optional[Timeline], List[Dict[str, Any]]]:
    issues: List[Dict[str, Any]] = []
    base_dir = Path(base_dir)
    if not isinstance(data, dict):
        issues.append(make_issue("E_SCHEMA", "timeline spec must be a JSON object at the top level"))
        return None, issues

    meta_in = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    if "meta" in data and not isinstance(data.get("meta"), dict):
        issues.append(make_issue("E_SCHEMA", "'meta' must be an object"))

    preset_name: Optional[str] = None
    preset_cfg: Dict[str, Any] = {}
    if data.get("preset") is not None and meta_in.get("preset") is None:
        meta_in = dict(meta_in); meta_in["preset"] = data.get("preset")
    if meta_in.get("preset") is not None:
        pn = str(meta_in["preset"]).strip().lower()
        if pn not in PRESETS:
            issues.append(make_issue("E_SCHEMA", f"unknown preset {meta_in['preset']!r}; choose from {list(PRESETS)}", field="meta.preset"))
        else:
            preset_name = pn
            preset_cfg = get_preset(pn)

    # ---- geometry
    def geo(key: str, default: int) -> int:
        v = meta_in.get(key)
        if v is None and preset_cfg:
            v = preset_cfg.get(key)
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != int(v):
            issues.append(make_issue("E_SCHEMA", f"meta.{key} must be an integer (got {v!r})", field=f"meta.{key}"))
            return default
        iv = int(v)
        if not (MIN_DIMENSION <= iv <= MAX_DIMENSION):
            issues.append(make_issue("E_RESOLUTION", f"meta.{key}={iv} is outside the supported range {MIN_DIMENSION}..{MAX_DIMENSION}", field=f"meta.{key}"))
            return max(MIN_DIMENSION, min(MAX_DIMENSION, iv))
        return iv

    width = geo("width", 1920)
    height = geo("height", 1080)

    fps_raw = meta_in.get("fps", preset_cfg.get("fps", 30.0) if preset_cfg else 30.0)
    fps = _num(fps_raw)
    if fps is None or fps <= 0 or fps > 240:
        issues.append(make_issue("E_SCHEMA", f"meta.fps must be a number in (0, 240] (got {fps_raw!r})", field="meta.fps"))
        fps = 30.0
    fps = float(fps)

    title = meta_in.get("title", "Untitled")
    if not isinstance(title, str):
        issues.append(make_issue("E_SCHEMA", "meta.title must be a string"))
        title = str(title)

    background = _parse_color_field(meta_in.get("background", preset_cfg.get("background", "#000000")),
                                    "meta.background", issues, "meta") or "#000000"

    # ---- style
    spec_style = data.get("style") if isinstance(data.get("style"), dict) else {}
    if "style" in data and not isinstance(data.get("style"), dict):
        issues.append(make_issue("E_SCHEMA", "'style' must be an object"))
    accent = _parse_color_field(spec_style.get("accent_color", preset_cfg.get("accent_color", "#38BDF8")),
                                "style.accent_color", issues, "style") or "#38BDF8"

    # safe zone: defaults -> preset -> spec
    sz_in = spec_style.get("safe_zone") if isinstance(spec_style.get("safe_zone"), dict) else {}
    sz_map: Dict[str, float] = {"top": 0.05, "bottom": 0.05, "left": 0.05, "right": 0.05}
    for k, v in (preset_cfg.get("safe_zone") or {}).items():
        sz_map[k] = float(v)
    for k, v in sz_in.items():
        if k not in sz_map:
            issues.append(make_issue("E_SCHEMA", f"style.safe_zone.{k} is not a safe-zone edge (top/bottom/left/right)"))
            continue
        fv = _num(v)
        if fv is None or not (0.0 <= fv < 0.5):
            issues.append(make_issue("E_SCHEMA", f"style.safe_zone.{k} must be a fraction in [0, 0.5) (got {v!r})"))
            continue
        sz_map[k] = float(fv)
    if sz_map["left"] + sz_map["right"] >= 0.95 or sz_map["top"] + sz_map["bottom"] >= 0.95:
        issues.append(make_issue("E_SCHEMA", "style.safe_zone margins leave no drawable area"))
    safe_zone = SafeZone(**sz_map)

    # subtitle style defaults from geometry, then preset, then spec
    sub_defaults: Dict[str, Any] = {
        "font_size": int(round(height * 0.048)), "margin_v": float(round(height * 0.09)),
        "box_pad": float(round(height * 0.015)), "box_radius": float(round(height * 0.008)),
        "max_cps": 17.0, "warn_cps": 12.0,
    }
    sub_merged: Dict[str, Any] = dict(sub_defaults)
    for k, v in (preset_cfg.get("subtitle") or {}).items():
        sub_merged[k] = v
    sub_in = spec_style.get("subtitle") if isinstance(spec_style.get("subtitle"), dict) else {}
    sub_in_norm = _normalize_subtitle_overrides(sub_in)
    sub_merged.update(sub_in_norm)
    sub_style = _build_subtitle_style(sub_merged, issues, "style.subtitle")
    font_explicit = spec_style.get("font") or sub_style.font
    if font_explicit is not None and not isinstance(font_explicit, str):
        issues.append(make_issue("E_SCHEMA", "style.font must be a path/family string"))
        font_explicit = None
    sub_style.font = font_explicit

    style = Style(font=font_explicit, accent_color=accent, subtitle=sub_style, safe_zone=safe_zone)

    # ---- clips (+ optional top-level endcard shorthand appended)
    raw_clips = data.get("clips")
    if raw_clips is None:
        raw_clips = []
    if not isinstance(raw_clips, list):
        issues.append(make_issue("E_SCHEMA", "'clips' must be a list"))
        raw_clips = []
    clips: List[Clip] = []
    cursor = 0.0
    seen_ids: Dict[str, int] = {}

    def make_clip(raw: Any, idx: int, default_id: str) -> Optional[Clip]:
        nonlocal cursor
        if not isinstance(raw, dict):
            issues.append(make_issue("E_SCHEMA", f"clips[{idx}] must be an object"))
            return None
        ctype = raw.get("type", raw.get("clip"))
        if ctype is None:
            issues.append(make_issue("E_SCHEMA", f"clips[{idx}]: missing required 'type'", clip_id=raw.get("id")))
            return None
        ctype = str(ctype).strip().lower()
        if ctype not in SCENE_TYPES:
            issues.append(make_issue("E_SCHEMA", f"clips[{idx}]: unknown clip type {raw.get('type')!r}; choose from {list(SCENE_TYPES)}", clip_id=raw.get("id")))
            return None
        cid = raw.get("id")
        if cid is None:
            cid = default_id
        if not isinstance(cid, str) or not cid.strip():
            issues.append(make_issue("E_SCHEMA", f"clips[{idx}]: id must be a non-empty string"))
            cid = default_id
        cid = cid.strip()
        if cid in seen_ids:
            issues.append(make_issue("E_DUPLICATE_ID", f"clips[{idx}]: duplicate clip id {cid!r} (also used by clips[{seen_ids[cid]}])", clip_id=cid))
            cid = f"{cid}-{idx}"
        seen_ids[cid] = idx

        where = f"clip {cid!r}"
        # duration
        dur_raw = raw.get("duration")
        if dur_raw is None:
            issues.append(make_issue("E_CLIP_DURATION", f"{where}: missing required 'duration' (seconds)", clip_id=cid))
            dur = 0.0
        else:
            dv = _parse_duration_field(dur_raw)
            if dv is None or not math.isfinite(dv):
                issues.append(make_issue("E_CLIP_DURATION", f"{where}: duration must be a number of seconds (got {dur_raw!r})", clip_id=cid))
                dv = 0.0
            dur = float(dv)
            if dur <= 0:
                issues.append(make_issue("E_CLIP_DURATION", f"{where}: duration must be > 0 s (got {dur:g}) — a zero-length clip would contribute no frames", clip_id=cid))
                dur = 0.0

        # transition in
        where_tr = where
        tr = _parse_transition(raw.get("transition_in", raw.get("transition")), issues, where_tr)
        overlap = tr.duration if (tr is not None and tr.overlaps_previous) else 0.0

        # start
        if raw.get("start") is None:
            start = max(0.0, cursor - overlap)
            auto = True
        else:
            sv = _num(raw.get("start"))
            if sv is None:
                issues.append(make_issue("E_SCHEMA", f"{where}: start must be a number of seconds", clip_id=cid))
                sv = max(0.0, cursor - overlap)
            start = float(sv)
            auto = False
            if start < -1e-9:
                issues.append(make_issue("E_CLIP_RANGE", f"{where}: start must be >= 0 (got {start:g})", clip_id=cid))

        clip = Clip(id=cid, type=ctype, start=start, duration=dur, auto_start=auto, transition_in=tr)
        cursor = start + dur

        # common fields
        fit = str(raw.get("fit", "cover")).lower()
        if fit not in FITS:
            issues.append(make_issue("E_SCHEMA", f"{where}: fit {fit!r} not in {list(FITS)}", clip_id=cid))
            fit = "cover"
        clip.fit = fit

        kb, kb_explicit = _parse_ken_burns(raw.get("ken_burns", raw.get("kenburns")), issues, where)
        if kb is not None:
            clip.ken_burns = kb
            clip.ken_burns_explicit = kb_explicit

        clip.titles = _parse_titles(raw.get("titles", raw.get("title_blocks")), dur, issues, where)
        # single-title shorthand
        if raw.get("title") is not None and ctype != "endcard":
            t_raw = raw.get("title")
            if isinstance(t_raw, dict):
                block = _parse_titles([t_raw], dur, issues, where)
                clip.titles.extend(block)
            elif isinstance(t_raw, str) and t_raw.strip():
                clip.titles.extend(_parse_titles([{"text": t_raw, "position": raw.get("title_position", "center"),
                                                   "size": raw.get("title_size"),
                                                   "start": raw.get("title_start", 0.0),
                                                   "end": raw.get("title_end", dur)}], dur, issues, where))

        # type specific
        if ctype in ("image", "video"):
            src = raw.get("source", raw.get("src"))
            if not isinstance(src, str) or not src.strip():
                issues.append(make_issue("E_MISSING_ASSET", f"{where}: '{ctype}' clip needs a 'source' path", clip_id=cid))
            else:
                src = src.strip()
                if not _reject_remote(src, issues, where, "source"):
                    clip.source = src
                    clip.source_path = _resolve_rel(base_dir, src)
        elif ctype == "solid":
            col = _parse_color_field(raw.get("color", "#000000"), "color", issues, where)
            if col is None:
                issues.append(make_issue("E_SCHEMA", f"{where}: solid clip needs a 'color'", clip_id=cid))
                col = "#000000"
            clip.color = col
        elif ctype == "gradient":
            colors, stops, angle = _parse_gradient_fields(raw, issues, where)
            if colors is None and stops is None:
                colors = ["#0F2027", "#2C5364"]
            clip.colors, clip.stops, clip.angle = colors, stops, angle
        elif ctype == "endcard":
            ttl = raw.get("title", raw.get("heading"))
            sub = raw.get("subtitle", raw.get("subtext"))
            cta = raw.get("cta", raw.get("link"))
            if ttl is not None and not isinstance(ttl, str):
                issues.append(make_issue("E_SCHEMA", f"{where}: endcard title must be a string", clip_id=cid)); ttl = str(ttl)
            if sub is not None and not isinstance(sub, str):
                issues.append(make_issue("E_SCHEMA", f"{where}: endcard subtitle must be a string", clip_id=cid)); sub = str(sub)
            if cta is not None and not isinstance(cta, str):
                issues.append(make_issue("E_SCHEMA", f"{where}: endcard cta must be a string", clip_id=cid)); cta = str(cta)
            if not any(x and x.strip() for x in (ttl, sub, cta)):
                issues.append(make_issue("E_ENDCARD_EMPTY", f"{where}: endcard has no title, subtitle or cta text", clip_id=cid))
            clip.title, clip.subtitle, clip.cta = ttl, sub, cta
            logo = raw.get("logo")
            if logo is not None:
                if not isinstance(logo, str) or not logo.strip():
                    issues.append(make_issue("E_SCHEMA", f"{where}: endcard logo must be a path string", clip_id=cid))
                elif not _reject_remote(logo, issues, where, "logo"):
                    clip.logo = logo.strip()
                    clip.logo_path = _resolve_rel(base_dir, logo.strip())
            ec = preset_cfg.get("endcard") or {}
            bg_colors, bg_stops, bg_angle = _parse_gradient_fields({"colors": raw.get("background_colors"), "stops": raw.get("background_stops"),
                                                                     "angle": raw.get("background_angle", 180.0)}, issues, where, colors_key="colors") \
                if (raw.get("background_colors") or raw.get("background_stops")) else (None, None, None)
            clip.background_colors = bg_colors
            clip.background_angle = bg_angle if bg_angle is not None else 180.0
            if bg_colors:
                clip.color = None
            else:
                default_bg = ec.get("background", "#0B1220")
                clip.color = _parse_color_field(raw.get("color", raw.get("background", default_bg)), "color", issues, where) or default_bg
            clip.title_size = _num(raw.get("title_size")) if raw.get("title_size") is not None else None
            clip.subtitle_size = _num(raw.get("subtitle_size")) if raw.get("subtitle_size") is not None else None
            clip.cta_size = _num(raw.get("cta_size")) if raw.get("cta_size") is not None else None
            clip.logo_height = _num(raw.get("logo_height")) if raw.get("logo_height") is not None else None
            clip.logo_scale = _num(raw.get("logo_scale", 1.0)) or 1.0
            clip._preset_endcard = dict(ec) if ec else None  # type: ignore[attr-defined]
        return clip

    for i, raw in enumerate(raw_clips):
        c = make_clip(raw, i, f"clip-{i + 1}")
        if c is not None:
            clips.append(c)

    # top-level endcard shorthand
    ec_raw = data.get("endcard")
    if ec_raw is not None:
        if isinstance(ec_raw, dict):
            ec_merged = dict(ec_raw)
            ec_merged.setdefault("type", "endcard")
            ec_merged.setdefault("id", "endcard")
            c = make_clip(ec_merged, len(clips), "endcard")
            if c is not None:
                clips.append(c)
        else:
            issues.append(make_issue("E_SCHEMA", "'endcard' must be an object"))

    if not clips and not any(i["code"] in ("E_SCHEMA",) and "clips" in i["message"] for i in issues):
        issues.append(make_issue("E_NO_CLIPS", "the timeline has no clips — add at least one scene to 'clips'"))

    # ---- subtitles
    subs: List[Subtitle] = []
    raw_subs = data.get("subtitles", [])
    if raw_subs is None:
        raw_subs = []
    if not isinstance(raw_subs, list):
        issues.append(make_issue("E_SCHEMA", "'subtitles' must be a list"))
        raw_subs = []
    for i, rs in enumerate(raw_subs):
        if isinstance(rs, str):
            issues.append(make_issue("E_SCHEMA", f"subtitles[{i}] must be an object with start/end/text"))
            continue
        if not isinstance(rs, dict):
            issues.append(make_issue("E_SCHEMA", f"subtitles[{i}] must be an object"))
            continue
        text = rs.get("text")
        if not isinstance(text, str) or not text.strip():
            issues.append(make_issue("E_SCHEMA", f"subtitles[{i}]: 'text' must be a non-empty string", subtitle_index=i))
            continue
        st = _num(rs.get("start")); en = _num(rs.get("end"))
        if st is None or en is None:
            issues.append(make_issue("E_SCHEMA", f"subtitles[{i}]: 'start' and 'end' must be numbers (seconds)", subtitle_index=i))
            continue
        st_raw = rs.get("style")
        st_style: Dict[str, Any] = {}
        if st_raw is not None:
            if not isinstance(st_raw, dict):
                issues.append(make_issue("E_SCHEMA", f"subtitles[{i}].style must be an object", subtitle_index=i))
            else:
                st_style, st_issues = _validate_subtitle_overrides(st_raw, sub_style, f"subtitles[{i}].style", i)
                issues.extend(st_issues)
        subs.append(Subtitle(index=i, start=float(st), end=float(en), text=text, style=st_style))

    # ---- audio
    audio: Optional[AudioTrack] = None
    a_raw = data.get("audio")
    if a_raw is not None:
        if isinstance(a_raw, str):
            a_raw = {"bgm": a_raw}
        if not isinstance(a_raw, dict):
            issues.append(make_issue("E_SCHEMA", "'audio' must be an object or a path string"))
        else:
            bgm = a_raw.get("bgm", a_raw.get("source", a_raw.get("path")))
            if bgm is not None and not (isinstance(bgm, str) and bgm.strip()):
                issues.append(make_issue("E_SCHEMA", "audio.bgm must be a path string"))
                bgm = None
            vol = _num(a_raw.get("volume", 1.0))
            if vol is None or not (0.0 <= vol <= 2.0):
                issues.append(make_issue("E_SCHEMA", f"audio.volume must be in [0, 2] (got {a_raw.get('volume')!r})"))
                vol = 1.0
            fi = _num(a_raw.get("fade_in", 0.0)) or 0.0
            fo = _num(a_raw.get("fade_out", 0.0)) or 0.0
            astart = _num(a_raw.get("start", 0.0)) or 0.0
            if fi < 0 or fo < 0 or astart < 0:
                issues.append(make_issue("E_SCHEMA", "audio.fade_in, fade_out and start must be >= 0"))
                fi = max(0.0, fi); fo = max(0.0, fo); astart = max(0.0, astart)
            loop = bool(a_raw.get("loop", True))
            if bgm is not None and not _reject_remote(str(bgm).strip(), issues, "audio", "bgm"):
                audio = AudioTrack(bgm=str(bgm).strip(), bgm_path=_resolve_rel(base_dir, str(bgm).strip()),
                                   volume=float(vol), fade_in=float(fi), fade_out=float(fo), start=float(astart), loop=loop)

    tl = Timeline(version=int(data.get("version", SPEC_VERSION) or SPEC_VERSION), title=title, width=width, height=height,
                  fps=fps, background=background, preset=preset_name, style=style, clips=clips, subtitles=subs,
                  audio=audio, base_dir=base_dir, source_path=source_path, source_format=source_format, issues=list(issues))
    return tl, issues


def _build_subtitle_style(d: Dict[str, Any], issues: List[Dict[str, Any]], where: str) -> SubtitleStyle:
    out: Dict[str, Any] = {}
    defaults = SubtitleStyle().to_dict()
    for k, v in d.items():
        if k not in STYLE_SUBTITLE_KEYS or v is None:
            continue
        out[k] = v
    # validate numeric fields
    for key in ("font_size",):
        if key in out:
            try:
                fv = float(out[key])
                if not math.isfinite(fv) or fv < 8 or fv > 2000:
                    raise ValueError
                out[key] = int(round(fv))
            except (TypeError, ValueError):
                issues.append(make_issue("E_SCHEMA", f"{where}.{key} must be a font size in px (8..2000), got {out[key]!r}"))
                out.pop(key)
    for key in ("stroke_width", "box_pad", "box_radius", "margin_v", "line_spacing", "max_cps", "warn_cps", "fade", "min_font_scale"):
        if key in out:
            fv = out[key]
            if not is_number(fv) or float(fv) < 0:
                issues.append(make_issue("E_SCHEMA", f"{where}.{key} must be a non-negative number, got {fv!r}"))
                out.pop(key)
            else:
                out[key] = float(fv)
    if "max_lines" in out:
        ml = out["max_lines"]
        if isinstance(ml, bool) or not isinstance(ml, int) or not (1 <= ml <= 6):
            issues.append(make_issue("E_SCHEMA", f"{where}.max_lines must be an integer 1..6, got {ml!r}"))
            out.pop("max_lines")
    if "anchor" in out and str(out["anchor"]).lower() not in ANCHORS:
        issues.append(make_issue("E_SCHEMA", f"{where}.anchor must be one of {list(ANCHORS)}, got {out['anchor']!r}"))
        out.pop("anchor")
    else:
        if "anchor" in out:
            out["anchor"] = str(out["anchor"]).lower()
    if "align" in out and str(out["align"]).lower() not in ALIGNS:
        issues.append(make_issue("E_SCHEMA", f"{where}.align must be one of {list(ALIGNS)}, got {out['align']!r}"))
        out.pop("align")
    else:
        if "align" in out:
            out["align"] = str(out["align"]).lower()
    for key in ("color", "stroke_color"):
        if key in out:
            col = _parse_color_field(out[key], f"{where}.{key}", issues, where) or defaults[key]
            out[key] = col
    if "box_color" in out:
        bc = out["box_color"]
        if bc is None or (isinstance(bc, str) and bc.lower() in ("none", "transparent")):
            out["box_color"] = None
        elif not isinstance(bc, str) or not is_valid_color(bc):
            issues.append(make_issue("E_SCHEMA", f"{where}.box_color is not a valid color ({bc!r})"))
            out.pop("box_color")
    if "uppercase" in out:
        out["uppercase"] = bool(out["uppercase"])
    if "font" in out and out["font"] is not None and not isinstance(out["font"], str):
        issues.append(make_issue("E_SCHEMA", f"{where}.font must be a string path"))
        out.pop("font")
    src = SubtitleStyle().to_dict()
    src.update(out)
    if src["warn_cps"] > src["max_cps"]:
        issues.append(make_issue("E_SCHEMA", f"{where}.warn_cps ({src['warn_cps']:g}) must not exceed max_cps ({src['max_cps']:g})"))
    return SubtitleStyle(**{k: src[k] for k in SubtitleStyle.__dataclass_fields__ if k in src})


# --------------------------------------------------------------------------- HTML -> Timeline
class _HtmlClipCollector(HTMLParser):
    """Collect root attributes, clip elements and nested subtitle/title elements."""

    ROOT_ATTRS = ("title", "width", "height", "fps", "preset", "background", "bgm", "bgm-volume", "bgm-fade-in",
                  "bgm-fade-out", "bgm-start", "bgm-loop", "safe", "font", "subtitle-size", "subtitle-color",
                  "subtitle-box", "subtitle-margin-v", "subtitle-max-cps", "subtitle-anchor", "accent-color")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root_attrs: Dict[str, str] = {}
        self.clips: List[Dict[str, Any]] = []
        self._stack: List[Dict[str, Any]] = []
        self._capture: Optional[Dict[str, Any]] = None  # element whose text we collect
        self._capture_depth = 0
        self._clip_depth = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        a = {k.lower(): ("" if v is None else v) for k, v in attrs}
        data = {k[5:]: v for k, v in a.items() if k.startswith("data-")}
        if "clip" in data:
            c: Dict[str, Any] = {"type": data.pop("clip"), "attrs": data, "children": [], "_tag": tag}
            self.clips.append(c)
            self._stack.append(c)
            self._clip_depth += 1
            return
        if self._capture is not None:
            if tag == "br":
                self._capture["text"] += "\n"
                return
            self._capture_depth += 1
            return
        # root-level attributes: only outside clips and only on elements that are not clips
        if not self._stack:
            for k in self.ROOT_ATTRS:
                dk = "data-" + k
                if dk in a and k not in self.root_attrs:
                    self.root_attrs[k] = a[dk]
        # A nested data-title / data-subtitle element opens a text capture;
        # data-title on a top-level (non-clip) element is the root title metadata.
        is_text_node = "subtitle" in data or ("title" in data and bool(self._stack))
        if is_text_node:
            kind = "subtitle" if "subtitle" in data else "title"
            data.pop("subtitle", None); data.pop("title", None)
            node = {"kind": kind, "attrs": data, "text": ""}
            if self._stack:
                self._stack[-1]["children"].append(node)
            else:
                self.clips.append({"type": "__orphan__", "attrs": {}, "children": [node], "_tag": "orphan"})
            self._capture = node
            self._capture_depth = 1

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "br":
            if self._capture is not None:
                self._capture["text"] += "\n"
            return
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._capture is not None:
            self._capture_depth -= 1
            if self._capture_depth <= 0:
                self._capture["text"] = self._capture["text"].strip()
                self._capture = None
            return
        if self._stack and self._stack[-1].get("_tag") == tag:
            self._stack.pop()
            self._clip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._capture["text"] += data


def _html_float(s: Optional[str]) -> Optional[float]:
    if s is None or str(s).strip() == "":
        return None
    try:
        return float(str(s).strip().rstrip("s"))
    except ValueError:
        return None


def _html_bool(s: Optional[str], default: bool = True) -> bool:
    if s is None:
        return default
    return str(s).strip().lower() not in ("0", "false", "no", "off")


def parse_timeline_html(text: str, base_dir: Path, source_path: Optional[Path] = None) -> Tuple[Optional[Timeline], List[Dict[str, Any]]]:
    """Parse HTML markup containing ``data-clip`` scenes into the same model as the JSON syntax."""
    issues: List[Dict[str, Any]] = []
    parser = _HtmlClipCollector()
    try:
        parser.feed(text)
        parser.close()
    except Exception as exc:
        issues.append(make_issue("E_HTML_PARSE", f"could not parse HTML timeline: {exc}"))
        return None, issues
    ra = parser.root_attrs
    meta: Dict[str, Any] = {}
    if ra.get("title"):
        meta["title"] = ra["title"]
    for key in ("width", "height"):
        if ra.get(key):
            fv = _html_float(ra[key])
            if fv is not None:
                meta[key] = fv
    if ra.get("fps"):
        fv = _html_float(ra["fps"])
        if fv is not None:
            meta["fps"] = fv
    if ra.get("preset"):
        meta["preset"] = ra["preset"]
    if ra.get("background"):
        meta["background"] = ra["background"]

    style: Dict[str, Any] = {}
    if ra.get("font"):
        style["font"] = ra["font"]
    if ra.get("accent-color"):
        style["accent_color"] = ra["accent-color"]
    if ra.get("safe"):
        parts = [p.strip() for p in ra["safe"].split(",")]
        if len(parts) == 4:
            try:
                style["safe_zone"] = {"top": float(parts[0]), "bottom": float(parts[1]), "left": float(parts[2]), "right": float(parts[3])}
            except ValueError:
                issues.append(make_issue("E_SCHEMA", f"data-safe={ra['safe']!r} must be 'top,bottom,left,right' fractions"))
        else:
            issues.append(make_issue("E_SCHEMA", f"data-safe={ra['safe']!r} must be 'top,bottom,left,right' fractions"))
    sub_style: Dict[str, Any] = {}
    if ra.get("subtitle-size"):
        sub_style["font_size"] = _html_float(ra["subtitle-size"])
    if ra.get("subtitle-color"):
        sub_style["color"] = ra["subtitle-color"]
    if ra.get("subtitle-box"):
        sub_style["box_color"] = ra["subtitle-box"]
    if ra.get("subtitle-margin-v"):
        sub_style["margin_v"] = _html_float(ra["subtitle-margin-v"])
    if ra.get("subtitle-max-cps"):
        sub_style["max_cps"] = _html_float(ra["subtitle-max-cps"])
    if ra.get("subtitle-anchor"):
        sub_style["anchor"] = ra["subtitle-anchor"]
    if sub_style:
        style["subtitle"] = {k: v for k, v in sub_style.items() if v is not None}

    clips_in: List[Dict[str, Any]] = []
    subs_out: List[Dict[str, Any]] = []
    clip_idx = 0
    for c in parser.clips:
        if c["type"] == "__orphan__":
            for node in c["children"]:
                if node["kind"] == "subtitle":
                    a = node["attrs"]
                    subs_out.append({"start": _html_float(a.get("start", "0")), "end": _html_float(a.get("end", "0")),
                                     "text": node["text"]})
            continue
        ctype = str(c["type"]).strip().lower()
        a = c["attrs"]
        clip_idx += 1
        clip: Dict[str, Any] = {"type": ctype, "id": a.get("id", f"clip-{clip_idx}")}
        if a.get("start") not in (None, ""):
            clip["start"] = _html_float(a.get("start"))
        if a.get("duration") not in (None, ""):
            clip["duration"] = _html_float(a.get("duration"))
        if a.get("src"):
            clip["source"] = a["src"]
        if a.get("fit"):
            clip["fit"] = a["fit"]
        if a.get("color"):
            clip["color"] = a["color"]
        if a.get("colors"):
            clip["colors"] = [x.strip() for x in re.split(r"[,;|]", a["colors"]) if x.strip()]
        if a.get("angle"):
            clip["angle"] = _html_float(a.get("angle"))
        if a.get("ken-burns"):
            kb_str = a["ken-burns"]
            if a.get("easing"):
                kb_str = kb_str + ";" + a["easing"]
            clip["ken_burns"] = kb_str
        elif a.get("easing") and ctype in ("image", "video"):
            clip["ken_burns"] = {"easing": a["easing"]}
        if a.get("transition-in"):
            clip["transition_in"] = a["transition-in"]
        if ctype == "endcard":
            if a.get("title"):
                clip["title"] = a["title"]
            if a.get("subtitle"):
                clip["subtitle"] = a["subtitle"]
            if a.get("cta"):
                clip["cta"] = a["cta"]
            if a.get("logo"):
                clip["logo"] = a["logo"]
            if a.get("background-colors"):
                clip["background_colors"] = [x.strip() for x in re.split(r"[,;|]", a["background-colors"]) if x.strip()]
            if a.get("background") and not a.get("color"):
                clip["color"] = a["background"]
            for k in ("title_size", "subtitle_size", "cta_size", "logo_height", "logo_scale"):
                ak = k.replace("_", "-")
                if a.get(ak):
                    clip[k] = _html_float(a[ak])
        titles: List[Dict[str, Any]] = []
        if ctype != "endcard" and a.get("title"):
            titles.append({
                "text": a["title"], "position": a.get("title-position", "center"),
                "size": _html_float(a.get("title-size")), "color": a.get("title-color", "#FFFFFF"),
                "start": _html_float(a.get("title-start")) if a.get("title-start") else 0.0,
                "end": _html_float(a.get("title-end")) if a.get("title-end") else clip.get("duration"),
                "fade_in": _html_float(a.get("title-fade-in")) or 0.0,
                "fade_out": _html_float(a.get("title-fade-out")) or 0.0,
            })
        for node in c["children"]:
            na = node["attrs"]
            if node["kind"] == "title":
                tb = {
                    "text": node["text"], "position": na.get("position", "center"),
                    "size": _html_float(na.get("size")), "color": na.get("color", "#FFFFFF"),
                    "start": _html_float(na.get("start")) if na.get("start") else 0.0,
                    "end": _html_float(na.get("end")) if na.get("end") else clip.get("duration"),
                    "fade_in": _html_float(na.get("fade-in")) or 0.0,
                    "fade_out": _html_float(na.get("fade-out")) or 0.0,
                }
                if na.get("align"):
                    tb["align"] = na["align"]
                if na.get("box"):
                    tb["box_color"] = na["box"]
                titles.append({k: v for k, v in tb.items() if v is not None})
            else:  # subtitle
                st = _html_float(na.get("start", "0")) or 0.0
                en = _html_float(na.get("end", "0")) or 0.0
                absolute = _html_bool(na.get("absolute"), False)
                cstart = clip.get("start")
                sub: Dict[str, Any] = {"text": node["text"], "start": st if absolute else None, "end": en if absolute else None}
                sub["_rel_start"] = st
                sub["_rel_end"] = en
                sub["_clip_id"] = clip.get("id")
                sub["_absolute"] = absolute
                if na.get("size"):
                    sub.setdefault("style", {})["font_size"] = _html_float(na["size"])
                if na.get("color"):
                    sub.setdefault("style", {})["color"] = na["color"]
                if na.get("anchor"):
                    sub.setdefault("style", {})["anchor"] = na["anchor"]
                if na.get("position") and na["position"] in ANCHORS:
                    sub.setdefault("style", {})["anchor"] = na["position"]
                subs_out.append(sub)
        if titles:
            clip["titles"] = titles
        clips_in.append(clip)

    data: Dict[str, Any] = {"version": SPEC_VERSION, "meta": meta, "clips": clips_in}
    if style:
        data["style"] = style
    # resolve relative subtitle times after auto-start has been computed by the JSON parser
    rel_subs = [s for s in subs_out if s.get("_rel_start") is not None]
    abs_subs = [s for s in subs_out if s.get("start") is not None]
    data["subtitles"] = abs_subs
    if "bgm" in ra:
        audio: Dict[str, Any] = {"bgm": ra["bgm"]}
        if ra.get("bgm-volume"):
            audio["volume"] = _html_float(ra["bgm-volume"])
        if ra.get("bgm-fade-in"):
            audio["fade_in"] = _html_float(ra["bgm-fade-in"])
        if ra.get("bgm-fade-out"):
            audio["fade_out"] = _html_float(ra["bgm-fade-out"])
        if ra.get("bgm-start"):
            audio["start"] = _html_float(ra["bgm-start"])
        if ra.get("bgm-loop") is not None:
            audio["loop"] = _html_bool(ra["bgm-loop"], True)
        data["audio"] = audio

    tl, parse_issues = parse_timeline_dict(data, base_dir, source_path=source_path, source_format="html")
    if tl is not None and rel_subs:
        for s in rel_subs:
            cid = s["_clip_id"]
            clip = tl.clip_by_id(cid)
            base = clip.start if clip is not None else 0.0
            sub = Subtitle(index=0, start=base + s["_rel_start"], end=base + s["_rel_end"],
                           text=s["text"], style=s.get("style", {}))
            tl.subtitles.append(sub)
        tl.subtitles.sort(key=lambda x: (x.start, x.end))
        for i, sub in enumerate(tl.subtitles):
            sub.index = i
    issues = list(parse_issues or [])
    if tl is not None:
        tl.issues = list(issues)
    return tl, issues


# --------------------------------------------------------------------------- public loaders
def load_timeline(path: str | Path) -> Tuple[Optional[Timeline], List[Dict[str, Any]]]:
    """Load a timeline from ``.json`` or ``.html``. Returns ``(timeline_or_None, issues)``."""
    p = Path(path).expanduser()
    p_abs = p.resolve()
    if not p.exists():
        return None, [make_issue("E_SPEC_NOT_FOUND", f"timeline file not found: {path}")]
    if p.is_dir():
        return None, [make_issue("E_SPEC_NOT_FOUND", f"timeline path is a directory: {path}")]
    try:
        text = p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        return None, [make_issue("E_SPEC_ENCODING", f"timeline file is not UTF-8: {exc}")]
    if not text.strip():
        return None, [make_issue("E_SPEC_EMPTY", f"timeline file is empty: {path}")]
    suffix = p.suffix.lower()
    is_html = suffix in (".html", ".htm") or text.lstrip().lower().startswith(("<!doctype html", "<html", "<div", "<section", "<body"))
    if is_html:
        return parse_timeline_html(text, p_abs.parent, source_path=p_abs)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [make_issue("E_JSON_PARSE", f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}")]
    return parse_timeline_dict(data, p_abs.parent, source_path=p_abs, source_format="json")


def load_timeline_strict(path: str | Path) -> Timeline:
    tl, issues = load_timeline(path)
    errs = [i for i in issues if i.get("severity", "error") == "error"]
    if tl is None or errs:
        raise SpecError(errs or issues, source=str(path))
    return tl


def parse_timeline_str(text: str, base_dir: str | Path = ".", fmt: str = "json") -> Tuple[Optional[Timeline], List[Dict[str, Any]]]:
    base = Path(base_dir)
    if fmt == "html" or text.lstrip().startswith("<"):
        return parse_timeline_html(text, base, source_path=None)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [make_issue("E_JSON_PARSE", f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}")]
    return parse_timeline_dict(data, base, source_path=None, source_format="json")
