"""Frame composition: scenes, Ken Burns, transitions, titles, subtitles, endcard.

Everything here is a pure function of ``(timeline, t)``: no wall-clock time, no
randomness, no network.  Frames are RGB ``numpy.uint8`` arrays of shape
``(height, width, 3)`` (padding to even dimensions happens in :mod:`.render`).

Text layout (:func:`layout_subtitle`, :func:`layout_title`) is shared with the
validator so that what is checked is exactly what is drawn.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .easing import clamp01, ease, lerp
from .fonts import load_font, text_width, line_height, wrap_text, discover_font
from .schema import Clip, Subtitle, SubtitleStyle, Timeline, TitleBlock
from .util import parse_color

Image.MAX_IMAGE_PIXELS = 200_000_000


# --------------------------------------------------------------------------- text helpers
def cps_for_text(text: str, duration: float) -> Dict[str, Any]:
    """Reading-speed audit numbers for a subtitle.

    ``cps`` counts visible characters (whitespace and line breaks excluded) per
    second — the conservative convention for Korean captions where spaces are
    not read as characters.  ``cps_with_spaces`` is the broadcast convention
    that counts spaces.
    """
    chars_all = len(text.replace("\n", "").replace("\r", ""))
    chars_visible = len("".join(text.split()))
    dur = max(float(duration), 1e-6)
    return {
        "chars": chars_visible,
        "chars_with_spaces": chars_all,
        "duration_s": round(float(duration), 3),
        "cps": round(chars_visible / dur, 2),
        "cps_with_spaces": round(chars_all / dur, 2),
    }


def _rgba(c: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    r, g, b, a = parse_color(c, 255)
    return (r, g, b, int(round(a * alpha / 255.0)))


def _scale_rgba(col: Tuple[int, int, int, int], alpha: float) -> Tuple[int, int, int, int]:
    return (col[0], col[1], col[2], int(round(col[3] * clamp01(alpha))))


def _draw_line(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font: Any, fill: Tuple[int, int, int, int],
               stroke_width: float, stroke_fill: Tuple[int, int, int, int], faux_bold: bool) -> None:
    sw = stroke_width
    sf = stroke_fill
    if faux_bold:
        extra = max(1.0, float(getattr(font, "size", 32)) / 26.0)
        if sw > 0:
            sw = sw + extra
        else:
            sw = extra
            sf = fill
    if text == "":
        return
    if sw > 0:
        draw.text((x, y), text, font=font, fill=fill, anchor="la",
                  stroke_width=int(round(sw)), stroke_fill=sf)
    else:
        draw.text((x, y), text, font=font, fill=fill, anchor="la")


def _safe_intrusion(box: Tuple[float, float, float, float], safe_rect: Tuple[float, float, float, float]) -> Dict[str, float]:
    """How far a box pokes out of the safe rectangle, per edge (px, >= 0)."""
    bx0, by0, bx1, by1 = box
    sx0, sy0, sx1, sy1 = safe_rect
    # Tolerance: 0.75 px (rounding of box/pad coordinates).
    def pos(v: float) -> float:
        return float(v) if v > 0.75 else 0.0
    return {
        "left": round(pos(sx0 - bx0), 2),
        "top": round(pos(sy0 - by0), 2),
        "right": round(pos(bx1 - sx1), 2),
        "bottom": round(pos(by1 - sy1), 2),
    }


# --------------------------------------------------------------------------- subtitle layout
@dataclass
class SubtitleLayout:
    sub_index: int
    text: str
    lines: List[str]
    widths: List[float]
    font_size: int
    shrunk: bool
    font_name: str
    font: Any
    line_h: float
    block_w: float
    block_h: float
    box: Tuple[float, float, float, float]  # x0, y0, x1, y1 (includes box padding)
    text_x0: float  # left edge of the text column (before per-line alignment)
    text_y0: float  # top of the first line's ascender box
    align: str
    style: SubtitleStyle
    overflow: bool
    overflow_lines: int
    width_overflow: bool
    cps: Dict[str, Any]
    safe_intrusion_px: Dict[str, float]
    anchor_overridden: bool = False

    @property
    def fps_ok(self) -> bool:
        return not self.overflow and not self.width_overflow

    def to_audit(self) -> Dict[str, Any]:
        return {
            "index": self.sub_index, "start": None, "end": None, "text": self.text,
            "lines": len(self.lines), "line_texts": list(self.lines),
            "font_size": self.style.font_size, "font_size_used": self.font_size, "shrunk": self.shrunk,
            "box": [round(v, 1) for v in self.box], "block_w": round(self.block_w, 1), "block_h": round(self.block_h, 1),
            "align": self.align, "anchor": self.style.anchor,
            "overflow": self.overflow, "overflow_lines": self.overflow_lines, "width_overflow": self.width_overflow,
            "cps": self.cps["cps"], "cps_with_spaces": self.cps["cps_with_spaces"], "chars": self.cps["chars"],
            "max_cps": self.style.max_cps, "warn_cps": self.style.warn_cps,
            "safe_zone_intrusion_px": self.safe_intrusion_px,
        }


def layout_subtitle(timeline: Timeline, sub: Subtitle) -> SubtitleLayout:
    """Wrap, size, shrink-to-fit and place one subtitle; returns a full layout record."""
    st = timeline.subtitle_style_for(sub)
    W, H = timeline.width, timeline.height
    safe_rect = timeline.style.safe_zone.rect(W, H)
    sx0, sy0, sx1, sy1 = safe_rect
    text = sub.text.upper() if st.uppercase else sub.text
    pad = float(st.box_pad) if st.box_color else 0.0
    max_text_w = max(10.0, (sx1 - sx0) - 2.0 * pad)
    min_size = max(8, int(round(st.font_size * st.min_font_scale)))
    size = int(st.font_size)
    chosen = None
    font_name = ""
    while True:
        font = load_font(size, st.font_weight, timeline.style.font)
        wr = wrap_text(text, font, max_text_w, max_lines=st.max_lines)
        chosen = (size, font, wr)
        if len(wr.lines) <= st.max_lines and not wr.overflow:
            break
        if size <= min_size:
            break
        size = max(min_size, size - max(1, int(round(size * 0.06))))
    size, font, wr = chosen
    res = discover_font(timeline.style.font, st.font_weight)
    font_name = res.name
    lh = line_height(font, st.line_spacing, size)
    max_line_w = max(wr.widths) if wr.widths else 0.0
    n_lines = max(1, len(wr.lines))
    block_w = max_line_w + 2.0 * pad
    block_h = lh * n_lines + 2.0 * pad
    # Horizontal: block centred in the frame (must fit the safe width — wrapping guarantees it)
    x0 = (W - block_w) / 2.0
    x1 = x0 + block_w
    if st.anchor == "bottom":
        y1 = H - float(st.margin_v)
        y0 = y1 - block_h
    elif st.anchor == "top":
        y0 = float(st.margin_v)
        y1 = y0 + block_h
    else:  # center
        y0 = (H - block_h) / 2.0
        y1 = y0 + block_h
    text_x0 = x0 + pad
    text_y0 = y0 + pad
    overflow_lines = max(0, len(wr.lines) - st.max_lines)
    box = (x0, y0, x1, y1)
    intrusion = _safe_intrusion(box, safe_rect)
    cps = cps_for_text(sub.text, sub.end - sub.start)
    return SubtitleLayout(
        sub_index=sub.index, text=text, lines=list(wr.lines), widths=list(wr.widths), font_size=size,
        shrunk=size < int(st.font_size), font_name=font_name, font=font, line_h=lh, block_w=block_w, block_h=block_h,
        box=box, text_x0=text_x0, text_y0=text_y0, align=st.align, style=st, overflow=overflow_lines > 0,
        overflow_lines=overflow_lines, width_overflow=bool(wr.overflow), cps=cps, safe_intrusion_px=intrusion,
    )


def draw_subtitle(draw: ImageDraw.ImageDraw, lay: SubtitleLayout, alpha: float = 1.0) -> None:
    st = lay.style
    box = lay.box
    if st.box_color:
        col = _scale_rgba(parse_color(st.box_color), alpha)
        radius = float(min(st.box_radius, (box[2] - box[0]) / 2.0, (box[3] - box[1]) / 2.0))
        if radius > 0:
            draw.rounded_rectangle(box, radius=radius, fill=col)
        else:
            draw.rectangle(box, fill=col)
    font = lay.font
    fill = _scale_rgba(parse_color(st.color), alpha)
    stroke = _scale_rgba(parse_color(st.stroke_color), alpha)
    faux = bool(getattr(font, "_forge_faux_bold", False))
    col_w = lay.block_w - 2.0 * (float(st.box_pad) if st.box_color else 0.0)
    for i, (line, w) in enumerate(zip(lay.lines, lay.widths)):
        if lay.align == "center":
            x = lay.text_x0 + (col_w - w) / 2.0
        elif lay.align == "right":
            x = lay.text_x0 + (col_w - w)
        else:
            x = lay.text_x0
        _draw_line(draw, x, lay.text_y0 + i * lay.line_h, line, font, fill, float(st.stroke_width), stroke, faux)


# --------------------------------------------------------------------------- title layout
@dataclass
class TitleLayout:
    clip_id: str
    title_index: int
    lines: List[str]
    sub_lines: List[str]
    widths: List[float]
    sub_widths: List[float]
    font_size: int
    sub_size: int
    shrunk: bool
    line_h: float
    sub_line_h: float
    gap: float
    block_w: float
    block_h: float
    box: Tuple[float, float, float, float]  # includes title box padding
    text_x0: float
    text_y0: float
    align: str
    tb: TitleBlock
    color: str
    sub_color: str
    font: Any
    sub_font: Any
    box_pad_used: float
    style: SubtitleStyle  # not used, kept for type symmetry
    safe_intrusion_px: Dict[str, float]
    overflow: bool
    width_overflow: bool

    def to_audit(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id, "title_index": self.title_index, "text": self.tb.text,
            "lines": len(self.lines), "line_texts": list(self.lines),
            "font_size": self.tb.size, "font_size_used": self.font_size, "shrunk": self.shrunk,
            "position": self.tb.position, "box": [round(v, 1) for v in self.box],
            "overflow": self.overflow, "width_overflow": self.width_overflow,
            "safe_zone_intrusion_px": self.safe_intrusion_px,
        }


def layout_title(timeline: Timeline, clip: Clip, tb: TitleBlock, title_index: int) -> TitleLayout:
    W, H = timeline.width, timeline.height
    safe_rect = timeline.style.safe_zone.rect(W, H)
    sx0, sy0, sx1, sy1 = safe_rect
    default_size = {"center": 0.066, "top": 0.056, "bottom": 0.056, "lower-third": 0.048, "custom": 0.06}[tb.position]
    base_size = int(round(tb.size if tb.size else H * default_size))
    base_size = max(8, min(2000, base_size))
    max_frac = tb.max_width if tb.max_width is not None else 1.0
    if tb.position == "lower-third":
        horizontal_pad = 0.03 * W
        max_block_w = min((sx1 - sx0) * 0.92 * max_frac, (sx1 - sx0) - 2 * horizontal_pad)
    else:
        max_block_w = (sx1 - sx0) * 0.96 * max_frac
    box_pad = float(tb.box_pad) if tb.box_color else 0.0
    if tb.box_color and box_pad == 0.0:
        box_pad = float(round(base_size * 0.32))
    box_radius = float(tb.box_radius) if tb.box_radius else (box_pad * 0.55 if box_pad else 0.0)
    min_size = max(8, int(round(base_size * 0.5)))
    size = base_size
    while True:
        font = load_font(size, "bold", timeline.style.font)
        wr = wrap_text(tb.text, font, max(10.0, max_block_w - 2 * box_pad), max_lines=4)
        if not wr.overflow and len(wr.lines) <= 3:
            break
        if size <= min_size:
            break
        size = max(min_size, size - max(1, int(round(size * 0.06))))
    font = load_font(size, "bold", timeline.style.font)
    wr = wrap_text(tb.text, font, max(10.0, max_block_w - 2 * box_pad), max_lines=4)
    lh = line_height(font, 0.10, size)
    sub_size = int(round(tb.subtext_size if tb.subtext_size else size * 0.52))
    sub_size = max(8, sub_size)
    sub_lines: List[str] = []
    sub_widths: List[float] = []
    sub_lh = 0.0
    subfont = None
    if tb.subtext:
        subfont = load_font(sub_size, "regular", timeline.style.font)
        swr = wrap_text(tb.subtext, subfont, max(10.0, max_block_w - 2 * box_pad), max_lines=4)
        sub_lines, sub_widths = list(swr.lines), list(swr.widths)
        sub_lh = line_height(subfont, 0.12, sub_size)
    gap = (0.35 * sub_size) if sub_lines else 0.0
    main_w = max(wr.widths) if wr.widths else 0.0
    sub_w = max(sub_widths) if sub_widths else 0.0
    text_w = max(main_w, sub_w)
    main_h = lh * max(1, len(wr.lines))
    sub_h = sub_lh * len(sub_lines) if sub_lines else 0.0
    block_w = text_w + 2.0 * box_pad
    block_h = main_h + gap + sub_h + 2.0 * box_pad

    # horizontal placement
    if tb.position == "lower-third":
        align = tb.align if tb.align != "center" else "left"
        x0 = sx0 + 0.03 * W
        if align == "center":
            x0 = (W - block_w) / 2.0
    elif tb.position == "custom" and tb.x is not None:
        align = tb.align
        x0 = tb.x * W - block_w / 2.0
    else:
        align = tb.align
        x0 = (W - block_w) / 2.0
    x1 = x0 + block_w

    # vertical placement
    if tb.position == "center":
        y0 = (H - block_h) / 2.0
        if tb.y is not None:
            y0 = tb.y * H - block_h / 2.0
    elif tb.position == "top":
        y0 = sy0 + 0.035 * H
    elif tb.position == "bottom":
        y1 = sy1 - 0.035 * H
        y0 = y1 - block_h
    elif tb.position == "lower-third":
        y0 = H * 0.76 - block_h
        if y0 < sy0 + 0.02 * H:
            y0 = sy0 + 0.02 * H
    else:  # custom
        y0 = (tb.y if tb.y is not None else 0.5) * H - block_h / 2.0
    y1 = y0 + block_h
    box = (x0, y0, x1, y1)
    intrusion = _safe_intrusion(box, safe_rect)
    text_x0 = x0 + box_pad
    text_y0 = y0 + box_pad
    accent = timeline.style.accent_color
    sub_color = accent if tb.subtext else tb.color
    overflow = len(wr.lines) > 3 or bool(wr.overflow)
    return TitleLayout(
        clip_id=clip.id, title_index=title_index, lines=list(wr.lines), sub_lines=sub_lines,
        widths=list(wr.widths), sub_widths=list(sub_widths), font_size=size, sub_size=sub_size,
        shrunk=size < base_size, line_h=lh, sub_line_h=sub_lh, gap=gap, block_w=block_w, block_h=block_h,
        box=box, text_x0=text_x0, text_y0=text_y0, align=align, tb=tb, color=tb.color, sub_color=sub_color,
        font=font, sub_font=subfont if tb.subtext else None, box_pad_used=box_pad,
        style=timeline.style.subtitle, safe_intrusion_px=intrusion, overflow=overflow, width_overflow=bool(wr.overflow),
    )


def draw_title(draw: ImageDraw.ImageDraw, lay: TitleLayout, alpha: float = 1.0) -> None:
    tb = lay.tb
    box = lay.box
    if tb.box_color:
        col = _scale_rgba(parse_color(tb.box_color), alpha)
        radius = float(tb.box_radius or lay.box_pad_used * 0.55)
        radius = min(radius, (box[2] - box[0]) / 2.0, (box[3] - box[1]) / 2.0)
        if radius > 0:
            draw.rounded_rectangle(box, radius=radius, fill=col)
        else:
            draw.rectangle(box, fill=col)
    col_w = lay.block_w - 2.0 * lay.box_pad_used
    font = lay.font
    fill = _scale_rgba(parse_color(lay.color), alpha)
    stroke = _scale_rgba(parse_color(tb.stroke_color), alpha)
    faux = bool(getattr(font, "_forge_faux_bold", False))
    for i, (line, w) in enumerate(zip(lay.lines, lay.widths)):
        if lay.align == "center":
            x = lay.text_x0 + (col_w - w) / 2.0
        elif lay.align == "right":
            x = lay.text_x0 + (col_w - w)
        else:
            x = lay.text_x0
        _draw_line(draw, x, lay.text_y0 + i * lay.line_h, line, font, fill, float(tb.stroke_width), stroke, faux)
    if lay.sub_lines:
        y = lay.text_y0 + lay.line_h * max(1, len(lay.lines)) + lay.gap
        sfont = lay.sub_font
        scol = _scale_rgba(parse_color(lay.sub_color), alpha)
        for i, (line, w) in enumerate(zip(lay.sub_lines, lay.sub_widths)):
            if lay.align == "center":
                x = lay.text_x0 + (col_w - w) / 2.0
            elif lay.align == "right":
                x = lay.text_x0 + (col_w - w)
            else:
                x = lay.text_x0
            _draw_line(draw, x, y + i * lay.sub_line_h, line, sfont, scol, 0.0, scol, False)


# --------------------------------------------------------------------------- endcard layout
@dataclass
class EndcardLayout:
    lines: Dict[str, List[str]]
    widths: Dict[str, List[float]]
    sizes: Dict[str, int]
    line_h: Dict[str, float]
    boxes: Dict[str, Tuple[float, float, float, float]]
    fonts: Dict[str, Any] = field(default_factory=dict)
    logo_box: Optional[Tuple[int, int, int, int]] = None
    overflow: bool = False
    width_overflow: bool = False
    safe_intrusion_px: Dict[str, float] = field(default_factory=dict)
    shrunk: Dict[str, bool] = field(default_factory=dict)

    def to_audit(self) -> Dict[str, Any]:
        return {
            "lines": {k: len(v) for k, v in self.lines.items()},
            "sizes": dict(self.sizes), "line_h": {k: round(v, 1) for k, v in self.line_h.items()},
            "boxes": {k: [round(x, 1) for x in v] for k, v in self.boxes.items()},
            "logo_box": list(self.logo_box) if self.logo_box else None,
            "overflow": self.overflow, "width_overflow": self.width_overflow, "shrunk": dict(self.shrunk),
            "safe_zone_intrusion_px": self.safe_intrusion_px,
        }


def layout_endcard(timeline: Timeline, clip: Clip, logo_size: Optional[Tuple[int, int]] = None) -> EndcardLayout:
    W, H = timeline.width, timeline.height
    safe_rect = timeline.style.safe_zone.rect(W, H)
    sx0, sy0, sx1, sy1 = safe_rect
    max_w = (sx1 - sx0) * 0.92
    parts: List[Tuple[str, str, int, float]] = []  # (kind, text, size, spacing)
    if clip.title:
        parts.append(("title", clip.title, int(round(clip.title_size or H * 0.085)), 0.10))
    if clip.subtitle:
        parts.append(("subtitle", clip.subtitle, int(round(clip.subtitle_size or H * 0.040)), 0.14))
    if clip.cta:
        parts.append(("cta", clip.cta, int(round(clip.cta_size or H * 0.034)), 0.10))
    lines: Dict[str, List[str]] = {}
    widths: Dict[str, List[float]] = {}
    sizes: Dict[str, int] = {}
    lhs: Dict[str, float] = {}
    fonts: Dict[str, Any] = {}
    shrunk: Dict[str, bool] = {}
    overflow = False
    width_overflow = False
    for kind, text, base_size, spacing in parts:
        weight = "bold" if kind in ("title", "cta") else "regular"
        size = max(8, base_size)
        min_size = max(8, int(round(base_size * 0.55)))
        max_lines = 3 if kind == "title" else 2
        while True:
            font = load_font(size, weight, timeline.style.font)
            wr = wrap_text(text, font, max_w, max_lines=max_lines)
            if (not wr.overflow and len(wr.lines) <= max_lines) or size <= min_size:
                break
            size = max(min_size, size - max(1, int(round(size * 0.06))))
        if len(wr.lines) > max_lines:
            overflow = True
        if wr.overflow:
            width_overflow = True
        lines[kind] = list(wr.lines); widths[kind] = list(wr.widths); sizes[kind] = size
        lhs[kind] = line_height(font, spacing, size); fonts[kind] = font
        shrunk[kind] = size < base_size
    # logo
    logo_box = None
    logo_h = 0.0
    if clip.logo_path and clip.logo_path.exists() and logo_size:
        lw, lh0 = logo_size
        target_h = (clip.logo_height if clip.logo_height else 0.15) * H * clip.logo_scale
        target_h = min(target_h, 0.32 * H)
        scale = target_h / max(lh0, 1)
        tw, th = max(1, int(round(lw * scale))), max(1, int(round(target_h)))
        if tw > max_w:
            scale = max_w / lw
            tw, th = int(round(lw * scale)), int(round(lh0 * scale))
        logo_box = (tw, th, 0, 0)  # width/height; x/y filled below
        logo_h = float(th)
    # vertical stack
    gap_logo = 0.045 * H if logo_box else 0.0
    gap_between = 0.032 * H
    heights = [lhs[k] * len(lines[k]) for k in lines]
    stack_h = logo_h + gap_logo + sum(heights) + gap_between * max(0, len(heights) - 1)
    # centre in the safe rect (slightly above middle when a CTA is present)
    center_y = (sy0 + sy1) / 2.0 - (0.02 * H if "cta" in lines else 0.0)
    y = center_y - stack_h / 2.0
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    if logo_box:
        lw, lh0, _, _ = logo_box
        logo_box = (lw, lh0, int(round((W - lw) / 2.0)), int(round(y)))
        y += logo_h + gap_logo
    for i, kind in enumerate(lines):
        h = lhs[kind] * len(lines[kind])
        w = max(widths[kind]) if widths[kind] else 0.0
        x0 = (W - w) / 2.0
        boxes[kind] = (x0, y, x0 + w, y + h)
        y += h + gap_between
    all_boxes = list(boxes.values())
    if logo_box:
        all_boxes.append((logo_box[2], logo_box[3], logo_box[2] + logo_box[0], logo_box[3] + logo_box[1]))
    # aggregate intrusion
    agg = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
    for b in all_boxes:
        intr = _safe_intrusion(b, safe_rect)
        for k in agg:
            agg[k] = max(agg[k], intr[k])
    return EndcardLayout(lines=lines, widths=widths, sizes=sizes, line_h=lhs, boxes=boxes, fonts=fonts,
                         logo_box=logo_box, overflow=overflow, width_overflow=width_overflow,
                         safe_intrusion_px=agg, shrunk=shrunk)


# --------------------------------------------------------------------------- image helpers
def hex_to_rgb(color: str) -> Tuple[int, int, int]:
    r, g, b, _ = parse_color(color)
    return (r, g, b)


def solid_image(width: int, height: int, color: str) -> Image.Image:
    return Image.new("RGB", (width, height), hex_to_rgb(color))


def gradient_stops_rgb(stops: List[Tuple[float, str]]) -> List[Tuple[float, Tuple[float, float, float]]]:
    out = []
    for at, col in stops:
        r, g, b, _ = parse_color(col)
        out.append((clamp01(at), (r / 255.0, g / 255.0, b / 255.0)))
    out.sort(key=lambda s: s[0])
    if out[0][0] > 0:
        out.insert(0, (0.0, out[0][1]))
    if out[-1][0] < 1:
        out.append((1.0, out[-1][1]))
    return out


def gradient_array(width: int, height: int, stops: List[Tuple[float, str]], angle_deg: float) -> np.ndarray:
    """Linear gradient (CSS angle convention: 0 = to top, 90 = to right, 180 = to bottom)."""
    rad = math.radians(float(angle_deg))
    dx, dy = math.sin(rad), -math.cos(rad)
    xs = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0)[None, :]
    ys = (np.arange(height, dtype=np.float32) + 0.5 - height / 2.0)[:, None]
    proj = xs * dx + ys * dy
    extent = abs(dx) * width / 2.0 + abs(dy) * height / 2.0
    t = np.clip(proj / max(extent, 1e-6) * 0.5 + 0.5, 0.0, 1.0)
    st = gradient_stops_rgb(stops)
    ts = np.array([s[0] for s in st], dtype=np.float32)
    out = np.empty((height, width, 3), dtype=np.float32)
    for ch in range(3):
        vals = np.array([s[1][ch] for s in st], dtype=np.float32)
        out[..., ch] = np.interp(t, ts, vals)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


@lru_cache(maxsize=64)
def _gradient_cached(width: int, height: int, stops_key: Tuple[Tuple[float, str], ...], angle: float) -> np.ndarray:
    return gradient_array(width, height, list(stops_key), angle)


def gradient_image(width: int, height: int, stops: List[Tuple[float, str]], angle: float) -> Image.Image:
    key = tuple((round(float(a), 4), c) for a, c in stops)
    arr = _gradient_cached(int(width), int(height), key, float(angle))
    return Image.fromarray(arr, mode="RGB")


def even_size(width: int, height: int) -> Tuple[int, int]:
    return (width + (width % 2), height + (height % 2))


def pad_to_even_frame(arr: np.ndarray, fill: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Pad a uint8 frame to even width/height (libx264 yuv420p requirement)."""
    h, w = arr.shape[:2]
    ow, oh = even_size(w, h)
    if (oh, ow) == (h, w):
        return arr
    out = np.empty((oh, ow, 3), dtype=np.uint8)
    out[:, :] = fill
    out[:h, :w] = arr
    return out


def blend_frames(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Linear blend: a*(1-alpha) + b*alpha (uint8)."""
    if alpha <= 0.0:
        return a
    if alpha >= 1.0:
        return b
    aa = float(alpha)
    out = a.astype(np.float32) * (1.0 - aa) + b.astype(np.float32) * aa
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def wipe_mask(width: int, height: int, progress_p: float, direction: str, feather: float = 0.06) -> np.ndarray:
    """Soft-edged reveal mask in [0, 1] for a wipe at ``progress_p`` (0..1)."""
    p = clamp01(progress_p)
    if p <= 0.0:
        return np.zeros((height, width), dtype=np.float32)
    if p >= 1.0:
        return np.ones((height, width), dtype=np.float32)
    d = direction.lower()
    if d in ("right", "left"):
        fe = max(1.0, feather * width)
        coord = np.arange(width, dtype=np.float32)[None, :]
        if d == "left":
            coord = (width - 1) - coord
        edge = p * (width + fe)
        m = np.clip((edge - coord) / fe, 0.0, 1.0)
        return np.broadcast_to(m, (height, width)).astype(np.float32).copy()
    fe = max(1.0, feather * height)
    coord = np.arange(height, dtype=np.float32)[:, None]
    if d == "up":
        coord = (height - 1) - coord
    edge = p * (height + fe)
    m = np.clip((edge - coord) / fe, 0.0, 1.0)
    return np.broadcast_to(m, (height, width)).astype(np.float32).copy()


# --------------------------------------------------------------------------- video extraction
def ffmpeg_binary() -> Optional[str]:
    import os
    env = os.environ.get("FFMPEG_BIN")
    if env and Path(env).exists():
        return env
    if os.environ.get("TIMELINE_FORGE_NO_FFMPEG", "").strip() not in ("", "0", "false", "no"):
        return None
    return shutil.which("ffmpeg")


def ffprobe_binary() -> Optional[str]:
    import os
    env = os.environ.get("FFPROBE_BIN")
    if env and Path(env).exists():
        return env
    w = shutil.which("ffprobe")
    if w:
        return w
    ff = ffmpeg_binary()
    if ff:
        cand = Path(ff).with_name("ffprobe" + (".exe" if ff.endswith(".exe") else ""))
        if cand.exists():
            return str(cand)
    return None


def extract_video_frames(src: Path, out_dir: Path, width: int, height: int, fps: float, fit: str = "cover",
                         background: str = "#000000") -> List[Path]:
    """Decode a video to JPEG frames at the timeline fps, scaled to the canvas."""
    ff = ffmpeg_binary()
    if not ff:
        raise RuntimeError("FFmpeg is required to render 'video' clips (frame extraction), but it was not found on PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    if fit == "contain":
        vf = (f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
              f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={background}")
    elif fit == "stretch":
        vf = f"fps={fps},scale={width}:{height}"
    else:
        vf = f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    pattern = out_dir / "frame_%06d.jpg"
    cmd = [ff, "-y", "-v", "error", "-nostdin", "-i", str(src), "-vf", vf, "-q:v", "2", "-start_number", "0", str(pattern)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg could not decode video clip {src.name}: {proc.stderr.strip()[:400]}")
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError(f"FFmpeg decoded no frames from video clip {src.name}")
    return frames


# --------------------------------------------------------------------------- renderer
class Renderer:
    """Renders any timestamp of a :class:`Timeline` to an RGB frame."""

    def __init__(self, timeline: Timeline, *, cache_dir: Optional[Path] = None):
        self.tl = timeline
        self.W, self.H = int(timeline.width), int(timeline.height)
        self.bg_rgb = hex_to_rgb(timeline.background)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(tempfile.mkdtemp(prefix="forge-"))
        self._own_cache = cache_dir is None
        self._images: Dict[str, Image.Image] = {}
        self._video_frames: Dict[str, List[Path]] = {}
        self._endcard_cache: Dict[str, Image.Image] = {}
        self._sub_layouts: Dict[int, SubtitleLayout] = {}
        self._title_layouts: Dict[Tuple[str, int], TitleLayout] = {}
        self._endcard_layouts: Dict[str, EndcardLayout] = {}
        self.warnings: List[str] = []
        self._warned: set = set()

    # -- lifecycle
    def prepare(self) -> None:
        """Preload image assets and decode video clips (no-op for solid/gradient clips)."""
        for clip in self.tl.clips:
            if clip.type == "image":
                self._get_image(clip)
            elif clip.type == "video":
                self._get_video_frames(clip)

    def close(self) -> None:
        if self._own_cache:
            shutil.rmtree(self.cache_dir, ignore_errors=True)

    def __enter__(self) -> "Renderer":
        self.prepare()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _warn(self, msg: str) -> None:
        if msg not in self._warned:
            self._warned.add(msg)
            self.warnings.append(msg)

    # -- assets
    def _get_image(self, clip: Clip) -> Image.Image:
        key = f"clip:{clip.id}"
        if key in self._images:
            return self._images[key]
        if clip.source_path is None or not clip.source_path.exists():
            raise FileNotFoundError(f"clip {clip.id!r}: image asset not found: {clip.source} ({clip.source_path})")
        try:
            img = Image.open(clip.source_path)
            img.load()
            img = img.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"clip {clip.id!r}: cannot read image {clip.source_path}: {exc}") from exc
        self._images[key] = img
        return img

    def _get_logo(self, clip: Clip) -> Optional[Image.Image]:
        if not clip.logo_path or not clip.logo_path.exists():
            return None
        key = f"logo:{clip.logo_path}"
        if key not in self._images:
            try:
                img = Image.open(clip.logo_path)
                img.load()
                self._images[key] = img.convert("RGBA")
            except Exception as exc:
                self._warn(f"clip {clip.id!r}: cannot read logo {clip.logo_path}: {exc}")
                return None
        return self._images[key]

    def _get_video_frames(self, clip: Clip) -> List[Path]:
        if clip.id in self._video_frames:
            return self._video_frames[clip.id]
        if clip.source_path is None or not clip.source_path.exists():
            raise FileNotFoundError(f"clip {clip.id!r}: video asset not found: {clip.source} ({clip.source_path})")
        out = self.cache_dir / f"video_{clip.id}"
        frames = extract_video_frames(clip.source_path, out, self.W, self.H, self.tl.fps, clip.fit, self.tl.background)
        self._video_frames[clip.id] = frames
        return frames

    # -- static layers
    def _solid(self, color: str) -> Image.Image:
        key = f"solid:{color}"
        if key not in self._images:
            self._images[key] = solid_image(self.W, self.H, color)
        return self._images[key]

    def _gradient(self, stops: List[Tuple[float, str]], angle: float) -> Image.Image:
        key = f"grad:{angle}:{stops}"
        if key not in self._images:
            self._images[key] = gradient_image(self.W, self.H, stops, angle)
        return self._images[key]

    def subtitle_layout(self, sub: Subtitle) -> SubtitleLayout:
        if sub.index not in self._sub_layouts:
            self._sub_layouts[sub.index] = layout_subtitle(self.tl, sub)
        return self._sub_layouts[sub.index]

    def title_layout(self, clip: Clip, idx: int) -> TitleLayout:
        key = (clip.id, idx)
        if key not in self._title_layouts:
            self._title_layouts[key] = layout_title(self.tl, clip, clip.titles[idx], idx)
        return self._title_layouts[key]

    def endcard_layout(self, clip: Clip) -> EndcardLayout:
        if clip.id not in self._endcard_layouts:
            logo = self._get_logo(clip)
            self._endcard_layouts[clip.id] = layout_endcard(self.tl, clip, logo.size if logo else None)
        return self._endcard_layouts[clip.id]

    # -- endcard
    def _render_endcard(self, clip: Clip) -> Image.Image:
        if clip.id in self._endcard_cache:
            return self._endcard_cache[clip.id]
        if clip.background_colors:
            stops = [(i / (len(clip.background_colors) - 1), c) for i, c in enumerate(clip.background_colors)]
            img = gradient_image(self.W, self.H, stops, clip.background_angle)
        else:
            img = solid_image(self.W, self.H, clip.color or "#0B1220")
        lay = self.endcard_layout(clip)
        draw = ImageDraw.Draw(img)
        logo = self._get_logo(clip)
        if logo is not None and lay.logo_box:
            lw, lh, lx, ly = lay.logo_box
            resized = logo.resize((max(1, lw), max(1, lh)), Image.LANCZOS)
            img.paste(resized, (lx, ly), resized if resized.mode == "RGBA" else None)
        colors = {"title": "#FFFFFF", "subtitle": "#E2E8F0", "cta": self.tl.style.accent_color}
        for kind in lay.lines:
            box = lay.boxes[kind]
            font = lay.fonts[kind]
            fill = parse_color(colors.get(kind, "#FFFFFF"))
            faux = bool(getattr(font, "_forge_faux_bold", False)) if kind != "subtitle" else False
            for i, (line, w) in enumerate(zip(lay.lines[kind], lay.widths[kind])):
                x = box[0] + (box[2] - box[0] - w) / 2.0
                y = box[1] + i * lay.line_h[kind]
                _draw_line(draw, x, y, line, font, fill, 0.0, fill, faux)
        self._endcard_cache[clip.id] = img
        return img

    # -- Ken Burns / fit
    def _ken_burns(self, img: Image.Image, clip: Clip, u_eased: float) -> Image.Image:
        kb = clip.ken_burns
        z = lerp(kb.from_zoom, kb.to_zoom, u_eased)
        cx = lerp(kb.from_x, kb.to_x, u_eased)
        cy = lerp(kb.from_y, kb.to_y, u_eased)
        z = max(1.0, z)
        iw, ih = img.size
        cover = max(self.W / iw, self.H / ih)
        vw = self.W / (cover * z)
        vh = self.H / (cover * z)
        vw = min(vw, iw)
        vh = min(vh, ih)
        x0 = cx * iw - vw / 2.0
        y0 = cy * ih - vh / 2.0
        x0 = min(max(x0, 0.0), iw - vw)
        y0 = min(max(y0, 0.0), ih - vh)
        return img.resize((self.W, self.H), Image.BICUBIC, box=(x0, y0, x0 + vw, y0 + vh))

    def _fit_image(self, img: Image.Image, clip: Clip) -> Image.Image:
        if clip.fit == "stretch":
            return img.resize((self.W, self.H), Image.LANCZOS)
        if clip.fit == "contain":
            iw, ih = img.size
            scale = min(self.W / iw, self.H / ih)
            tw, th = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            resized = img.resize((tw, th), Image.LANCZOS)
            canvas = Image.new("RGB", (self.W, self.H), self.bg_rgb)
            canvas.paste(resized, ((self.W - tw) // 2, (self.H - th) // 2))
            return canvas
        return self._ken_burns(img, clip, ease(clip.ken_burns.easing, 0.0))

    # -- one clip
    def _scene_image(self, clip: Clip, tau: float, u: float) -> Image.Image:
        if clip.type == "image":
            img = self._get_image(clip)
            if clip.fit == "cover":
                return self._ken_burns(img, clip, ease(clip.ken_burns.easing, u))
            if clip.fit == "contain" and not clip.ken_burns.is_identity():
                if clip.ken_burns_explicit:
                    self._warn(f"clip {clip.id!r}: ken_burns is ignored with fit='contain'")
            return self._fit_image(img, clip)
        if clip.type == "solid":
            return self._solid(clip.color or "#000000")
        if clip.type == "gradient":
            return self._gradient(clip.gradient_stops(), clip.angle)
        if clip.type == "endcard":
            return self._render_endcard(clip)
        if clip.type == "video":
            frames = self._get_video_frames(clip)
            idx = int(math.floor(max(0.0, tau) * self.tl.fps + 1e-6))
            if idx >= len(frames):
                idx = len(frames) - 1
            return Image.open(frames[idx]).convert("RGB")
        raise RuntimeError(f"clip {clip.id!r}: unsupported type {clip.type!r}")

    def _render_clip_frame(self, clip: Clip, t: float) -> np.ndarray:
        tau = t - clip.start
        u = clamp01(tau / clip.duration) if clip.duration > 0 else 1.0
        img = self._scene_image(clip, tau, u)
        if clip.type != "endcard" and clip.titles:
            layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            any_drawn = False
            for i, tb in enumerate(clip.titles):
                if not (tb.start - 1e-9 <= tau < tb.end - 1e-9):
                    continue
                lay = self.title_layout(clip, i)
                alpha = 1.0
                if tb.fade_in > 0 and tau - tb.start < tb.fade_in:
                    alpha = min(alpha, (tau - tb.start) / tb.fade_in)
                if tb.fade_out > 0 and tb.end - tau < tb.fade_out:
                    alpha = min(alpha, (tb.end - tau) / tb.fade_out)
                draw_title(draw, lay, clamp01(alpha))
                any_drawn = True
            if any_drawn:
                img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        tr = clip.transition_in
        if tr is not None and tr.type == "fade" and tr.duration > 0 and tau < tr.duration:
            alpha = ease(tr.easing, clamp01(tau / tr.duration))
            bg = np.empty_like(arr)
            bg[:, :] = self.bg_rgb
            arr = blend_frames(bg, arr, alpha)
        return arr

    # -- subtitles overlay
    def _overlay_subtitles(self, arr: np.ndarray, t: float) -> np.ndarray:
        active = [s for s in self.tl.subtitles if s.start - 1e-9 <= t < s.end - 1e-9]
        if not active:
            return arr
        base = Image.fromarray(arr, mode="RGB").convert("RGBA")
        for sub in active:
            lay = self.subtitle_layout(sub)
            alpha = 1.0
            fade = float(lay.style.fade or 0.0)
            if fade > 0:
                alpha = min(1.0, (t - sub.start) / fade, (sub.end - t) / fade)
            alpha = clamp01(alpha)
            if alpha <= 0.0:
                continue
            layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            draw_subtitle(draw, lay, alpha)
            base = Image.alpha_composite(base, layer)
        return np.asarray(base.convert("RGB"), dtype=np.uint8)

    # -- public: one frame
    def render(self, t: float, *, subtitles: bool = True) -> np.ndarray:
        """Render the frame at timeline time ``t`` seconds (RGB uint8 HxWx3)."""
        t = float(t)
        active = sorted(self.tl.active_clips(t), key=lambda c: c.start)
        if not active:
            arr = np.empty((self.H, self.W, 3), dtype=np.uint8)
            arr[:, :] = self.bg_rgb
        elif len(active) == 1:
            arr = self._render_clip_frame(active[0], t)
        else:
            prev, cur = active[-2], active[-1]
            tr = cur.transition_in
            tau = t - cur.start
            if tr is not None and tr.overlaps_previous and tr.duration > 0 and tau < tr.duration:
                p = ease(tr.easing, clamp01(tau / tr.duration))
                a = self._render_clip_frame(prev, t)
                b = self._render_clip_frame(cur, t)
                if tr.type == "crossfade":
                    arr = blend_frames(a, b, p)
                else:  # wipe
                    m = wipe_mask(self.W, self.H, p, tr.direction)[..., None]
                    arr = np.clip(a.astype(np.float32) * (1.0 - m) + b.astype(np.float32) * m + 0.5, 0, 255).astype(np.uint8)
            else:
                arr = self._render_clip_frame(cur, t)
        if subtitles and self.tl.subtitles:
            arr = self._overlay_subtitles(arr, t)
        return arr

    # -- public: PIL frame (with even padding applied)
    def render_image(self, t: float, *, subtitles: bool = True) -> Image.Image:
        arr = self.render(t, subtitles=subtitles)
        ow, oh = self.tl.output_size
        if (oh, ow) != (self.H, self.W):
            arr = pad_to_even_frame(arr, self.bg_rgb)
        return Image.fromarray(arr, mode="RGB")
