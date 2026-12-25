"""Font discovery (CJK aware), text measurement and line wrapping.

The renderer never downloads fonts.  It looks for a font in this order:

1. an explicit path / family hint from the spec (``style.font`` or ``--font``)
2. ``TIMELINE_FORGE_FONT`` / ``TIMELINE_FORGE_FONT_BOLD`` environment variables
3. fonts bundled next to the package (``assets/fonts``) or in the working dir
4. common Korean-capable system fonts (Noto Sans CJK, NanumGothic, Apple SD
   Gothic Neo, Malgun Gothic, ...) and finally common Latin fonts
5. Pillow's built-in default font (no Hangul glyphs — the validator warns)

Wrapping is hybrid: Latin words are kept whole, Korean / CJK text may break
between characters, and closing punctuation is never left at the start of a
line (kinsoku).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ImageFont

# Candidate fonts in priority order: (path, has_cjk, fake_bold_ok)
_LINUX_CJK = [
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Bold.ttf",
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansKR-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
]
_MAC_CJK = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]
_WIN_CJK = [
    "C:/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/gulim.ttc",
]
_LATIN = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

_CJK_RE = re.compile(r"[\u1100-\u11FF\u2E80-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFF00-\uFFEF\u3040-\u30FF]")
_CLOSING_PUNCT = set(".,!?;:)]}」』】〉》”’、。！？…％%·")
_OPENING_PUNCT = set("([{「『【〈《“‘")


@dataclass(frozen=True)
class FontResolution:
    path: Optional[str]
    name: str
    has_cjk: bool
    source: str  # "explicit" | "env" | "bundled" | "system" | "default"
    faux_bold: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "name": self.name, "has_cjk": self.has_cjk, "source": self.source}


def _has_korean_glyphs(path: str) -> bool:
    """Check whether a font file actually maps a Hangul syllable (uses Pillow's cmap via getmask)."""
    try:
        f = ImageFont.truetype(path, 32)
        # A missing glyph usually renders as a .notdef box (narrow, often hollow);
        # compare against a private-use codepoint that no font maps.
        a = f.getmask("\uAC00")  # 가
        b = f.getmask("\uE000")  # private use -> .notdef
        if a.size == b.size and bytes(a) == bytes(b):
            return False
        return a.size[0] > 0 and a.size[1] > 0
    except Exception:
        return False


def _bundled_font_candidates() -> List[Path]:
    here = Path(__file__).resolve().parent
    roots = [here / "assets" / "fonts", here.parent.parent / "assets" / "fonts", Path.cwd() / "assets" / "fonts", Path.cwd() / "fonts"]
    out: List[Path] = []
    for r in roots:
        if r.is_dir():
            for p in sorted(list(r.glob("*.ttf")) + list(r.glob("*.otf")) + list(r.glob("*.ttc"))):
                out.append(p)
    return out


def _fontconfig_match(pattern: str) -> Optional[str]:
    exe = shutil.which("fc-match")
    if not exe:
        return None
    try:
        res = subprocess.run([exe, "-f", "%{file}", pattern], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            p = res.stdout.strip()
            if p and Path(p).exists():
                return p
    except Exception:
        return None
    return None


@lru_cache(maxsize=32)
def discover_font(explicit: Optional[str] = None, weight: str = "bold") -> FontResolution:
    """Locate the best available font. Never raises: falls back to Pillow's default."""
    weight = (weight or "bold").lower()
    # 1) explicit path / family
    if explicit:
        ep = Path(explicit).expanduser()
        if ep.exists() and ep.is_file():
            return FontResolution(str(ep.resolve()), ep.name, _has_korean_glyphs(str(ep)), "explicit", False)
        if shutil.which(str(explicit)):
            return FontResolution(str(explicit), Path(str(explicit)).name, _has_korean_glyphs(str(explicit)), "explicit", False)
        # try as a fontconfig family name
        pat = str(explicit) + (":weight=bold" if weight == "bold" else "")
        fc = _fontconfig_match(pat) or _fontconfig_match(str(explicit))
        if fc:
            p = Path(explicit).expanduser()
            # a path-like hint that does not exist: report missing rather than a random match
            if not (os.sep in str(explicit) or str(explicit).lower().endswith((".ttf", ".otf", ".ttc"))):
                return FontResolution(fc, Path(fc).name, _has_korean_glyphs(fc), "explicit", False)
            return FontResolution(None, f"missing:{explicit}", False, "missing", False)
        return FontResolution(None, f"missing:{explicit}", False, "missing", False)

    # 2) environment
    env_keys = ("TIMELINE_FORGE_FONT_BOLD", "TIMELINE_FORGE_FONT") if weight == "bold" else ("TIMELINE_FORGE_FONT", "TIMELINE_FORGE_FONT_BOLD")
    for key in env_keys:
        val = os.environ.get(key)
        if val and Path(val).expanduser().exists():
            p = Path(val).expanduser().resolve()
            return FontResolution(str(p), p.name, _has_korean_glyphs(str(p)), "env", False)

    # 3) bundled
    for p in _bundled_font_candidates():
        fake = False
        ps = str(p)
        if weight == "bold" and "bold" not in p.name.lower() and "black" not in p.name.lower():
            fake = True
        return FontResolution(ps, p.name, _has_korean_glyphs(ps), "bundled", fake)

    # 4) system CJK candidates, then Latin candidates, then fontconfig
    sys_candidates = _LINUX_CJK + _MAC_CJK + _WIN_CJK + _LATIN
    bold_first = [p for p in sys_candidates if "bold" in p.lower()] + [p for p in sys_candidates if "bold" not in p.lower()]
    seen = set()
    for cand in bold_first:
        if cand in seen:
            continue
        seen.add(cand)
        if Path(cand).exists():
            c = Path(cand)
            cjk = _has_korean_glyphs(cand)
            fake = (weight == "bold" and "bold" not in c.name.lower() and "black" not in c.name.lower() and cjk)
            if cjk or not _any_cjk_available_in_system():
                return FontResolution(str(c), c.name, cjk, "system", fake)
            # else: keep looking for a CJK font
    fc = _fontconfig_match(":lang=ko:weight=bold" if weight == "bold" else ":lang=ko") or _fontconfig_match("sans-serif")
    if fc and _has_korean_glyphs(fc):
        return FontResolution(fc, Path(fc).name, True, "system", weight == "bold" and "bold" not in Path(fc).name.lower())
    for cand in bold_first:
        if Path(cand).exists():
            c = Path(cand)
            return FontResolution(str(c), c.name, _has_korean_glyphs(cand), "system", False)
    return FontResolution(None, "PIL-default", False, "default", False)


def _any_cjk_available_in_system() -> bool:
    for p in _LINUX_CJK + _MAC_CJK + _WIN_CJK:
        if Path(p).exists():
            return True
    return False


def system_font_report() -> Dict[str, Any]:
    """Summary for ``forge info`` / validation: which font would be used and whether it covers Hangul."""
    res = discover_font(None, "bold")
    return {**res.to_dict(), "korean_capable": res.has_cjk}


@lru_cache(maxsize=256)
def load_font(size: int, weight: str = "bold", explicit: Optional[str] = None) -> ImageFont.FreeTypeFont:
    """Load a font at ``size`` px. Falls back to Pillow's built-in default (scalable in Pillow >= 10.1).

    When the only available font has no bold weight, the returned font carries
    a ``_forge_faux_bold`` flag so text drawing can thicken it with a stroke.
    """
    size = max(6, int(round(size)))
    res = discover_font(explicit, weight)
    font: Any = None
    if res.path:
        try:
            font = ImageFont.truetype(res.path, size)
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.load_default(size=size)  # type: ignore[call-arg]
        except TypeError:  # pragma: no cover - very old Pillow
            font = ImageFont.load_default()
    try:
        font._forge_faux_bold = bool(res.faux_bold and weight == "bold")  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        pass
    return font


def font_is_faux_bold(explicit: Optional[str] = None, weight: str = "bold") -> bool:
    return discover_font(explicit, weight).faux_bold and weight == "bold"


def text_width(font: ImageFont.FreeTypeFont, s: str) -> float:
    if not s:
        return 0.0
    try:
        return float(font.getlength(s))
    except Exception:  # pragma: no cover
        box = font.getbbox(s)
        return float(box[2] - box[0])


def line_height(font: ImageFont.FreeTypeFont, spacing: float = 0.0, size: Optional[float] = None) -> float:
    """Height of one text line (ascent + descent) plus ``spacing * font_size``."""
    try:
        ascent, descent = font.getmetrics()
        h = float(ascent + descent)
    except Exception:  # pragma: no cover
        box = font.getbbox("Hg한")
        h = float(box[3] - box[1])
    if size is None:
        try:
            size = float(getattr(font, "size", h))
        except Exception:
            size = h
    return h + spacing * float(size)


def text_height(font: ImageFont.FreeTypeFont, s: str) -> float:
    """Ink height of a string (used for vertical centring inside boxes)."""
    box = font.getbbox(s) if s else (0, 0, 0, 0)
    return float(box[3] - box[1])


# --------------------------------------------------------------------------- wrapping
def _is_cjk(ch: str) -> bool:
    return bool(_CJK_RE.match(ch))


def tokenize(text: str) -> List[str]:
    """Split a paragraph into unbreakable units.

    * Latin / digit / symbol runs stay one word.
    * Every CJK character is its own unit.
    * Closing punctuation glues to the previous unit (never starts a line).
    * Opening punctuation glues to the next unit (never ends a line).
    * Spaces are dropped (callers re-join words with a space when needed).
    """
    raw: List[str] = []
    buf = ""
    for ch in text:
        if ch.isspace():
            if buf:
                raw.append(buf)
                buf = ""
            raw.append(" ")
            continue
        if _is_cjk(ch):
            if buf:
                raw.append(buf)
                buf = ""
            raw.append(ch)
        else:
            if ch in _CLOSING_PUNCT and not buf:
                # closing punctuation after a space or a CJK char: glue to previous unit
                if raw and raw[-1] != " ":
                    raw[-1] += ch
                elif raw and raw[-1] == " " and len(raw) >= 2:
                    raw[-2] += ch
                    raw.pop()
                else:
                    raw.append(ch)
            elif ch in _OPENING_PUNCT:
                buf += ch
            else:
                buf += ch
    if buf:
        raw.append(buf)

    # glue opening punct to the following unit; merge closing punct into previous unit
    units: List[str] = []
    pending_prefix = ""
    for tok in raw:
        if tok == " ":
            if pending_prefix:
                continue
            units.append(" ")
            continue
        if tok and all(c in _OPENING_PUNCT for c in tok):
            pending_prefix += tok
            continue
        if _CLOSING_PUNCT and tok[0] in _CLOSING_PUNCT and units and units[-1] != " " and not pending_prefix:
            units[-1] += tok
            continue
        units.append(pending_prefix + tok)
        pending_prefix = ""
    if pending_prefix:
        units.append(pending_prefix)
    # collapse duplicate spaces
    cleaned: List[str] = []
    for u in units:
        if u == " " and (not cleaned or cleaned[-1] == " "):
            continue
        cleaned.append(u)
    while cleaned and cleaned[-1] == " ":
        cleaned.pop()
    return cleaned


@dataclass
class WrapResult:
    lines: List[str]
    widths: List[float]
    max_width: float
    overflow: bool = False
    overflow_lines: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"lines": self.lines, "widths": self.widths, "max_width": self.max_width,
                "overflow": self.overflow, "overflow_lines": self.overflow_lines}


def _split_long_unit(unit: str, font: ImageFont.FreeTypeFont, max_width: float) -> List[str]:
    """Break a single unit that is wider than ``max_width`` character by character."""
    parts: List[str] = []
    cur = ""
    for ch in unit:
        trial = cur + ch
        if cur and text_width(font, trial) > max_width:
            parts.append(cur)
            cur = ch
        else:
            cur = trial
    if cur:
        parts.append(cur)
    return parts


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: float, max_lines: Optional[int] = None) -> WrapResult:
    """Wrap ``text`` (honouring explicit newlines) into lines no wider than ``max_width`` px.

    Returns every produced line; ``overflow=True`` when a single unbreakable
    glyph is wider than ``max_width`` or the line count exceeds ``max_lines``.
    """
    if max_width <= 0:
        max_width = 1.0
    lines: List[str] = []
    overflow_lines = 0
    paragraphs = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for para in paragraphs:
        if para.strip() == "":
            lines.append("")
            continue
        units = tokenize(para)
        cur = ""
        for unit in units:
            if unit == " ":
                if cur:
                    cur += " "
                continue
            trial = cur + unit
            if text_width(font, trial) <= max_width or not cur.strip():
                if not cur.strip() and text_width(font, unit) > max_width:
                    parts = _split_long_unit(unit, font, max_width)
                    for p in parts[:-1]:
                        lines.append(p)
                    cur = parts[-1]
                else:
                    cur = trial
            else:
                lines.append(cur.rstrip())
                if text_width(font, unit) > max_width:
                    parts = _split_long_unit(unit, font, max_width)
                    for p in parts[:-1]:
                        lines.append(p)
                    cur = parts[-1]
                else:
                    cur = unit
        if cur.strip() or not lines:
            lines.append(cur.rstrip())
    # trim leading/trailing spaces per line
    lines = [ln.strip() for ln in lines]
    widths = [text_width(font, ln) for ln in lines]
    overflow = any(w > max_width + 0.5 for w in widths)
    if max_lines is not None and len(lines) > max_lines:
        overflow_lines = len(lines) - max_lines
    return WrapResult(lines=lines, widths=widths, max_width=max_width, overflow=overflow, overflow_lines=overflow_lines)


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))
