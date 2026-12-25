"""Small shared helpers: colors, timecodes, hashing, JSON canonicalization."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Tuple


def parse_color(value: Any, default_alpha: int = 255) -> Tuple[int, int, int, int]:
    """Parse ``#RGB``, ``#RRGGBB``, ``#RRGGBBAA`` or a CSS named color to RGBA.

    Raises ``ValueError`` with a readable message for anything else.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"color must be a non-empty string, got {value!r}")
    s = value.strip()
    if s.lower() in ("none", "transparent"):
        return (0, 0, 0, 0)
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3 and all(c in "0123456789abcdefABCDEF" for c in h):
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), default_alpha)
        if len(h) in (6, 8) and all(c in "0123456789abcdefABCDEF" for c in h):
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            a = int(h[6:8], 16) if len(h) == 8 else default_alpha
            return (r, g, b, a)
        raise ValueError(f"invalid hex color {value!r} (use #RGB, #RRGGBB or #RRGGBBAA)")
    try:
        from PIL import ImageColor

        rgb = ImageColor.getrgb(s)
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]), default_alpha)
    except Exception as exc:  # pragma: no cover - depends on Pillow tables
        raise ValueError(f"invalid color {value!r}: {exc}") from exc


def is_valid_color(value: Any) -> bool:
    try:
        parse_color(value)
        return True
    except ValueError:
        return False


def timecode(t: float) -> str:
    """Format seconds as ``MM:SS.s`` (e.g. 62.35 -> ``01:02.3``)."""
    if t is None or not math.isfinite(t):
        return "--:--.-"
    neg = t < 0
    t = abs(float(t))
    m = int(t // 60)
    s = t - 60 * m
    out = f"{m:02d}:{s:04.1f}"
    return ("-" + out) if neg else out


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    """Stable hash of a JSON-compatible object (sorted keys, no whitespace)."""
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def round_floats(obj: Any, digits: int = 6) -> Any:
    """Recursively round floats (for deterministic manifests / fingerprints)."""
    if isinstance(obj, dict):
        return {k: round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, digits) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, digits)
    return obj
