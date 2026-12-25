"""Easing curves used by Ken Burns moves, transitions and fades.

All functions map ``u in [0, 1]`` to a value in ``[0, 1]`` and are clamped so
that floating point overshoot can never leak outside the frame.
"""
from __future__ import annotations

import math

EASING_NAMES = (
    "linear",
    "ease-in",
    "ease-out",
    "ease-in-out",
    "ease-in-cubic",
    "ease-out-cubic",
    "ease-in-out-cubic",
    "ease-out-expo",
)


def clamp01(u: float) -> float:
    if u != u:  # NaN
        return 0.0
    return 0.0 if u < 0.0 else 1.0 if u > 1.0 else float(u)


def ease(name: str, u: float) -> float:
    """Evaluate a named easing curve at ``u`` (clamped to [0, 1])."""
    x = clamp01(u)
    n = (name or "linear").strip().lower().replace("_", "-")
    if n in ("linear", "none"):
        return x
    if n == "ease-in":
        return x * x
    if n == "ease-out":
        return 1.0 - (1.0 - x) * (1.0 - x)
    if n == "ease-in-out":
        # smoothstep (cubic Hermite): 3u^2 - 2u^3
        return x * x * (3.0 - 2.0 * x)
    if n == "ease-in-cubic":
        return x ** 3
    if n == "ease-out-cubic":
        return 1.0 - (1.0 - x) ** 3
    if n == "ease-in-out-cubic":
        if x < 0.5:
            return 4.0 * x ** 3
        return 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0
    if n == "ease-out-expo":
        return 1.0 if x >= 1.0 else 1.0 - math.pow(2.0, -10.0 * x)
    raise ValueError(f"unknown easing {name!r}; choose from {list(EASING_NAMES)}")


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def progress(t: float, start: float, duration: float, easing: str = "linear") -> float:
    """Eased progress of ``t`` through the window ``[start, start+duration]``."""
    if duration <= 0:
        return 1.0 if t >= start else 0.0
    return ease(easing, (t - start) / duration)
