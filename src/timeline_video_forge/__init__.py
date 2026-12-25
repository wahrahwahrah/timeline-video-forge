"""timeline_video_forge: deterministic video rendering from a declarative timeline.

Public API
----------
schema       load / normalize ``timeline.json`` and HTML ``data-clip`` markup
presets      ``drone-showreel`` (16:9), ``shorts-vertical`` (9:16), ``product-launch`` (1:1)
fonts        font discovery (CJK aware), text measurement and wrapping
compose      frame renderer: scenes, Ken Burns, transitions, titles, subtitles, endcard
validate     pre-flight validator and audit (overlaps, gaps, assets, CPS, safe zone, font overflow)
render       render pipeline: MP4 via FFmpeg, frame-sequence fallback, GIF, storyboard, HTML previewer
diff         ``forge diff old.json new.json`` — changed time ranges and partial re-render hints
storyboard   contact-sheet PNG + self-contained HTML timeline previewer
"""

__version__ = "0.1.0"
__author__ = "Seokjong Yoon"

from .presets import PRESETS, get_preset, list_presets  # noqa: F401
