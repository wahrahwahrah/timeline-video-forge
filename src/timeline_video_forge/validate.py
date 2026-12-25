"""Pre-flight validator and audit for timeline specs.

``forge validate timeline.json`` runs every check before a frame is rendered:

* timeline structure — scene overlap beyond declared transitions, uncovered gaps,
  zero/negative clip lengths, transition length vs shot length, duplicate ids
* assets — missing image / video / logo / BGM files, unreadable images, remote URLs
* text — font overflow (lines / width) for subtitles, titles and endcards, reading
  speed (CPS) against the style's ``max_cps`` / ``warn_cps``, subtitle timing and
  overlap, safe-zone intrusion measured in pixels
* geometry — odd frame dimensions (auto-padded to even for libx264), video clips
  without an FFmpeg backend, audio fades longer than the timeline

Every finding carries a machine-readable ``code``, a ``severity`` and — where it
helps an agent — a ``suggestion`` with the concrete fix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .compose import (
    Renderer, cps_for_text, ffmpeg_binary, layout_endcard, layout_subtitle, layout_title,
)
from .fonts import contains_cjk, discover_font, system_font_report
from .presets import PRESETS
from .schema import (
    Clip, Subtitle, Timeline, load_timeline, make_issue,
)

SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
EPS = 1e-6


@dataclass
class ValidationReport:
    ok: bool
    strict_ok: bool
    errors: int
    warnings: int
    findings: List[Dict[str, Any]] = field(default_factory=list)
    audit: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    spec: Optional[str] = None
    strict: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "strict_ok": self.strict_ok, "strict": self.strict,
            "spec": self.spec, "errors": self.errors, "warnings": self.warnings,
            "summary": self.summary, "audit": self.audit, "findings": self.findings,
        }

    def exit_code(self, strict: Optional[bool] = None) -> int:
        use_strict = self.strict if strict is None else strict
        if self.errors > 0:
            return 1
        if use_strict and self.warnings > 0:
            return 1
        return 0


def _sev_rank(i: Dict[str, Any]) -> int:
    return SEVERITY_ORDER.get(i.get("severity", "error"), 3)


def _check_image_readable(path: Path, clip_id: str, findings: List[Dict[str, Any]], label: str = "image") -> Optional[Tuple[int, int]]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size
    except Exception as exc:
        findings.append(make_issue("E_ASSET_UNREADABLE", f"clip {clip_id!r}: {label} {path.name} cannot be decoded: {exc}",
                                   clip_id=clip_id, path=str(path)))
        return None


def validate_timeline_obj(tl: Optional[Timeline], load_issues: Optional[List[Dict[str, Any]]] = None, *,
                          spec_path: Optional[str] = None, strict: bool = False,
                          ffmpeg_available: Optional[bool] = None) -> ValidationReport:
    findings: List[Dict[str, Any]] = []
    for i in (load_issues if load_issues is not None else []):
        ii = dict(i)
        ii.setdefault("severity", "error")
        findings.append(ii)

    if tl is None:
        findings.sort(key=_sev_rank)
        errors = sum(1 for f in findings if f["severity"] == "error")
        warnings = sum(1 for f in findings if f["severity"] == "warning")
        return ValidationReport(ok=False, strict_ok=False, errors=errors, warnings=warnings, findings=findings,
                                audit={}, summary={}, spec=spec_path, strict=strict)

    W, H = tl.width, tl.height
    if ffmpeg_available is None:
        ffmpeg_available = ffmpeg_binary() is not None
    safe_rect = tl.style.safe_zone.rect(W, H)
    sx0, sy0, sx1, sy1 = safe_rect
    duration = tl.duration

    # ---- geometry
    if tl.size_is_odd:
        ow, oh = tl.output_size
        findings.append(make_issue(
            "W_ODD_DIMENSION",
            f"frame size {W}x{H} has an odd side; frames will be padded to {ow}x{oh} (even) so libx264 / yuv420p accepts the stream",
            severity="warning", suggestion=f"set width/height to {ow}x{oh} to avoid the 1 px pad"))

    # ---- clip sequence checks
    clips_sorted = sorted(tl.clips, key=lambda c: (c.start, c.id))
    if clips_sorted:
        first = clips_sorted[0]
        if first.start > EPS:
            findings.append(make_issue(
                "E_GAP", f"{first.start:.3f} s gap at the start: nothing is shown from 0.000 s to {first.start:.3f} s",
                clip_id=first.id, time_range=[0.0, round(first.start, 3)],
                suggestion=f"set clip {first.id!r} start to 0 or add a clip that covers the opening"))
        if first.transition_in is not None and first.transition_in.overlaps_previous:
            findings.append(make_issue(
                "W_TRANSITION_ON_FIRST",
                f"first clip {first.id!r} declares a {first.transition_in.type} of {first.transition_in.duration:g} s but there is no previous clip; it is rendered as a fade from the background",
                severity="warning", clip_id=first.id,
                suggestion="use transition_in type 'fade' on the first clip"))
    for idx, c in enumerate(clips_sorted):
        if c.start < -EPS:
            findings.append(make_issue("E_CLIP_RANGE", f"clip {c.id!r} starts before 0 s ({c.start:.3f} s)", clip_id=c.id))
        tr = c.transition_in
        if tr is not None:
            if tr.duration <= 0:
                findings.append(make_issue("E_TRANSITION", f"clip {c.id!r}: transition duration must be > 0 s (got {tr.duration:g})",
                                           clip_id=c.id, suggestion="remove the transition or set a positive duration"))
            prev = clips_sorted[idx - 1] if idx > 0 else None
            if prev is not None and tr.duration > 0:
                shorter = min(prev.duration, c.duration)
                if tr.duration > shorter + EPS:
                    findings.append(make_issue(
                        "E_TRANSITION_TOO_LONG",
                        f"clip {c.id!r}: transition {tr.type} {tr.duration:g} s is longer than the shorter adjacent shot ({shorter:g} s)",
                        clip_id=c.id, suggestion=f"use a duration <= {shorter / 2:g} s (half the shorter shot) or lengthen the shots"))
                elif shorter > 0 and tr.duration > 0.5 * shorter + EPS:
                    findings.append(make_issue(
                        "W_TRANSITION_LONG",
                        f"clip {c.id!r}: transition {tr.duration:g} s is more than half of the shorter adjacent shot ({shorter:g} s)",
                        severity="warning", clip_id=c.id,
                        suggestion=f"use <= {0.5 * shorter:g} s so the shot has time to read"))
    for a, b in zip(clips_sorted[:-1], clips_sorted[1:]):
        overlap = a.end - b.start
        expected = b.overlap_in_duration()
        if overlap > expected + EPS:
            extra = overlap - expected
            sugg = f"move clip {b.id!r} to start {a.end - expected:.3f} s" if expected > 0 else \
                   f"move clip {b.id!r} to start {a.end:.3f} s (or add a transition_in to make the overlap intentional)"
            findings.append(make_issue(
                "E_CLIP_OVERLAP",
                f"clips {a.id!r} and {b.id!r} overlap by {overlap:.3f} s but only {expected:.3f} s is covered by a transition",
                clip_id=b.id, time_range=[round(b.start, 3), round(a.end, 3)], suggestion=sugg))
        elif overlap < -EPS:
            gap = -overlap
            sugg = f"move clip {b.id!r} to start {a.end - expected:.3f} s" if expected > 0 else \
                   f"move clip {b.id!r} to start {a.end:.3f} s or insert a solid clip for the pause"
            findings.append(make_issue(
                "E_GAP",
                f"{gap:.3f} s gap between clip {a.id!r} (ends {a.end:.3f} s) and clip {b.id!r} (starts {b.start:.3f} s)"
                + (f" — its {b.transition_in.type} needs them to overlap by {expected:g} s" if expected > 0 else ""),
                clip_id=b.id, time_range=[round(a.end, 3), round(b.start, 3)], suggestion=sugg))
        elif overlap < expected - EPS:
            findings.append(make_issue(
                "E_TRANSITION_OVERLAP",
                f"clip {b.id!r} declares a {b.transition_in.type} of {expected:g} s but overlaps {a.id!r} by only {max(overlap, 0):.3f} s",
                clip_id=b.id, time_range=[round(b.start, 3), round(b.start + expected, 3)],
                suggestion=f"move clip {b.id!r} to start {a.end - expected:.3f} s"))

    # ---- per-clip checks (assets, text, endcard)
    audit_titles: List[Dict[str, Any]] = []
    audit_endcards: List[Dict[str, Any]] = []
    has_cjk_text = False
    for clip in tl.clips:
        if clip.type in ("image", "video") and clip.source_path is not None:
            if not clip.source_path.exists():
                findings.append(make_issue(
                    "E_MISSING_ASSET", f"clip {clip.id!r}: {clip.type} asset not found: {clip.source}",
                    clip_id=clip.id, path=str(clip.source_path),
                    suggestion="fix the path (relative to the spec file) or add the file"))
            elif clip.type == "image":
                size = _check_image_readable(clip.source_path, clip.id, findings, "image")
                if size is not None and (size[0] < 64 or size[1] < 64):
                    findings.append(make_issue(
                        "W_ASSET_SMALL", f"clip {clip.id!r}: image is only {size[0]}x{size[1]} px and will be upscaled to {W}x{H}",
                        severity="warning", clip_id=clip.id))
            elif clip.type == "video" and not ffmpeg_available:
                findings.append(make_issue(
                    "E_VIDEO_REQUIRES_FFMPEG", f"clip {clip.id!r}: video clips need FFmpeg to decode frames, but FFmpeg was not found",
                    clip_id=clip.id, suggestion="install ffmpeg or convert the clip to an image sequence / gradient scene"))
        if clip.type == "endcard":
            if clip.logo_path is not None:
                if not clip.logo_path.exists():
                    findings.append(make_issue("E_MISSING_ASSET", f"endcard {clip.id!r}: logo not found: {clip.logo}",
                                               clip_id=clip.id, path=str(clip.logo_path)))
                else:
                    _check_image_readable(clip.logo_path, clip.id, findings, "logo")
            logo_size = None
            if clip.logo_path is not None and clip.logo_path.exists():
                try:
                    from PIL import Image
                    with Image.open(clip.logo_path) as im:
                        logo_size = im.size
                except Exception:
                    logo_size = None
            try:
                elay = layout_endcard(tl, clip, logo_size)
            except Exception as exc:  # pragma: no cover - defensive
                findings.append(make_issue("E_INTERNAL", f"endcard {clip.id!r}: text layout failed: {exc}", clip_id=clip.id))
                continue
            a = elay.to_audit()
            a["clip_id"] = clip.id
            audit_endcards.append(a)
            if elay.overflow:
                findings.append(make_issue(
                    "E_FONT_OVERFLOW", f"endcard {clip.id!r}: text needs more lines than its limit even after shrinking to 55 %",
                    clip_id=clip.id, suggestion="shorten the title / subtitle or raise title_size / subtitle_size in the spec"))
            if elay.width_overflow:
                findings.append(make_issue(
                    "E_FONT_OVERFLOW", f"endcard {clip.id!r}: a word is wider than the safe width even after shrinking — enable more wrapping room",
                    clip_id=clip.id, suggestion="shorten a long unbreakable token (URL / email) or reduce its font size"))
            intr = {k: v for k, v in elay.safe_intrusion_px.items() if v > 0}
            if intr:
                findings.append(make_issue(
                    "E_SAFE_ZONE", f"endcard {clip.id!r}: text/logo intrudes into the safe zone by {intr} px",
                    clip_id=clip.id, safe_zone_intrusion_px=intr,
                    suggestion="shorten the text block or reduce title_size / logo_scale"))
            for txt in [clip.title, clip.subtitle, clip.cta]:
                if txt and contains_cjk(txt):
                    has_cjk_text = True
        # titles
        for ti, tb in enumerate(clip.titles):
            try:
                tlay = layout_title(tl, clip, tb, ti)
            except Exception as exc:  # pragma: no cover
                findings.append(make_issue("E_INTERNAL", f"clip {clip.id!r}: title layout failed: {exc}", clip_id=clip.id))
                continue
            ta = tlay.to_audit()
            ta["start"] = round(clip.start + tb.start, 3)
            ta["end"] = round(clip.start + tb.end, 3)
            audit_titles.append(ta)
            if tb.end <= tb.start + EPS:
                findings.append(make_issue("E_TITLE_RANGE", f"clip {clip.id!r}: title {ti} ends ({tb.end:g} s) before it starts ({tb.start:g} s)",
                                           clip_id=clip.id))
            elif tb.start < -EPS or tb.end > clip.duration + 0.05:
                findings.append(make_issue("W_TITLE_RANGE", f"clip {clip.id!r}: title {ti} shows outside its clip (local {tb.start:g}–{tb.end:g} s of {clip.duration:g} s)",
                                           severity="warning", clip_id=clip.id))
            if tlay.overflow or tlay.width_overflow:
                findings.append(make_issue(
                    "E_FONT_OVERFLOW", f"clip {clip.id!r}: title {ti} ({tb.text[:40]!r}) overflows its box even after shrinking by 50 %",
                    clip_id=clip.id, suggestion="shorten the title or lower titles[].size"))
            intr = {k: v for k, v in tlay.safe_intrusion_px.items() if v > 0}
            if intr:
                findings.append(make_issue(
                    "E_SAFE_ZONE", f"clip {clip.id!r}: title {ti} ({tb.text[:40]!r}) intrudes into the safe zone by {intr} px",
                    clip_id=clip.id, safe_zone_intrusion_px=intr,
                    suggestion="change the title position / max_width or lower titles[].size"))
            if contains_cjk(tb.text) or (tb.subtext and contains_cjk(tb.subtext)):
                has_cjk_text = True
        if clip.type in ("solid", "gradient", "endcard") and clip.ken_burns_explicit and not clip.ken_burns.is_identity():
            findings.append(make_issue("W_KEN_BURNS_UNUSED", f"clip {clip.id!r}: ken_burns has no effect on a {clip.type} clip",
                                       severity="warning", clip_id=clip.id))

    # ---- subtitles
    audit_subs: List[Dict[str, Any]] = []
    sub_layouts = []
    renderer = Renderer(tl)
    try:
        for sub in tl.subtitles:
            if sub.end <= sub.start + EPS:
                findings.append(make_issue("E_SUBTITLE_RANGE", f"subtitle {sub.index}: end ({sub.end:g} s) must be after start ({sub.start:g} s)",
                                           subtitle_index=sub.index))
                continue
            if sub.start < -EPS:
                findings.append(make_issue("E_SUBTITLE_RANGE", f"subtitle {sub.index}: starts before 0 s ({sub.start:g} s)", subtitle_index=sub.index,
                                           suggestion=f"set start to 0 and keep the duration ({sub.end - sub.start:.2f} s)"))
            if sub.end > duration + 0.05:
                findings.append(make_issue("E_SUBTITLE_RANGE", f"subtitle {sub.index}: ends at {sub.end:.3f} s but the timeline ends at {duration:.3f} s — it would be cut off",
                                           subtitle_index=sub.index, time_range=[round(sub.start, 3), round(sub.end, 3)],
                                           suggestion=f"set end to {duration:.3f} s or extend the last clip"))
            lay = renderer.subtitle_layout(sub)
            sub_layouts.append((sub, lay))
            st = lay.style
            a = lay.to_audit()
            a["start"] = round(sub.start, 3)
            a["end"] = round(sub.end, 3)
            cps = lay.cps["cps"]
            if cps > st.max_cps + 1e-9:
                need = lay.cps["chars"] / max(st.max_cps, 1e-6)
                a["status"] = "error"
                findings.append(make_issue(
                    "E_CPS", f"subtitle {sub.index}: {cps:.1f} CPS exceeds the limit {st.max_cps:g} CPS ({lay.cps['chars']} chars in {sub.end - sub.start:.2f} s)",
                    subtitle_index=sub.index, time_range=[round(sub.start, 3), round(sub.end, 3)], cps=cps, max_cps=st.max_cps,
                    suggestion=f"show it for at least {need:.2f} s (end >= {sub.start + need:.2f} s) or shorten the text to <= {int(st.max_cps * (sub.end - sub.start))} chars"))
            elif cps > st.warn_cps + 1e-9:
                a["status"] = "warn"
                findings.append(make_issue(
                    "W_CPS", f"subtitle {sub.index}: {cps:.1f} CPS is above the comfortable reading speed {st.warn_cps:g} CPS",
                    severity="warning", subtitle_index=sub.index, time_range=[round(sub.start, 3), round(sub.end, 3)], cps=cps, warn_cps=st.warn_cps,
                    suggestion=f"extend to >= {lay.cps['chars'] / st.warn_cps:.2f} s or shorten the text"))
            else:
                a["status"] = "ok"
            if sub.end - sub.start < 0.7:
                findings.append(make_issue(
                    "W_SUBTITLE_SHORT", f"subtitle {sub.index}: only {(sub.end - sub.start):.2f} s on screen — under 0.7 s viewers cannot notice it",
                    severity="warning", subtitle_index=sub.index,
                    suggestion=f"extend end to at least {sub.start + 0.7:.2f} s"))
            if lay.overflow_lines > 0:
                findings.append(make_issue(
                    "E_FONT_OVERFLOW", f"subtitle {sub.index}: {len(lay.lines)} lines exceed max_lines={st.max_lines} even after shrinking from {st.font_size} px to {lay.font_size} px",
                    subtitle_index=sub.index,
                    suggestion=f"shorten the text, split it into two subtitles, raise max_lines to {len(lay.lines)}, or lower style.subtitle.font_size"))
            if lay.width_overflow:
                findings.append(make_issue(
                    "E_FONT_OVERFLOW", f"subtitle {sub.index}: a line is wider than the safe width even after shrinking to {lay.font_size} px",
                    subtitle_index=sub.index, suggestion="shorten a long token without spaces or lower font_size"))
            intr = {k: v for k, v in lay.safe_intrusion_px.items() if v > 0}
            if intr:
                findings.append(make_issue(
                    "E_SAFE_ZONE", f"subtitle {sub.index}: caption box intrudes into the safe zone by {intr} px",
                    subtitle_index=sub.index, safe_zone_intrusion_px=intr,
                    suggestion=f"increase style.subtitle.margin_v to >= {st.margin_v + max(intr.values()):.0f} px (now {st.margin_v:g} px), or lower font_size / max_lines"))
            if contains_cjk(sub.text):
                has_cjk_text = True
            audit_subs.append(a)
        # subtitle overlaps
        ordered = sorted([(s, l) for s, l in sub_layouts], key=lambda p: p[0].start)
        for (sa, _), (sb, _) in zip(ordered[:-1], ordered[1:]):
            ov = sa.end - sb.start
            if ov > 0.05:
                findings.append(make_issue(
                    "W_SUBTITLE_OVERLAP", f"subtitles {sa.index} and {sb.index} overlap by {ov:.2f} s — both will be drawn on top of each other",
                    severity="warning", subtitle_index=sb.index, time_range=[round(sb.start, 3), round(sa.end, 3)],
                    suggestion=f"trim subtitle {sa.index} to end at {sb.start:.2f} s or move subtitle {sb.index} later"))
        # title vs subtitle overlap (box rect intersection in time and space)
        for sub, lay in sub_layouts:
            for clip, tb, ti in [(c, t, i) for c in tl.clips for i, t in enumerate(c.titles)]:
                t_start, t_end = clip.start + tb.start, clip.start + tb.end
                ov_t = min(sub.end, t_end) - max(sub.start, t_start)
                if ov_t <= 0.05:
                    continue
                tlay = renderer.title_layout(clip, ti)
                ix = min(lay.box[2], tlay.box[2]) - max(lay.box[0], tlay.box[0])
                iy = min(lay.box[3], tlay.box[3]) - max(lay.box[1], tlay.box[1])
                if ix > 4 and iy > 4:
                    findings.append(make_issue(
                        "W_TITLE_SUBTITLE_OVERLAP",
                        f"subtitle {sub.index} and title {ti} of clip {clip.id!r} are on screen together for {ov_t:.2f} s and their boxes overlap",
                        severity="warning", clip_id=clip.id, subtitle_index=sub.index,
                        suggestion="stagger the timings or move the title (position 'top' / 'lower-third' / custom y)"))
    finally:
        renderer.close()

    # ---- audio
    if tl.audio is not None:
        au = tl.audio
        if au.bgm_path is None or not au.bgm_path.exists():
            findings.append(make_issue("E_MISSING_ASSET", f"audio BGM not found: {au.bgm}", path=str(au.bgm_path)))
        elif au.bgm_path.is_file() and au.bgm_path.stat().st_size == 0:
            findings.append(make_issue("E_MISSING_ASSET", f"audio BGM file is empty (0 bytes): {au.bgm}", path=str(au.bgm_path)))
        if au.fade_in + au.fade_out > duration + EPS and duration > 0:
            findings.append(make_issue(
                "W_AUDIO_FADE", f"BGM fade_in ({au.fade_in:g} s) + fade_out ({au.fade_out:g} s) is longer than the timeline ({duration:.2f} s)",
                severity="warning", suggestion=f"reduce the fades so their sum is <= {duration:.2f} s"))
        if au.start >= duration - EPS and duration > 0:
            findings.append(make_issue(
                "W_AUDIO_START", f"BGM starts at {au.start:g} s but the timeline ends at {duration:.2f} s — no audio will be heard",
                severity="warning", suggestion="set audio.start to 0"))
        if not ffmpeg_available:
            findings.append(make_issue(
                "W_AUDIO_REQUIRES_FFMPEG", "FFmpeg was not found: the BGM cannot be muxed into an MP4 here — the frame-sequence fallback writes render_with_ffmpeg.sh for a machine that has FFmpeg",
                severity="warning"))

    # ---- fonts
    res = discover_font(tl.style.font, "bold")
    font_report = {**res.to_dict(), "korean_capable": res.has_cjk}
    if res.source == "missing":
        findings.append(make_issue("E_FONT_NOT_FOUND", f"font {tl.style.font!r} was not found; set style.font to an existing .ttf/.otf path or a font family installed on this machine",
                                   suggestion="remove style.font to use the auto-discovered font"))
    elif not res.has_cjk and has_cjk_text:
        findings.append(make_issue(
            "W_FONT_NO_CJK", f"no Korean-capable font found (using {res.name}); Hangul text will render as empty boxes",
            severity="warning", suggestion="pass --font /path/to/NotoSansCJKkr-Regular.ttf or set TIMELINE_FORGE_FONT"))

    # ---- summary & audit
    gaps = sum(1 for f in findings if f["code"] == "E_GAP")
    findings.sort(key=_sev_rank)
    errors = sum(1 for f in findings if f["severity"] == "error")
    warnings = sum(1 for f in findings if f["severity"] == "warning")
    summary = {
        "title": tl.title,
        "preset": tl.preset,
        "duration_s": round(duration, 3),
        "fps": tl.fps,
        "resolution": [W, H],
        "output_resolution": list(tl.output_size),
        "padded_for_even": tl.size_is_odd,
        "frame_count": tl.frame_count,
        "clips": len(tl.clips),
        "subtitles": len(tl.subtitles),
        "titles": len(audit_titles),
        "has_audio": tl.audio is not None,
        "font": font_report,
        "format": {"aspect": _aspect_label(W, H), "preset_known": tl.preset in PRESETS if tl.preset else None},
        "source_format": tl.source_format,
    }
    audit = {
        "safe_zone": {"top_px": round(sy0, 1), "bottom_px": round(sy1, 1), "left_px": round(sx0, 1), "right_px": round(sx1, 1),
                      "rect": [round(v, 1) for v in safe_rect], "fractions": tl.style.safe_zone.to_dict()},
        "subtitles": audit_subs,
        "titles": audit_titles,
        "endcards": audit_endcards,
        "clip_sequence": [{"id": c.id, "type": c.type, "start": round(c.start, 3), "end": round(c.end, 3),
                           "transition_in": c.transition_in.to_dict() if c.transition_in else None} for c in clips_sorted],
    }
    ok = errors == 0
    strict_ok = ok and (warnings == 0 if strict else True)
    return ValidationReport(ok=ok, strict_ok=strict_ok, errors=errors, warnings=warnings, findings=findings,
                            audit=audit, summary=summary, spec=spec_path, strict=strict)


def _aspect_label(w: int, h: int) -> str:
    from math import gcd

    g = gcd(int(w), int(h)) or 1
    return f"{w // g}:{h // g}"


def validate_path(path: str | Path, *, strict: bool = False, ffmpeg_available: Optional[bool] = None) -> ValidationReport:
    tl, issues = load_timeline(path)
    return validate_timeline_obj(tl, issues, spec_path=str(path), strict=strict, ffmpeg_available=ffmpeg_available)


def format_report_text(report: ValidationReport, *, max_findings: int = 200) -> str:
    """Human-readable summary for ``forge validate``."""
    lines: List[str] = []
    s = report.summary
    if s:
        lines.append(f"Timeline: {s.get('title')!r}  preset={s.get('preset') or '-'}  {s.get('resolution', [0, 0])[0]}x{s.get('resolution', [0, 0])[1]} @ {s.get('fps'):g} fps  "
                     f"duration {s.get('duration_s'):g} s ({s.get('frame_count')} frames)")
        if s.get("padded_for_even"):
            lines.append(f"  odd resolution -> output padded to {s['output_resolution'][0]}x{s['output_resolution'][1]}")
        f = s.get("font", {})
        lines.append(f"  font: {f.get('name')} ({f.get('source')}, korean={'yes' if f.get('has_cjk') else 'no'})  |  clips={s.get('clips')}  subtitles={s.get('subtitles')}  titles={s.get('titles')}  audio={'yes' if s.get('has_audio') else 'no'}")
        sz = report.audit.get("safe_zone", {})
        if sz:
            lines.append(f"  safe zone: L{sz['left_px']} T{sz['top_px']} R{sz['right_px']} B{sz['bottom_px']} px")
    status = "OK" if report.ok and (report.strict_ok or not report.strict) else "FAILED"
    lines.append(f"{status}: {report.errors} error(s), {report.warnings} warning(s)" + (" [strict]" if report.strict else ""))
    if report.findings:
        lines.append("")
        for i, fnd in enumerate(report.findings[:max_findings]):
            sev = fnd.get("severity", "error").upper()
            extra = f" t={fnd['time_range']}" if "time_range" in fnd else ""
            lines.append(f"[{sev}] {fnd['code']}: {fnd['message']}{extra}")
            if fnd.get("suggestion"):
                lines.append(f"        -> {fnd['suggestion']}")
        if len(report.findings) > max_findings:
            lines.append(f"... and {len(report.findings) - max_findings} more (use --json for the full list)")
    aud = report.audit.get("subtitles") or []
    if aud:
        lines.append("")
        lines.append("Subtitle audit (CPS = visible chars/s; spaces excluded):")
        lines.append(f"  {'#':>2s} {'start':>7s} {'end':>7s} {'dur':>5s} {'chars':>5s} {'CPS':>5s} {'lines':>5s} {'px':>4s} {'status':>6s}")
        for a in aud:
            dur = (a.get("end", 0) - a.get("start", 0)) if a.get("start") is not None else 0
            lines.append(f"  {a['index']:2d} {a.get('start', 0):7.2f} {a.get('end', 0):7.2f} {dur:5.2f} {a['chars']:5d} {a['cps']:5.1f} {a['lines']:5d} {a['font_size_used']:4d} {a.get('status', ''):>6s}")
    return "\n".join(lines)
