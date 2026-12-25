"""Storyboard contact sheet (PNG) and the self-contained HTML timeline previewer.

* :func:`build_contact_sheet` renders sample frames of the timeline (with
  subtitles burned in exactly as the video will show them) and tiles them into
  a labelled PNG — one thumbnail per clip plus the endcard.
* :func:`build_html_player` writes a single offline HTML file: keyframes of each
  clip rendered without captions, a live caption overlay positioned/numbered
  with the same style rules as the renderer, a scrub bar, clip/subtitle
  inspector, pre-flight findings and the embedded timeline JSON.  No network
  requests, no external assets.
"""
from __future__ import annotations

import base64
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from .compose import Renderer, ffmpeg_binary
from .fonts import load_font
from .schema import Timeline
from .util import timecode

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "player.html"


# --------------------------------------------------------------------------- sampling
def sample_times(tl: Timeline, max_frames: int = 8) -> List[Tuple[float, str, str]]:
    """Pick representative times: one mid-shot frame per clip (+ endcard)."""
    if not tl.clips or tl.duration <= 0:
        return []
    clips = [c for c in tl.clips if c.duration > 0]
    if not clips:
        return []
    if len(clips) > max_frames:
        # evenly sample clips across the timeline
        idx = sorted({int(round(i * (len(clips) - 1) / (max_frames - 1))) for i in range(max_frames)})
        clips = [clips[i] for i in idx]
    out: List[Tuple[float, str, str]] = []
    for c in clips:
        frac = 0.55 if c.type == "endcard" else 0.45
        t = c.start + min(max(0.02, c.duration * frac), max(0.0, c.duration - 0.02))
        t = min(max(t, 0.0), max(0.0, tl.duration - 1e-3))
        out.append((t, c.id, c.type))
    return out


def pick_keyframes(tl: Timeline, max_total: int = 12) -> List[Dict[str, Any]]:
    """Keyframe {t, clip_id, frac} points for the HTML previewer."""
    clips = [c for c in tl.clips if c.duration > 0]
    if not clips:
        return []
    n = len(clips)
    per = max(1, min(3, max_total // max(1, n)))
    if n > max_total:
        clips = [clips[int(round(i * (n - 1) / (max_total - 1)))] for i in range(max_total)]
        per = 1
    fr: Dict[int, List[float]] = {1: [0.5], 2: [0.25, 0.75], 3: [0.12, 0.5, 0.88]}
    out: List[Dict[str, Any]] = []
    for c in clips:
        for f in fr[per]:
            t = c.start + min(c.duration * f, max(0.0, c.duration - 0.01))
            out.append({"t": round(t, 4), "clip_id": c.id, "frac": f})
    return out


# --------------------------------------------------------------------------- contact sheet
def build_contact_sheet(tl: Timeline, out_path: str | Path, *, renderer: Optional[Renderer] = None,
                        max_frames: int = 8, thumb_width: int = 480, columns: Optional[int] = None,
                        footer: str = "") -> Dict[str, Any]:
    own = renderer is None
    r = renderer or Renderer(tl)
    try:
        samples = sample_times(tl, max_frames)
        if not samples:
            raise ValueError("timeline has no clips to put on a storyboard")
        if columns is None:
            columns = min(3, max(1, math.ceil(math.sqrt(len(samples)))))
        columns = max(1, min(columns, len(samples)))
        thumbs = []
        for t, cid, ctype in samples:
            im = r.render_image(t)
            aspect = im.width / im.height
            tw = int(thumb_width)
            th = max(1, int(round(tw / aspect)))
            th = th + (th % 2)
            thumbs.append((t, cid, ctype, im.resize((tw, th), Image.LANCZOS)))
        tw, th = thumbs[0][3].size
        label_h = 44
        gap = 14
        margin = 22
        header_h = 66
        footer_h = 34 if footer else 16
        rows = math.ceil(len(thumbs) / columns)
        sheet_w = margin * 2 + columns * tw + (columns - 1) * gap
        sheet_h = header_h + margin + rows * (th + label_h) + (rows - 1) * gap + margin + footer_h
        sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 14, 20))
        draw = ImageDraw.Draw(sheet)
        title_font = load_font(24, "bold")
        sub_font = load_font(14, "regular")
        label_font = load_font(15, "bold")
        small_font = load_font(12, "regular")
        draw.text((margin, 16), tl.title or "Storyboard", font=title_font, fill=(240, 245, 250))
        sub = (f"{tl.width}x{tl.height} · {tl.fps:g} fps · {tl.duration:.2f} s · {len(tl.clips)} clips · "
               f"{len(tl.subtitles)} subtitles" + (f" · preset {tl.preset}" if tl.preset else ""))
        draw.text((margin, 45), sub, font=sub_font, fill=(143, 161, 179))
        for i, (t, cid, ctype, th_img) in enumerate(thumbs):
            col = i % columns
            row = i // columns
            x = margin + col * (tw + gap)
            y = header_h + margin + row * (th + label_h + gap)
            sheet.paste(th_img, (x, y))
            draw.rectangle([x, y + th - 24, x + 74, y + th], fill=(0, 0, 0))
            draw.text((x + 7, y + th - 21), timecode(t), font=small_font, fill=(255, 255, 255))
            draw.text((x, y + th + 5), f"{cid}", font=label_font, fill=(230, 237, 245))
            draw.text((x, y + th + 24), f"{ctype}  ·  t={t:.2f} s", font=small_font, fill=(143, 161, 179))
        if footer:
            draw.text((margin, sheet_h - footer_h + 8), footer, font=small_font, fill=(120, 136, 152))
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, "PNG", optimize=True)
        return {"path": str(out), "width": sheet_w, "height": sheet_h, "frames": len(thumbs),
                "samples": [{"t": round(t, 3), "clip_id": cid, "type": ct} for t, cid, ct, _ in thumbs]}
    finally:
        if own:
            r.close()


# --------------------------------------------------------------------------- HTML player
def _img_data_uri(img: Image.Image, fmt: str = "JPEG", quality: int = 78, max_width: int = 640) -> str:
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, max(1, int(round(img.height * ratio)))), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, fmt)
        mime = "image/" + fmt.lower()
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def subtitle_style_payload(tl: Timeline, sub: Any, cps_status: Optional[str]) -> Dict[str, Any]:
    st = tl.subtitle_style_for(sub)
    from .compose import cps_for_text

    c = cps_for_text(sub.text, sub.end - sub.start)
    return {
        "font_size": int(st.font_size), "font_weight": st.font_weight, "color": st.color,
        "stroke_color": st.stroke_color, "stroke_width": float(st.stroke_width),
        "box_color": st.box_color, "box_pad": float(st.box_pad), "box_radius": float(st.box_radius),
        "anchor": st.anchor, "margin_v": float(st.margin_v), "align": st.align,
        "max_lines": int(st.max_lines), "line_spacing": float(st.line_spacing),
        "cps_limit": float(st.max_cps), "warn_cps": float(st.warn_cps),
    }


def build_html_player(tl: Timeline, out_path: str | Path, *, renderer: Optional[Renderer] = None,
                      validation: Optional[Dict[str, Any]] = None, video_path: Optional[str | Path] = None,
                      embed_video: str = "auto", embed_video_max_bytes: int = 2_500_000,
                      embed_audio_max_bytes: int = 1_500_000, spec_path: Optional[str] = None,
                      max_keyframes: int = 12, audio_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write the self-contained HTML timeline previewer and return metadata about it."""
    own = renderer is None
    r = renderer or Renderer(tl)
    try:
        # ---- keyframes (captions are NOT burned in: the HTML draws live captions)
        keyframes: List[Dict[str, Any]] = []
        for k in pick_keyframes(tl, max_keyframes):
            arr = r.render(k["t"], subtitles=False)
            img = Image.fromarray(arr, mode="RGB")
            keyframes.append({"t": k["t"], "clipId": k["clip_id"], "src": _img_data_uri(img, "JPEG", 76, 640)})
        if not keyframes:
            # degenerate timeline: one background frame
            arr = r.render(0.0, subtitles=False)
            keyframes.append({"t": 0.0, "clipId": (tl.clips[0].id if tl.clips else ""),
                              "src": _img_data_uri(Image.fromarray(arr, mode="RGB"), "JPEG", 76, 640)})

        # ---- captions
        v_findings = validation.get("findings", []) if validation else []
        sub_status: Dict[int, str] = {}
        for f in v_findings:
            if "subtitle_index" in f:
                if f["severity"] == "error":
                    sub_status[f["subtitle_index"]] = "error"
                elif sub_status.get(f["subtitle_index"]) != "error":
                    sub_status[f["subtitle_index"]] = "warn"
        subs_payload = []
        for s in tl.subtitles:
            st = subtitle_style_payload(tl, s, sub_status.get(s.index))
            from .compose import cps_for_text

            c = cps_for_text(s.text, s.end - s.start)
            status = sub_status.get(s.index) or ("ok")
            subs_payload.append({"index": s.index, "start": round(s.start, 3), "end": round(s.end, 3),
                                 "text": s.text, "style": st, "cps": c["cps"], "status": status})

        clips_payload = [{
            "id": c.id, "type": c.type, "start": round(c.start, 3), "end": round(c.end, 3),
            "transition": (c.transition_in.type if c.transition_in else None),
        } for c in tl.clips]

        # ---- audio
        audio_payload: Optional[Dict[str, Any]] = None
        if audio_override is not None:
            audio_payload = audio_override
        elif tl.audio is not None and tl.audio.bgm_path is not None and tl.audio.bgm_path.exists():
            au = tl.audio
            entry: Dict[str, Any] = {"name": au.bgm, "volume": au.volume, "fade_in": au.fade_in,
                                     "fade_out": au.fade_out, "start": au.start, "embedded": False}
            size = au.bgm_path.stat().st_size
            if size <= embed_audio_max_bytes:
                mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aac": "audio/aac",
                        ".ogg": "audio/ogg", ".flac": "audio/flac"}.get(au.bgm_path.suffix.lower(), "audio/wav")
                entry["data"] = f"data:{mime};base64," + base64.b64encode(au.bgm_path.read_bytes()).decode("ascii")
                entry["embedded"] = True
            audio_payload = entry

        # ---- video
        video_payload: Optional[Dict[str, Any]] = None
        if video_path is not None:
            vp = Path(video_path)
            if vp.exists():
                size = vp.stat().st_size
                if embed_video == "always" or (embed_video == "auto" and size <= embed_video_max_bytes):
                    video_payload = {"embedded": True, "name": vp.name,
                                     "data": "data:video/mp4;base64," + base64.b64encode(vp.read_bytes()).decode("ascii")}
                else:
                    try:
                        rel = Path(out_path).resolve().parent
                        href = Path(vp).resolve().relative_to(rel).as_posix()
                    except ValueError:
                        href = Path(vp).resolve().as_uri()
                    video_payload = {"embedded": False, "href": href, "name": vp.name}

        val_payload = None
        if validation is not None:
            val_payload = {"errors": validation.get("errors", 0), "warnings": validation.get("warnings", 0),
                           "findings": [{k: f.get(k) for k in ("code", "severity", "message", "suggestion")}
                                        for f in v_findings][:60]}
        source_display = spec_path
        if spec_path:
            try:
                import os

                source_display = Path(os.path.relpath(Path(spec_path).resolve(), Path(out_path).resolve().parent)).as_posix()
            except ValueError:
                source_display = spec_path
        data = {
            "meta": {"title": tl.title, "width": tl.width, "height": tl.height, "fps": tl.fps,
                     "duration": round(tl.duration, 3), "preset": tl.preset, "background": tl.background,
                     "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
            "style": {"safe_zone": tl.style.safe_zone.to_dict(), "accent_color": tl.style.accent_color,
                      "font": r.subtitle_layout(tl.subtitles[0]).font_name if tl.subtitles else ""},
            "clips": clips_payload,
            "subtitles": subs_payload,
            "keyframes": keyframes,
            "audio": audio_payload,
            "video": video_payload,
            "validation": val_payload,
            "spec": tl.to_dict(),
            "source": source_display,
        }
        data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        template = TEMPLATE_PATH.read_text(encoding="utf-8")
        title_esc = (tl.title or "Timeline").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        html = template.replace("@@TITLE@@", title_esc).replace("@@DATA@@", "window.__TIMELINE__ = " + data_json + ";")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        return {"path": str(out), "bytes": out.stat().st_size, "keyframes": len(keyframes),
                "audio_embedded": bool(audio_payload and audio_payload.get("embedded")),
                "video_embedded": bool(video_payload and video_payload.get("embedded"))}
    finally:
        if own:
            r.close()
