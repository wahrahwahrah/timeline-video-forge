"""Render pipeline: frames -> MP4 (FFmpeg) with a frame-sequence fallback, GIF, storyboard, HTML previewer, manifest.

* **MP4 path** — frames are composed with Pillow/NumPy, padded to even
  dimensions, and streamed as raw RGB into a single FFmpeg process
  (``libx264`` + ``yuv420p``; BGM mixed with ``volume``/``afade``/``adelay``).
  ``-fflags +bitexact -flags:v +bitexact -map_metadata -1`` keep the output
  byte-reproducible on the same FFmpeg build, and a SHA-256 ``pixel_digest``
  over all raw frames is recorded independently of the encoder.
* **Fallback path** (no FFmpeg, ``--no-ffmpeg`` or ``--frames-only``) — writes a
  numbered PNG frame sequence, an animated GIF (Pillow, <= 15 fps, max width
  480 px), a ready-to-run ``*_render.sh`` FFmpeg script and the HTML previewer.
* **Partial re-render** — ``--range A-B`` renders only a time window (used with
  the ranges reported by ``forge diff``).
* **Manifest** — ``<out>.manifest.json`` records spec hash, asset hashes,
  frame count, encoder command, FFprobe verification and pixel digest.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from . import __version__
from .compose import Renderer, even_size, ffmpeg_binary, ffprobe_binary, pad_to_even_frame
from .schema import Timeline
from .storyboard import build_contact_sheet, build_html_player
from .util import sha256_file, sha256_json
from .validate import ValidationReport, validate_timeline_obj


class RenderError(RuntimeError):
    """A render could not be completed (FFmpeg failure, unreadable asset, empty range...)."""


class ValidationFailed(RenderError):
    """The timeline has pre-flight errors; ``report`` holds the findings."""

    def __init__(self, report: ValidationReport):
        self.report = report
        errs = [f for f in report.findings if f.get("severity") == "error"]
        super().__init__(
            f"timeline has {report.errors} validation error(s); fix them or run `forge validate` for details:\n  "
            + "\n  ".join(f"[{e['code']}] {e['message']}" for e in errs[:10]))


@dataclass
class RenderOptions:
    out: Path | str = "out/video.mp4"
    range_spec: Optional[Tuple[float, float]] = None
    scale: float = 1.0
    fps: Optional[float] = None
    crf: int = 20
    x264_preset: str = "medium"
    audio: bool = True
    gif: bool = False
    frames_only: bool = False
    frames_dir: Optional[Path | str] = None
    keep_frames: bool = False
    storyboard: bool = True
    html: bool = True
    manifest: bool = True
    manifest_path: Optional[Path | str] = None
    no_ffmpeg: bool = False
    deterministic: bool = True
    storyboard_frames: int = 8
    storyboard_thumb_width: int = 480
    gif_max_width: int = 480
    embed_video: str = "auto"  # auto | always | never
    validate: bool = True


# --------------------------------------------------------------------------- timeline transforms
def scale_timeline(tl: Timeline, factor: float) -> Timeline:
    """Return a copy rendered at ``factor`` × resolution with matching text sizes."""
    f = float(factor)
    if not (0.05 <= f <= 8.0):
        raise RenderError(f"--scale must be within 0.05..8.0 (got {factor})")
    seg = copy.deepcopy(tl)
    seg.width = max(16, int(round(tl.width * f)))
    seg.height = max(16, int(round(tl.height * f)))
    seg.width += seg.width % 2
    seg.height += seg.height % 2

    def sc(v: Optional[float], minimum: float = 0.0) -> Optional[float]:
        return None if v is None else max(minimum, v * f)

    st = seg.style.subtitle
    st.font_size = max(8, int(round(st.font_size * f)))
    for attr in ("margin_v", "box_pad", "box_radius", "stroke_width"):
        setattr(st, attr, float(getattr(st, attr)) * f)
    for c in seg.clips:
        for tb in c.titles:
            tb.size = sc(tb.size)
            tb.box_pad = tb.box_pad * f
            tb.box_radius = tb.box_radius * f
            tb.stroke_width = tb.stroke_width * f
            tb.subtext_size = sc(tb.subtext_size)
        for attr in ("title_size", "subtitle_size", "cta_size"):
            if getattr(c, attr) is not None:
                setattr(c, attr, float(getattr(c, attr)) * f)
    seg.issues = []
    return seg


def slice_timeline(tl: Timeline, start: float, end: float) -> Timeline:
    """Restrict the timeline to ``[start, end)`` and re-base all times to 0."""
    seg = copy.deepcopy(tl)
    clips = []
    for c in tl.clips:
        if c.end <= start + 1e-9 or c.start >= end - 1e-9:
            continue
        nc = copy.deepcopy(c)
        nc.start = c.start - start
        clips.append(nc)
    seg.clips = clips
    subs = []
    for s in tl.subtitles:
        if s.end <= start + 1e-9 or s.start >= end - 1e-9:
            continue
        ns = copy.deepcopy(s)
        ns.start = max(0.0, s.start - start)
        ns.end = min(end - start, s.end - start)
        ns.index = len(subs)
        subs.append(ns)
    seg.subtitles = subs
    seg.issues = []
    return seg


# --------------------------------------------------------------------------- FFmpeg plumbing
def _fmt_num(v: float) -> str:
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def build_audio_filter(tl: Timeline, seg_start: float, seg_end: float, input_index: int = 1) -> Optional[Dict[str, Any]]:
    """Filter chain for the BGM over ``[seg_start, seg_end]`` of the timeline (absolute seconds).

    Handles: delayed start (``audio.start``), volume, fade-in from the BGM start
    and fade-out ending at the end of the *full* timeline, segment trimming
    (``--range`` renders keep the fade envelope of absolute timeline time).
    Returns ``None`` when no audio can be heard in this segment.
    """
    au = tl.audio
    if au is None or au.bgm_path is None or not au.bgm_path.exists():
        return None
    total = max(0.0, float(tl.duration))
    seg_start = max(0.0, float(seg_start))
    seg_end = float(seg_end)
    span = seg_end - seg_start
    if span <= 1e-6:
        return None
    delay = max(0.0, au.start - seg_start)  # silence before the BGM begins inside this segment
    if delay >= span - 1e-4:
        return None
    a_off = max(0.0, seg_start - au.start)  # offset into the BGM file
    play_span = span - delay
    parts: List[str] = [
        f"[{input_index}:a]atrim=start={a_off:.6f}:end={a_off + play_span:.6f},asetpts=PTS-STARTPTS",
        "aresample=48000",
        f"volume={max(0.0, float(au.volume)):.4f}",
    ]
    # fade-in over the first fade_in seconds after the BGM begins
    elapsed_at_seg_start = max(0.0, seg_start - au.start)
    fi_dur = min(max(0.0, au.fade_in - elapsed_at_seg_start), play_span)
    if fi_dur > 1e-4:
        parts.append(f"afade=t=in:st=0:d={fi_dur:.6f}")
    # fade-out ending at the end of the full timeline
    if au.fade_out > 1e-4:
        fo_abs = max(0.0, total - au.fade_out)
        fo_seg = fo_abs - seg_start
        if fo_seg < span - 1e-4:
            fo_st_stream = max(0.0, fo_seg - delay)
            fo_dur = min(au.fade_out, play_span - fo_st_stream)
            if fo_dur > 1e-4:
                parts.append(f"afade=t=out:st={fo_st_stream:.6f}:d={fo_dur:.6f}")
    if delay > 1e-4:
        parts.append(f"adelay={int(round(delay * 1000))}:all=1")
    return {"filter": ",".join(parts) + "[a]", "bgm": str(au.bgm_path), "loop": bool(au.loop),
            "volume": float(au.volume), "fade_in": float(au.fade_in), "fade_out": float(au.fade_out),
            "delay_s": round(delay, 4), "bgm_offset_s": round(a_off, 4)}


def build_ffmpeg_command(ffmpeg: str, *, input_args: List[str], out_path: Path | str, width: int, height: int,
                         fps: float, span: float, crf: int = 20, x264_preset: str = "medium",
                         deterministic: bool = True, audio_info: Optional[Dict[str, Any]] = None) -> List[str]:
    fps_s = _fmt_num(fps)
    cmd: List[str] = [ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "error"] + list(input_args)
    if audio_info is not None:
        if audio_info.get("loop"):
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", str(audio_info["bgm"])]
        cmd += ["-filter_complex", str(audio_info["filter"])]
    cmd += ["-map", "0:v:0"]
    if audio_info is not None:
        cmd += ["-map", "[a]"]
    cmd += ["-c:v", "libx264", "-preset", str(x264_preset), "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            "-r", fps_s, "-g", str(int(max(1, round(fps * 2))))]
    if audio_info is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-t", f"{span:.6f}", "-movflags", "+faststart"]
    if deterministic:
        cmd += ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1"]
        if audio_info is not None:
            cmd += ["-flags:a", "+bitexact"]
    cmd += [str(out_path)]
    return cmd


class FfmpegEncoder:
    """Stream raw RGB24 frames into one FFmpeg process."""

    def __init__(self, cmd: List[str], width: int, height: int):
        self.cmd = cmd
        self.width, self.height = width, height
        self._err = tempfile.TemporaryFile(mode="w+b")
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err)
        except FileNotFoundError as exc:
            self._err.close()
            raise RenderError(f"FFmpeg executable not found: {exc}") from exc

    def _stderr_tail(self, limit: int = 1500) -> str:
        try:
            self._err.seek(0)
            text = self._err.read().decode("utf-8", errors="replace").strip()
            return text[-limit:]
        except Exception:  # pragma: no cover
            return ""

    def write(self, arr: np.ndarray) -> None:
        if arr.shape != (self.height, self.width, 3) or arr.dtype != np.uint8:
            raise RenderError(f"internal frame shape mismatch: got {arr.shape} {arr.dtype}, expected "
                              f"({self.height}, {self.width}, 3) uint8")
        try:
            self.proc.stdin.write(arr.tobytes())
        except (BrokenPipeError, OSError):
            rc = self.proc.wait()
            raise RenderError(f"FFmpeg exited early (code {rc}) while writing frames: {self._stderr_tail()}")

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        tail = self._stderr_tail()
        self._err.close()
        if rc != 0:
            raise RenderError(f"FFmpeg failed (exit code {rc}): {tail}")

    def abort(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:  # pragma: no cover
            pass
        try:
            self._err.close()
        except Exception:
            pass


def _parse_rate(value: Any) -> Optional[float]:
    if not value:
        return None
    s = str(value)
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            b_f = float(b)
            return round(float(a) / b_f, 4) if b_f else None
        return round(float(s), 4)
    except ValueError:
        return None


def probe_media(path: Path | str) -> Optional[Dict[str, Any]]:
    """FFprobe summary of a rendered file (None when ffprobe is unavailable)."""
    fp = ffprobe_binary()
    if not fp:
        return None
    try:
        res = subprocess.run([fp, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                             capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            return {"error": (res.stderr or "").strip()[:400]}
        d = json.loads(res.stdout or "{}")
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = d.get("format", {})
    out: Dict[str, Any] = {
        "format": fmt.get("format_name"),
        "size_bytes": int(fmt["size"]) if str(fmt.get("size", "")).isdigit() else Path(path).stat().st_size,
        "duration_s": None,
        "has_audio": a is not None,
    }
    try:
        out["duration_s"] = round(float(fmt.get("duration")), 4)
    except (TypeError, ValueError):
        pass
    if v is not None:
        out.update({
            "width": v.get("width"), "height": v.get("height"), "codec": v.get("codec_name"),
            "pix_fmt": v.get("pix_fmt"), "fps": _parse_rate(v.get("avg_frame_rate") or v.get("r_frame_rate")),
            "nb_frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
        })
    if a is not None:
        out.update({"audio_codec": a.get("codec_name"), "audio_sample_rate": a.get("sample_rate"),
                    "audio_channels": a.get("channels")})
    return out


def ffmpeg_version(ffmpeg: Optional[str] = None) -> Optional[str]:
    ff = ffmpeg or ffmpeg_binary()
    if not ff:
        return None
    try:
        res = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=10)
        first = (res.stdout or "").splitlines()[0] if res.stdout else ""
        return first.strip() or None
    except Exception:  # pragma: no cover
        return None


# --------------------------------------------------------------------------- manifest / helpers
def _rel_or_abs(path: Optional[Path], base: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path).resolve()
    if base is not None:
        try:
            return p.relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            pass
    return str(p)


def _abs(p: Optional[Path | str]) -> Optional[str]:
    return None if p is None else str(Path(p).resolve())


def _gif_frames_to_file(frames: List[Image.Image], out_path: Path, fps_effective: float) -> None:
    if not frames:
        return
    duration_ms = int(round(1000.0 / max(fps_effective, 1e-3)))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out_path, "GIF", save_all=True, append_images=pal[1:], duration=duration_ms, loop=0, optimize=True)


def _downscale_for_gif(img: Image.Image, max_w: int) -> Image.Image:
    if img.width <= max_w:
        return img
    r = max_w / img.width
    return img.resize((max_w, max(1, int(round(img.height * r)))), Image.LANCZOS)


def write_fallback_script(script_path: Path, *, frames_pattern: str, ffmpeg: str, fps: float, span: float,
                          out_name: str, crf: int, x264_preset: str, deterministic: bool,
                          audio_info: Optional[Dict[str, Any]], width: int, height: int) -> Path:
    """Write a standalone bash script that encodes the saved PNG frames with FFmpeg."""
    input_args = ["-framerate", _fmt_num(fps), "-start_number", "0", "-i", frames_pattern]
    cmd = build_ffmpeg_command(ffmpeg, input_args=input_args, out_path=out_name, width=width, height=height,
                               fps=fps, span=span, crf=crf, x264_preset=x264_preset,
                               deterministic=deterministic, audio_info=audio_info)
    lines = ["#!/usr/bin/env bash",
             "# Generated by timeline-video-forge when FFmpeg was not available at render time.",
             "# Run this on a machine with FFmpeg to encode the PNG frame sequence (add BGM) into an MP4.",
             "set -euo pipefail",
             'cd "$(dirname "$0")"',
             " ".join(shlex.quote(c) for c in cmd)]
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        script_path.chmod(0o755)
    except OSError:  # pragma: no cover
        pass
    return script_path


# --------------------------------------------------------------------------- main entry point
def render_timeline(tl: Timeline, options: Optional[RenderOptions] = None, **kwargs: Any) -> Dict[str, Any]:
    """Render ``tl`` to MP4 (or fallback artifacts). Returns the manifest dict."""
    opts = options or RenderOptions(**kwargs)
    t_wall0 = time.perf_counter()
    out = Path(opts.out)
    if out.suffix == "":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    ff_bin = None if opts.no_ffmpeg else ffmpeg_binary()
    # ---- validate the *requested* timeline (before scaling/slicing)
    report = validate_timeline_obj(tl, list(tl.issues), spec_path=str(tl.source_path) if tl.source_path else None,
                                   ffmpeg_available=ff_bin is not None)
    if opts.validate and not report.ok:
        raise ValidationFailed(report)

    # ---- effective timeline
    eff = copy.deepcopy(tl)
    eff.issues = []
    if opts.fps is not None:
        if not (0 < float(opts.fps) <= 240):
            raise RenderError(f"--fps must be in (0, 240] (got {opts.fps})")
        eff.fps = float(opts.fps)
    if opts.scale and abs(opts.scale - 1.0) > 1e-9:
        eff = scale_timeline(eff, opts.scale)
    total_eff = eff.duration
    if total_eff <= 0:
        raise RenderError("timeline duration is 0 s — nothing to render (add clips with duration > 0)")
    audio_tl = eff  # absolute timeline for the BGM envelope
    if opts.range_spec is not None:
        rs, re_ = float(opts.range_spec[0]), float(opts.range_spec[1])
        if not (math.isfinite(rs) and math.isfinite(re_)):
            raise RenderError(f"invalid --range {opts.range_spec!r}")
        rs = max(0.0, rs)
        re_ = min(total_eff, re_)
        if re_ - rs <= 1e-6:
            raise RenderError(f"--range {opts.range_spec[0]}-{opts.range_spec[1]} is empty (timeline duration {total_eff:.3f} s)")
        seg_start, seg_end = rs, re_
        eff = slice_timeline(eff, seg_start, seg_end)
    else:
        seg_start, seg_end = 0.0, total_eff
    span = seg_end - seg_start
    fps_eff = float(eff.fps)
    W, H = int(eff.width), int(eff.height)
    OW, OH = eff.output_size
    n_frames = max(1, int(round(span * fps_eff)))

    use_mp4 = (not opts.frames_only) and (ff_bin is not None)
    mp4_path: Optional[Path] = out if use_mp4 else None
    frames_dir: Optional[Path] = None
    if (not use_mp4) or opts.keep_frames:
        frames_dir = Path(opts.frames_dir) if opts.frames_dir else out.parent / f"{out.stem}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
    write_gif = bool(opts.gif or not use_mp4)
    gif_path: Optional[Path] = out.with_suffix(".gif") if write_gif else None
    script_path: Optional[Path] = None

    warnings: List[str] = []
    renderer = Renderer(eff)
    encoder: Optional[FfmpegEncoder] = None
    audio_info: Optional[Dict[str, Any]] = None
    command: Optional[List[str]] = None
    digest = hashlib.sha256()
    gif_step = max(1, int(round(fps_eff / 15.0)))
    gif_fps = fps_eff / gif_step
    gif_frames: List[Image.Image] = []
    try:
        renderer.prepare()
        if use_mp4:
            if opts.audio and audio_tl.audio is not None:
                audio_info = build_audio_filter(audio_tl, seg_start, seg_end)
                if audio_tl.audio is not None and audio_info is None:
                    warnings.append("BGM is present but starts after this render range ends — encoding video only")
            input_args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", _fmt_num(fps_eff), "-i", "pipe:0"]
            command = build_ffmpeg_command(ff_bin, input_args=input_args, out_path=mp4_path, width=OW, height=OH,
                                           fps=fps_eff, span=span, crf=opts.crf, x264_preset=opts.x264_preset,
                                           deterministic=opts.deterministic, audio_info=audio_info)
            encoder = FfmpegEncoder(command, OW, OH)
        for i in range(n_frames):
            t = i / fps_eff
            arr = renderer.render(t)
            if arr.shape != (OH, OW, 3):
                arr = pad_to_even_frame(arr, renderer.bg_rgb)
            digest.update(arr.tobytes())
            if encoder is not None:
                encoder.write(arr)
            if frames_dir is not None:
                Image.fromarray(arr, mode="RGB").save(frames_dir / f"frame_{i:06d}.png", "PNG", compress_level=3)
            if write_gif and (i % gif_step == 0):
                gif_frames.append(_downscale_for_gif(Image.fromarray(arr, mode="RGB"), opts.gif_max_width))
        if encoder is not None:
            encoder.close()
            encoder = None
        if write_gif and gif_frames and gif_path is not None:
            _gif_frames_to_file(gif_frames, gif_path, gif_fps)
        if frames_dir is not None and not use_mp4:
            if opts.audio and audio_tl.audio is not None:
                audio_info_script = build_audio_filter(audio_tl, seg_start, seg_end)
                if audio_info_script is not None:
                    audio_info_script = dict(audio_info_script)
                    audio_info_script["bgm"] = os.path.relpath(audio_info_script["bgm"], start=str(out.parent))
            else:
                audio_info_script = None
            script_path = write_fallback_script(
                out.parent / f"{out.stem}_render.sh",
                frames_pattern=str(frames_dir.name) + "/frame_%06d.png" if frames_dir.parent.resolve() == out.parent.resolve() else str(frames_dir / "frame_%06d.png"),
                ffmpeg="ffmpeg", fps=fps_eff, span=span, out_name=out.name, crf=opts.crf,
                x264_preset=opts.x264_preset, deterministic=opts.deterministic, audio_info=audio_info_script,
                width=OW, height=OH)
    except Exception:
        if encoder is not None:
            encoder.abort()
        raise
    finally:
        renderer.close()
    warnings.extend(renderer.warnings)

    # ---- verification & extras
    probe = probe_media(mp4_path) if mp4_path is not None else None
    if probe is not None and probe.get("error"):
        warnings.append(f"ffprobe could not read the output: {probe['error']}")
    storyboard_info = None
    if opts.storyboard:
        sb_path = out.with_suffix(".storyboard.png")
        try:
            storyboard_info = build_contact_sheet(
                eff, sb_path, max_frames=opts.storyboard_frames, thumb_width=opts.storyboard_thumb_width,
                footer=f"timeline-video-forge {__version__} · {eff.title}" + (f" · range {seg_start:g}-{seg_end:g} s" if opts.range_spec else ""))
        except Exception as exc:  # don't lose a finished MP4 over a storyboard issue
            warnings.append(f"storyboard failed: {exc}")
    html_info = None
    html_path: Optional[Path] = None
    if opts.html:
        html_path = out.with_suffix(".preview.html")
        try:
            html_info = build_html_player(eff, html_path, validation=report.to_dict(), video_path=mp4_path,
                                          embed_video=opts.embed_video,
                                          spec_path=str(tl.source_path) if tl.source_path else None)
        except Exception as exc:
            warnings.append(f"HTML preview failed: {exc}")

    # ---- asset hashes
    assets: List[Dict[str, Any]] = []
    seen = set()
    for c in tl.clips:
        for kind, p in (("source", c.source_path), ("logo", c.logo_path)):
            if p is not None and p.exists() and str(p) not in seen:
                seen.add(str(p))
                assets.append({"kind": kind, "path": _abs(p), "sha256": sha256_file(p), "size_bytes": p.stat().st_size})
    if tl.audio is not None and tl.audio.bgm_path is not None and tl.audio.bgm_path.exists():
        p = tl.audio.bgm_path
        if str(p) not in seen:
            assets.append({"kind": "bgm", "path": _abs(p), "sha256": sha256_file(p), "size_bytes": p.stat().st_size})

    manifest_path = Path(opts.manifest_path) if opts.manifest_path else out.with_suffix(".manifest.json")
    manifest: Dict[str, Any] = {
        "tool": {"name": "timeline-video-forge", "version": __version__},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeline": {
            "title": tl.title, "preset": tl.preset,
            "spec_path": _abs(tl.source_path) if tl.source_path else None,
            "spec_format": tl.source_format,
            "spec_sha256": sha256_json(tl.to_dict()),
            "rendered_spec_sha256": sha256_json(eff.to_dict()),
            "duration_s": round(tl.duration, 4), "segment": [round(seg_start, 4), round(seg_end, 4)] if opts.range_spec else None,
            "segment_duration_s": round(span, 4),
            "fps": fps_eff, "width": W, "height": H, "output_width": OW, "output_height": OH,
            "padded_for_even": (OW != W or OH != H),
            "frame_count": n_frames,
            "frame_index_range": [int(round(seg_start * fps_eff)), int(round(seg_start * fps_eff)) + n_frames],
            "scale": opts.scale,
        },
        "render": {
            "backend": "ffmpeg" if use_mp4 else ("frames-only" if ff_bin is not None else "frames-fallback"),
            "ffmpeg_available": ff_bin is not None, "ffmpeg_version": ffmpeg_version(ff_bin),
            "command": command, "crf": opts.crf, "x264_preset": opts.x264_preset,
            "deterministic": opts.deterministic, "pixel_digest_sha256": digest.hexdigest(),
            "frames_sha256_note": "sha256 over raw RGB24 frames at output resolution (even-padded), before encoding",
        },
        "audio": {
            "requested": bool(opts.audio), "muxed": bool(audio_info is not None and use_mp4),
            "bgm": (tl.audio.bgm if tl.audio else None), "bgm_path": _abs(tl.audio.bgm_path) if (tl.audio and tl.audio.bgm_path) else None,
            "volume": float(tl.audio.volume) if tl.audio else None,
            "fade_in_s": float(tl.audio.fade_in) if tl.audio else None,
            "fade_out_s": float(tl.audio.fade_out) if tl.audio else None,
            "filter": audio_info["filter"] if audio_info else None,
            "note": None if (use_mp4 or tl.audio is None) else "frames fallback: the BGM is mixed by the generated *_render.sh script",
        },
        "outputs": {
            "mp4": _abs(mp4_path) if mp4_path else None,
            "gif": _abs(gif_path) if (write_gif and gif_frames) else None,
            "frames_dir": _abs(frames_dir) if frames_dir else None,
            "ffmpeg_script": _abs(script_path) if script_path else None,
            "storyboard": _abs(storyboard_info["path"]) if storyboard_info else None,
            "html": _abs(html_info["path"]) if html_info else None,
            "manifest": _abs(manifest_path) if opts.manifest else None,
        },
        "storyboard": storyboard_info,
        "html": html_info,
        "verified": probe,
        "assets": assets,
        "validation": {"errors": report.errors, "warnings": report.warnings,
                       "codes": sorted({f["code"] for f in report.findings})},
        "warnings": warnings,
        "elapsed_ms": int(round((time.perf_counter() - t_wall0) * 1000)),
    }
    if opts.manifest:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False, default=str) + "\n",
                                 encoding="utf-8")
    return manifest


def remux_audio(tl: Timeline, old_mp4: Path | str, out_path: Path | str, *, audio: bool = True,
                deterministic: bool = True) -> Dict[str, Any]:
    """Keep the video stream of a previous MP4 and replace only its audio track.

    Used when ``forge diff`` reports an audio-only change: no frame is re-rendered
    and no pixel is re-encoded (``-c:v copy``).  The previous file's duration must
    match the timeline (within 3 frames / 0.12 s), otherwise a full render is needed.
    """
    t_wall0 = time.perf_counter()
    ff = ffmpeg_binary()
    if not ff:
        raise RenderError("FFmpeg is required for --remux-audio but was not found")
    old = Path(old_mp4)
    out = Path(out_path)
    if not old.exists():
        raise RenderError(f"--remux-audio: previous MP4 not found: {old}")
    probe = probe_media(old)
    dur = probe.get("duration_s") if probe else None
    if dur is None:
        raise RenderError(f"--remux-audio: could not read the duration of {old} (is it a valid MP4?)")
    if abs(dur - tl.duration) > max(0.12, 3.0 / max(tl.fps, 1e-6)):
        raise RenderError(f"--remux-audio: duration mismatch — previous MP4 is {dur:.3f} s but the timeline is {tl.duration:.3f} s; do a full render instead")
    audio_info = build_audio_filter(tl, 0.0, tl.duration) if (audio and tl.audio is not None) else None
    cmd: List[str] = [ff, "-y", "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(old)]
    if audio_info is not None:
        if audio_info.get("loop"):
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", str(audio_info["bgm"]), "-filter_complex", str(audio_info["filter"]),
                "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    else:
        cmd += ["-map", "0:v:0", "-c:v", "copy", "-an"]
    cmd += ["-t", f"{tl.duration:.6f}", "-movflags", "+faststart"]
    if deterministic:
        cmd += ["-fflags", "+bitexact", "-map_metadata", "-1"]
        if audio_info is not None:
            cmd += ["-flags:a", "+bitexact"]
    cmd += [str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RenderError(f"FFmpeg remux failed (exit {res.returncode}): {(res.stderr or '').strip()[-1200:]}")
    new_probe = probe_media(out)
    manifest_path = out.with_suffix(".manifest.json")
    manifest: Dict[str, Any] = {
        "tool": {"name": "timeline-video-forge", "version": __version__},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeline": {"title": tl.title, "spec_sha256": sha256_json(tl.to_dict()), "duration_s": round(tl.duration, 4),
                     "fps": tl.fps, "width": tl.width, "height": tl.height},
        "render": {"backend": "remux-audio", "video_stream_copied": True, "command": cmd,
                   "video_stream_copied_from": _abs(old)},
        "audio": {"requested": bool(audio), "muxed": bool(audio_info is not None),
                  "bgm": (tl.audio.bgm if tl.audio else None), "filter": audio_info["filter"] if audio_info else None},
        "outputs": {"mp4": _abs(out), "manifest": _abs(manifest_path)},
        "verified": new_probe,
        "warnings": (["no BGM to mux — the previous audio track was removed"] if audio_info is None else []),
        "elapsed_ms": int(round((time.perf_counter() - t_wall0) * 1000)),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False, default=str) + "\n", encoding="utf-8")
    return manifest


def render_single_frame(tl: Timeline, t: float, out_path: Path | str, *, scale: float = 1.0,
                        subtitles: bool = True) -> Dict[str, Any]:
    """Render one frame (RGB, even-padded) to PNG/JPEG. Useful for quick layout checks."""
    t0 = time.perf_counter()
    eff = tl
    if scale and abs(scale - 1.0) > 1e-9:
        eff = scale_timeline(tl, scale)
    t = max(0.0, min(float(t), max(0.0, eff.duration - 1e-6)))
    renderer = Renderer(eff)
    try:
        renderer.prepare()
        img = renderer.render_image(t, subtitles=subtitles)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in (".jpg", ".jpeg"):
            img.save(out, "JPEG", quality=92)
        else:
            if out.suffix.lower() != ".png":
                out = out.with_suffix(".png")
            img.save(out, "PNG", optimize=True)
        return {"path": _abs(out), "time_s": round(t, 4), "width": img.width, "height": img.height,
                "warnings": list(renderer.warnings), "elapsed_ms": int(round((time.perf_counter() - t0) * 1000))}
    finally:
        renderer.close()
