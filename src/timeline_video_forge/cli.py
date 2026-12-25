"""Command line interface: ``forge <command>`` (also installed as ``timeline-video-forge``).

Commands::

    forge validate   timeline.json            # pre-flight: overlaps, gaps, assets, CPS, safe zone, font overflow
    forge render     timeline.json --out out.mp4
    forge frame      timeline.json --time 1.5 --out frame.png
    forge storyboard timeline.json --out sheet.png [--html player.html]
    forge preview    timeline.json --out player.html
    forge diff       old.json new.json [--json] [--check]
    forge info       timeline.json [--json]
    forge preset     [drone-showreel|shorts-vertical|product-launch|--list]
    forge new        --preset drone-showreel --out timeline.json
    forge schema                               # JSON Schema of timeline.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .diff import diff_timelines, format_diff_text
from .presets import PRESETS, get_preset, list_presets, starter_spec
from .render import (
    RenderError, RenderOptions, ValidationFailed, remux_audio, render_single_frame, render_timeline,
    scale_timeline,
)
from .schema import SpecError, Timeline, load_timeline, load_timeline_strict
from .storyboard import build_contact_sheet, build_html_player
from .validate import format_report_text, validate_timeline_obj


# --------------------------------------------------------------------------- helpers
def _parse_range(value: str) -> Tuple[float, float]:
    s = str(value).strip().lower().replace("–", "-").replace(":", "-")
    if "-" not in s:
        raise argparse.ArgumentTypeError(f"--range must be START-END in seconds (e.g. 2.0-5.5), got {value!r}")
    a, b = s.split("-", 1)
    try:
        start, end = float(a), float(b)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--range must be START-END in seconds (e.g. 2.0-5.5), got {value!r}")
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f"--range needs 0 <= START < END, got {value!r}")
    return start, end


def _apply_font_override(tl: Timeline, font: Optional[str]) -> Timeline:
    if font:
        tl.style.font = font
        tl.style.subtitle.font = font
    return tl


def _load_with_report(path: str, *, font: Optional[str] = None, no_ffmpeg: bool = False,
                      strict: bool = False):
    tl, issues = load_timeline(path)
    if tl is not None and font:
        _apply_font_override(tl, font)
    report = validate_timeline_obj(tl, issues, spec_path=str(path), strict=strict,
                                   ffmpeg_available=(False if no_ffmpeg else None))
    return tl, report


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False, default=str))


# --------------------------------------------------------------------------- commands
def cmd_validate(args: argparse.Namespace) -> int:
    _, report = _load_with_report(args.spec, font=args.font, no_ffmpeg=args.no_ffmpeg, strict=args.strict)
    if args.json:
        _print_json(report.to_dict())
    elif not args.quiet:
        print(format_report_text(report))
    return report.exit_code(args.strict)


def _render_summary(manifest: Dict[str, Any]) -> str:
    lines: List[str] = []
    tl = manifest.get("timeline", {})
    r = manifest.get("render", {})
    o = manifest.get("outputs", {})
    v = manifest.get("verified") or {}
    lines.append(f"backend: {r.get('backend')}  |  {tl.get('output_width')}x{tl.get('output_height')} @ {tl.get('fps')} fps  |  "
                 f"{tl.get('segment_duration_s')} s  |  {tl.get('frame_count')} frames  |  {manifest.get('elapsed_ms')} ms")
    if o.get("mp4"):
        ver = ""
        if v and not v.get("error"):
            ver = f"  [verified: {v.get('width')}x{v.get('height')}, {v.get('codec')} {v.get('pix_fmt')}, {v.get('duration_s')} s, audio={'yes' if v.get('has_audio') else 'no'}]"
        lines.append(f"mp4:        {o['mp4']}{ver}")
    if o.get("gif"):
        lines.append(f"gif:        {o['gif']}")
    if o.get("frames_dir"):
        lines.append(f"frames:     {o['frames_dir']}")
    if o.get("ffmpeg_script"):
        lines.append(f"script:     {o['ffmpeg_script']}  (run it on a machine with FFmpeg to encode the MP4)")
    if o.get("storyboard"):
        lines.append(f"storyboard: {o['storyboard']}")
    if o.get("html"):
        lines.append(f"html:       {o['html']}")
    if o.get("manifest"):
        lines.append(f"manifest:   {o['manifest']}")
    lines.append(f"pixel sha256: {r.get('pixel_digest_sha256')}")
    if manifest.get("warnings"):
        lines.append("warnings:")
        for w in manifest["warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def cmd_render(args: argparse.Namespace) -> int:
    tl, report = _load_with_report(args.spec, font=args.font, no_ffmpeg=args.no_ffmpeg)
    if tl is None or report.errors > 0:
        print(format_report_text(report), file=sys.stderr)
        return 1
    if args.remux_audio:
        try:
            manifest = remux_audio(tl, args.remux_audio, args.out or "out.mp4", audio=not args.no_audio,
                                   deterministic=not args.no_deterministic)
        except RenderError as exc:
            print(f"render error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            _print_json(manifest)
        elif not args.quiet:
            print(_render_summary(manifest))
        return 0
    opts = RenderOptions(
        out=args.out, range_spec=args.range, scale=args.scale, fps=args.fps, crf=args.crf,
        x264_preset=args.x264_preset, audio=not args.no_audio, gif=args.gif, frames_only=args.frames_only,
        frames_dir=args.frames_dir, keep_frames=args.keep_frames,
        storyboard=(not args.no_storyboard and not args.no_extras), html=(not args.no_html and not args.no_extras),
        manifest=not args.no_manifest, manifest_path=args.manifest, no_ffmpeg=args.no_ffmpeg,
        deterministic=not args.no_deterministic, storyboard_frames=args.storyboard_frames,
        storyboard_thumb_width=args.storyboard_width, gif_max_width=args.gif_width,
        embed_video=args.embed_video, validate=not args.skip_validate,
    )
    try:
        manifest = render_timeline(tl, opts)
    except ValidationFailed as exc:
        print(format_report_text(exc.report), file=sys.stderr)
        return 1
    except RenderError as exc:
        print(f"render error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(manifest)
    elif not args.quiet:
        print(_render_summary(manifest))
    return 0


def cmd_frame(args: argparse.Namespace) -> int:
    tl, report = _load_with_report(args.spec, font=args.font)
    if tl is None or report.errors > 0:
        print(format_report_text(report), file=sys.stderr)
        return 1
    try:
        res = render_single_frame(tl, args.time, args.out, scale=args.scale, subtitles=not args.no_subtitles)
    except RenderError as exc:
        print(f"render error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(res)
    else:
        print(f"wrote frame at t={res['time_s']} s: {res['path']} ({res['width']}x{res['height']})")
        for w in res["warnings"]:
            print(f"  warning: {w}")
    return 0


def cmd_storyboard(args: argparse.Namespace) -> int:
    tl, report = _load_with_report(args.spec, font=args.font)
    if tl is None or report.errors > 0:
        print(format_report_text(report), file=sys.stderr)
        return 1
    eff = scale_timeline(tl, args.scale) if args.scale and abs(args.scale - 1.0) > 1e-9 else tl
    try:
        info = build_contact_sheet(eff, args.out, max_frames=args.max_frames, thumb_width=args.thumb_width,
                                   columns=args.columns)
        html_info = None
        if args.html:
            html_info = build_html_player(eff, args.html, validation=report.to_dict())
    except (RenderError, ValueError, OSError) as exc:
        print(f"storyboard error: {exc}", file=sys.stderr)
        return 2
    out = {"storyboard": info, "html": html_info}
    if args.json:
        _print_json(out)
    else:
        print(f"wrote storyboard: {info['path']} ({info['width']}x{info['height']}, {info['frames']} frames)")
        if html_info:
            print(f"wrote html preview: {html_info['path']} ({html_info['bytes']} bytes)")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    tl, report = _load_with_report(args.spec, font=args.font)
    if tl is None or report.errors > 0:
        print(format_report_text(report), file=sys.stderr)
        return 1
    eff = scale_timeline(tl, args.scale) if args.scale and abs(args.scale - 1.0) > 1e-9 else tl
    try:
        info = build_html_player(eff, args.out, validation=report.to_dict(), video_path=args.video,
                                 embed_video=args.embed_video, max_keyframes=args.max_keyframes,
                                 spec_path=str(Path(args.spec).resolve()))
    except (RenderError, ValueError, OSError) as exc:
        print(f"preview error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _print_json(info)
    else:
        print(f"wrote html preview: {info['path']} ({info['bytes']} bytes, {info['keyframes']} keyframes)")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    d = diff_timelines(args.old, args.new, old_manifest=args.old_manifest)
    if args.json:
        _print_json(d)
    elif not args.quiet:
        print(format_diff_text(d))
    if not d.get("ok"):
        return 2
    if args.check:
        return 0 if d.get("identical") else 1
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    tl, report = _load_with_report(args.spec, font=args.font)
    if args.json:
        _print_json({"summary": report.summary, "validation": {"ok": report.ok, "errors": report.errors,
                                                               "warnings": report.warnings, "codes": [f["code"] for f in report.findings]},
                     "clips": [c.to_dict() for c in (tl.clips if tl else [])],
                     "subtitles": [s.to_dict() for s in (tl.subtitles if tl else [])]})
        return 0 if report.ok else 1
    print(format_report_text(report))
    return 0 if report.ok else 1


def cmd_preset(args: argparse.Namespace) -> int:
    if args.list or not args.name:
        if args.json:
            _print_json({k: {"description": v["description"], "width": v["width"], "height": v["height"], "aspect": v["aspect"]}
                         for k, v in PRESETS.items()})
        else:
            print("Presets:")
            for k, v in PRESETS.items():
                print(f"  {k:16s} {v['width']}x{v['height']} ({v['aspect']}) @ {v['fps']:g} fps — {v['description']}")
        return 0
    try:
        p = get_preset(args.name)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _print_json(p)
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    if args.preset not in PRESETS:
        print(f"unknown preset {args.preset!r}; choose from {list_presets()}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists (use --force to overwrite)", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(starter_spec(args.preset), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        _print_json({"path": str(out.resolve()), "preset": args.preset})
    else:
        print(f"wrote starter timeline: {out}  (preset {args.preset})")
        print(f"next: forge validate {out}  &&  forge render {out} --out out.mp4")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    schema_path = Path(__file__).resolve().parent / "timeline.schema.json"
    if not schema_path.exists():
        print("timeline.schema.json is missing from the package", file=sys.stderr)
        return 2
    if args.out:
        Path(args.out).write_text(schema_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(schema_path.read_text(encoding="utf-8"))
    return 0


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="forge",
        description="timeline-video-forge — declarative timeline renderer (JSON / HTML data-clip -> MP4), "
                    "subtitle CPS & safe-zone audit, edit diff with partial re-render hints, storyboard and offline HTML previewer.")
    p.add_argument("--version", action="version", version=f"timeline-video-forge {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    # validate
    v = sub.add_parser("validate", help="pre-flight validation & audit of a timeline spec")
    v.add_argument("spec")
    v.add_argument("--json", action="store_true", help="machine-readable report")
    v.add_argument("--strict", action="store_true", help="treat warnings as failures (exit 1)")
    v.add_argument("--quiet", action="store_true", help="no text output (exit code only)")
    v.add_argument("--font", help="override the font path/family")
    v.add_argument("--no-ffmpeg", action="store_true", help="pretend FFmpeg is unavailable")
    v.set_defaults(func=cmd_validate)

    # render
    r = sub.add_parser("render", help="render the timeline to MP4 (FFmpeg) or frame-sequence fallback")
    r.add_argument("spec")
    r.add_argument("--out", "-o", default="out/video.mp4", help="output path (default out/video.mp4)")
    r.add_argument("--range", type=_parse_range, default=None, metavar="A-B", help="render only this time range in seconds")
    r.add_argument("--scale", type=float, default=1.0, help="resolution scale factor (e.g. 0.5 for a quick preview)")
    r.add_argument("--fps", type=float, default=None, help="override fps")
    r.add_argument("--crf", type=int, default=20, help="libx264 CRF (default 20)")
    r.add_argument("--x264-preset", default="medium", help="libx264 preset (default medium)")
    r.add_argument("--no-audio", action="store_true", help="do not mux the BGM")
    r.add_argument("--gif", action="store_true", help="also write an animated GIF preview")
    r.add_argument("--gif-width", type=int, default=480)
    r.add_argument("--frames-only", action="store_true", help="skip MP4: write PNG frames + GIF + FFmpeg script")
    r.add_argument("--frames-dir", default=None, help="where to write PNG frames")
    r.add_argument("--keep-frames", action="store_true", help="also keep the PNG frames when encoding MP4")
    r.add_argument("--no-storyboard", action="store_true")
    r.add_argument("--no-html", action="store_true")
    r.add_argument("--no-extras", action="store_true", help="shorthand for --no-storyboard --no-html")
    r.add_argument("--no-manifest", action="store_true")
    r.add_argument("--manifest", default=None, help="manifest path (default <out>.manifest.json)")
    r.add_argument("--storyboard-frames", type=int, default=8)
    r.add_argument("--storyboard-width", type=int, default=480)
    r.add_argument("--embed-video", choices=["auto", "always", "never"], default="auto",
                   help="embed the MP4 into the HTML previewer (auto: when <= 2.5 MB)")
    r.add_argument("--no-ffmpeg", action="store_true", help="force the frame-sequence fallback (simulate no FFmpeg)")
    r.add_argument("--no-deterministic", action="store_true", help="drop the bitexact FFmpeg flags")
    r.add_argument("--skip-validate", action="store_true", help="render even if validation reports errors (not recommended)")
    r.add_argument("--font", help="override the font path/family")
    r.add_argument("--remux-audio", default=None, metavar="OLD_MP4",
                   help="copy the video stream of OLD_MP4 and only re-encode the BGM (audio-only change)")
    r.add_argument("--json", action="store_true", help="print the manifest JSON")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_render)

    # frame
    f = sub.add_parser("frame", help="render a single frame to PNG/JPEG")
    f.add_argument("spec")
    f.add_argument("--time", "-t", type=float, required=True, help="timeline time in seconds")
    f.add_argument("--out", "-o", required=True)
    f.add_argument("--scale", type=float, default=1.0)
    f.add_argument("--no-subtitles", action="store_true")
    f.add_argument("--font")
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=cmd_frame)

    # storyboard
    s = sub.add_parser("storyboard", help="contact-sheet PNG (+ optional offline HTML previewer)")
    s.add_argument("spec")
    s.add_argument("--out", "-o", default="out/storyboard.png")
    s.add_argument("--max-frames", type=int, default=8)
    s.add_argument("--thumb-width", type=int, default=480)
    s.add_argument("--columns", type=int, default=None)
    s.add_argument("--scale", type=float, default=1.0)
    s.add_argument("--html", default=None, help="also write the HTML timeline previewer to this path")
    s.add_argument("--font")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_storyboard)

    # preview
    pr = sub.add_parser("preview", help="self-contained offline HTML timeline previewer")
    pr.add_argument("spec")
    pr.add_argument("--out", "-o", default="out/preview.html")
    pr.add_argument("--video", default=None, help="rendered MP4 to embed/link")
    pr.add_argument("--embed-video", choices=["auto", "always", "never"], default="auto")
    pr.add_argument("--max-keyframes", type=int, default=12)
    pr.add_argument("--scale", type=float, default=1.0)
    pr.add_argument("--font")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_preview)

    # diff
    d = sub.add_parser("diff", help="diff two timelines: changed ranges + partial re-render hints")
    d.add_argument("old")
    d.add_argument("new")
    d.add_argument("--old-manifest", default=None, metavar="MANIFEST.json",
                   help="manifest of the previous render (its recorded asset SHA-256 values reveal assets overwritten in place)")
    d.add_argument("--json", action="store_true")
    d.add_argument("--check", action="store_true", help="exit 1 when anything changed (CI gate)")
    d.add_argument("--quiet", action="store_true")
    d.set_defaults(func=cmd_diff)

    # info
    i = sub.add_parser("info", help="timeline summary + validation status")
    i.add_argument("spec")
    i.add_argument("--font")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_info)

    # preset
    pz = sub.add_parser("preset", help="list built-in presets or print one preset's defaults")
    pz.add_argument("name", nargs="?")
    pz.add_argument("--list", action="store_true")
    pz.add_argument("--json", action="store_true")
    pz.set_defaults(func=cmd_preset)

    # new
    n = sub.add_parser("new", help="write a ready-to-render starter timeline for a preset")
    n.add_argument("--preset", default="drone-showreel")
    n.add_argument("--out", "-o", default="timeline.json")
    n.add_argument("--force", action="store_true")
    n.add_argument("--json", action="store_true")
    n.set_defaults(func=cmd_new)

    # schema
    sc = sub.add_parser("schema", help="print the JSON Schema of timeline.json")
    sc.add_argument("--out", "-o", default=None)
    sc.set_defaults(func=cmd_schema)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except SpecError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
