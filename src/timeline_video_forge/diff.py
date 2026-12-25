"""``forge diff old.json new.json`` — edit diff with partial re-render hints for AI agents.

Compares two timeline specs and answers the question a render loop actually
asks: *what do I need to re-render?*

* Global changes (resolution, fps, background, subtitle style, safe zone, font)
  → a full re-render is unavoidable; reported under ``full_render_reasons``.
* Clip content is compared by a visual fingerprint that includes the SHA-256 of
  referenced asset files, so replacing ``bridge.jpg`` with different pixels is
  detected even when the spec text did not change.
* Every changed clip / subtitle becomes a time range on the **new** timeline,
  padded for crossfades / wipes around the change and merged into minimal
  contiguous segments.  Each segment carries a ready-to-run
  ``forge render new.json --range A-B`` command.
* An audio-only change does not need any pixel work: it reports
  ``audio_only_change: true`` and a ``--remux-audio OLD.mp4`` command that
  copies the existing video stream and re-encodes only the BGM.
* ``--check`` turns the diff into a CI gate (exit 1 when anything changed).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schema import Clip, Subtitle, Timeline, load_timeline
from .util import sha256_file, sha256_json

EPS = 1e-6


def _asset_sig(path: Optional[Path], asset_map: Optional[Dict[str, str]] = None) -> Optional[str]:
    """SHA-256 of an asset file; ``asset_map`` overrides with the hash recorded in an old manifest."""
    if path is None:
        return None
    p = Path(path)
    key = str(p.resolve())
    if asset_map is not None and key in asset_map:
        return asset_map[key]
    if not p.exists():
        return "MISSING"
    try:
        return sha256_file(p)
    except Exception:
        return "UNREADABLE"


def load_manifest_asset_map(manifest_path: str | Path) -> Dict[str, str]:
    """Map ``resolved absolute asset path -> sha256`` from a ``forge render`` manifest."""
    d = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for a in d.get("assets", []):
        if isinstance(a, dict) and a.get("path") and a.get("sha256"):
            out[str(Path(a["path"]).resolve())] = str(a["sha256"])
    return out


def clip_visual_payload(clip: Clip, asset_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Everything that affects the pixels of a clip except its timeline position."""
    d = clip.to_dict()
    d.pop("start", None)
    d.pop("duration", None)
    d["asset_sha256"] = _asset_sig(clip.source_path, asset_map) if clip.type in ("image", "video") else None
    if clip.type == "endcard":
        d["logo_sha256"] = _asset_sig(clip.logo_path, asset_map)
    return d


def clip_visual_fingerprint(clip: Clip, asset_map: Optional[Dict[str, str]] = None) -> str:
    return sha256_json(clip_visual_payload(clip, asset_map))


def _global_payload(tl: Timeline) -> Dict[str, Any]:
    return {
        "width": tl.width, "height": tl.height, "fps": tl.fps, "background": tl.background,
        "font": tl.style.font, "accent_color": tl.style.accent_color,
        "subtitle": tl.style.subtitle.to_dict(), "safe_zone": tl.style.safe_zone.to_dict(),
    }


def _sub_sig(s: Subtitle) -> Dict[str, Any]:
    return {"start": round(s.start, 4), "end": round(s.end, 4), "text": s.text, "style": s.style}


def _next_overlap_end(tl: Timeline, clip: Clip) -> float:
    """End of the transition window that the *next* clip opens over this clip's tail."""
    later = sorted([c for c in tl.clips if c.start >= clip.start - EPS and c.id != clip.id], key=lambda c: c.start)
    end = clip.end
    for c in later:
        if c.start < clip.end + EPS and c.overlap_in_duration() > 0:
            end = max(end, min(clip.end, c.start + c.overlap_in_duration()))
            break
    return end


def _merge_ranges(ranges: List[Dict[str, Any]], gap_tolerance: float = 0.02) -> List[Dict[str, Any]]:
    if not ranges:
        return []
    rs = sorted(ranges, key=lambda r: (r["start"], r["end"]))
    merged: List[Dict[str, Any]] = []
    for r in rs:
        if merged and r["start"] <= merged[-1]["end"] + gap_tolerance:
            m = merged[-1]
            m["end"] = max(m["end"], r["end"])
            m["reasons"] = list(dict.fromkeys(m["reasons"] + r["reasons"]))
            m["changed_clips"] = list(dict.fromkeys(m["changed_clips"] + r["changed_clips"]))
            m["changed_subtitles"] = sorted(set(m["changed_subtitles"] + r["changed_subtitles"]))
        else:
            merged.append({"start": r["start"], "end": r["end"], "reasons": list(r["reasons"]),
                           "changed_clips": list(r["changed_clips"]), "changed_subtitles": list(r["changed_subtitles"])})
    return merged


def diff_timelines(old_path: str | Path, new_path: str | Path,
                   old_manifest: Optional[str | Path] = None) -> Dict[str, Any]:
    """Compare two specs. ``old_manifest`` (a ``forge render`` manifest of the old render) lets the diff
    spot asset files that were overwritten in place since that render, because it carries the SHA-256
    the old render actually used.  Without it, asset hashes are read from the files as they are now."""
    old_map: Optional[Dict[str, str]] = None
    if old_manifest is not None:
        try:
            old_map = load_manifest_asset_map(old_manifest)
        except Exception:
            old_map = None
    old_tl, old_issues = load_timeline(old_path)
    new_tl, new_issues = load_timeline(new_path)
    result: Dict[str, Any] = {
        "ok": True, "old_path": str(old_path), "new_path": str(new_path),
        "old_manifest": str(old_manifest) if old_manifest is not None else None,
        "asset_change_detection": "old-manifest" if old_map is not None else "current-files",
        "identical": False, "re_render_needed": False, "full_render_required": False,
        "full_render_reasons": [], "audio_only_change": False,
        "changes": {"meta": [], "clips": {"added": [], "removed": [], "changed": [], "timing": []},
                    "subtitles": {"added": [], "removed": [], "changed": []}, "audio": {"changed": False, "fields": []}},
        "segments": [], "total_changed_s": 0.0, "changed_percent": 0.0, "unchanged_s": 0.0,
        "commands": {"full": None, "segments": [], "remux_audio": None},
    }
    for name, tl, issues in (("old", old_tl, old_issues), ("new", new_tl, new_issues)):
        errs = [i for i in issues if i.get("severity", "error") == "error"]
        if tl is None or errs:
            result["ok"] = False
            result["error"] = {"which": name, "issues": errs or issues}
            return result
    assert old_tl is not None and new_tl is not None
    result["old"] = {"path": str(old_path), "title": old_tl.title, "duration_s": round(old_tl.duration, 4),
                     "fps": old_tl.fps, "spec_sha256": sha256_json(old_tl.to_dict()), "clips": len(old_tl.clips)}
    result["new"] = {"path": str(new_path), "title": new_tl.title, "duration_s": round(new_tl.duration, 4),
                     "fps": new_tl.fps, "spec_sha256": sha256_json(new_tl.to_dict()), "clips": len(new_tl.clips)}
    result["commands"]["full"] = f'forge render "{Path(new_path).as_posix()}" --out out.mp4'

    # ---- meta / global
    g_old, g_new = _global_payload(old_tl), _global_payload(new_tl)
    for k in g_old:
        if g_old[k] != g_new[k]:
            entry = {"field": k, "old": g_old[k], "new": g_new[k], "requires_full_render": True}
            result["changes"]["meta"].append(entry)
            result["full_render_reasons"].append(f"{k} changed")
    if old_tl.title != new_tl.title:
        result["changes"]["meta"].append({"field": "title", "old": old_tl.title, "new": new_tl.title,
                                          "requires_full_render": False})
    if old_tl.preset != new_tl.preset:
        result["changes"]["meta"].append({"field": "preset", "old": old_tl.preset, "new": new_tl.preset,
                                          "requires_full_render": False})

    # ---- clips
    old_by_id = {c.id: c for c in old_tl.clips}
    new_by_id = {c.id: c for c in new_tl.clips}
    clip_ranges: List[Dict[str, Any]] = []

    def add_clip_range(clip: Clip, reason: str, t0: Optional[float] = None, t1: Optional[float] = None) -> None:
        start = clip.start if t0 is None else t0
        end = _next_overlap_end(new_tl, clip) if t1 is None else t1
        end = min(max(end, start), new_tl.duration)
        clip_ranges.append({"start": max(0.0, start), "end": end, "reasons": [reason],
                            "changed_clips": [clip.id], "changed_subtitles": []})

    for cid, nc in new_by_id.items():
        oc = old_by_id.get(cid)
        if oc is None:
            result["changes"]["clips"]["added"].append({"id": cid, "type": nc.type, "start": round(nc.start, 3), "end": round(nc.end, 3)})
            add_clip_range(nc, f"clip '{cid}' added")
            continue
        fp_old, fp_new = clip_visual_fingerprint(oc, old_map), clip_visual_fingerprint(nc)
        timing_changed = abs(oc.start - nc.start) > 1e-4 or abs(oc.duration - nc.duration) > 1e-4
        if fp_old != fp_new:
            p_old, p_new = clip_visual_payload(oc, old_map), clip_visual_payload(nc)
            fields = sorted([k for k in set(p_old) | set(p_new) if p_old.get(k) != p_new.get(k)])
            reasons = []
            if ("asset_sha256" in fields) or ("logo_sha256" in fields):
                reasons.append("asset content changed")
            other = [f for f in fields if f not in ("asset_sha256", "logo_sha256")]
            if other:
                reasons.append("fields: " + ", ".join(other))
            result["changes"]["clips"]["changed"].append({
                "id": cid, "fields": fields, "reasons": reasons,
                "old_start": round(oc.start, 3), "old_end": round(oc.end, 3),
                "new_start": round(nc.start, 3), "new_end": round(nc.end, 3),
            })
            add_clip_range(nc, f"clip '{cid}' changed ({'; '.join(reasons)})")
        if timing_changed:
            result["changes"]["clips"]["timing"].append({
                "id": cid, "old_start": round(oc.start, 3), "old_end": round(oc.end, 3),
                "new_start": round(nc.start, 3), "new_end": round(nc.end, 3),
            })
            if fp_old == fp_new:  # already covered by the content range otherwise
                add_clip_range(nc, f"clip '{cid}' timing changed ({oc.start:.2f}-{oc.end:.2f} s -> {nc.start:.2f}-{nc.end:.2f} s)")
    for cid, oc in old_by_id.items():
        if cid not in new_by_id:
            result["changes"]["clips"]["removed"].append({"id": cid, "type": oc.type, "old_start": round(oc.start, 3), "old_end": round(oc.end, 3)})
            s = min(max(0.0, oc.start), new_tl.duration)
            e = min(max(oc.end, s), new_tl.duration)
            clip_ranges.append({"start": s, "end": e, "reasons": [f"clip '{cid}' removed (was {oc.start:.2f}-{oc.end:.2f} s)"],
                                "changed_clips": [cid], "changed_subtitles": []})

    # ---- subtitles (matched by position)
    old_subs = [_sub_sig(s) for s in old_tl.subtitles]
    new_subs = [_sub_sig(s) for s in new_tl.subtitles]
    sub_ranges: List[Dict[str, Any]] = []
    for i in range(max(len(old_subs), len(new_subs))):
        if i >= len(old_subs):
            ns = new_subs[i]
            result["changes"]["subtitles"]["added"].append({"index": i, **ns})
            sub_ranges.append({"start": max(0.0, ns["start"]), "end": min(new_tl.duration, ns["end"]),
                               "reasons": [f"subtitle {i} added"], "changed_clips": [], "changed_subtitles": [i]})
            continue
        if i >= len(new_subs):
            os_ = old_subs[i]
            result["changes"]["subtitles"]["removed"].append({"index": i, **os_})
            s = min(max(0.0, os_["start"]), new_tl.duration)
            e = min(max(os_["end"], s), new_tl.duration)
            sub_ranges.append({"start": s, "end": e, "reasons": [f"subtitle {i} removed"], "changed_clips": [], "changed_subtitles": [i]})
            continue
        os_, ns = old_subs[i], new_subs[i]
        if os_ != ns:
            fields = sorted([k for k in set(os_) | set(ns) if os_.get(k) != ns.get(k)])
            result["changes"]["subtitles"]["changed"].append({"index": i, "fields": fields, "old": os_, "new": ns})
            sub_ranges.append({"start": max(0.0, ns["start"]), "end": min(new_tl.duration, ns["end"]),
                               "reasons": [f"subtitle {i} changed ({', '.join(fields)})"],
                               "changed_clips": [], "changed_subtitles": [i]})

    # ---- audio
    a_old = old_tl.audio.to_dict() if old_tl.audio else None
    a_new = new_tl.audio.to_dict() if new_tl.audio else None
    bgm_old = _asset_sig(old_tl.audio.bgm_path, old_map) if (old_tl.audio and old_tl.audio.bgm_path) else None
    bgm_new = _asset_sig(new_tl.audio.bgm_path) if (new_tl.audio and new_tl.audio.bgm_path) else None
    audio_changed = (a_old != a_new) or (bgm_old != bgm_new)
    if audio_changed:
        fields = []
        if a_old is None or a_new is None:
            fields.append("bgm" if (a_old is None) != (a_new is None) else "config")
        else:
            fields = sorted([k for k in set(a_old) | set(a_new) if a_old.get(k) != a_new.get(k)])
        if bgm_old != bgm_new:
            fields.append("bgm_file_sha256")
        result["changes"]["audio"] = {"changed": True, "fields": sorted(set(fields))}

    # ---- assemble segments
    visual_changed = bool(clip_ranges)
    subtitle_changed = bool(sub_ranges)
    full_required = bool(result["full_render_reasons"])
    result["full_render_required"] = full_required

    if full_required:
        result["segments"] = [{
            "index": 1, "start": 0.0, "end": round(new_tl.duration, 3), "duration_s": round(new_tl.duration, 3),
            "reasons": list(result["full_render_reasons"]), "changed_clips": [], "changed_subtitles": [],
            "frame_range": [0, new_tl.frame_count],
            "commands": [result["commands"]["full"]],
        }]
    elif visual_changed or subtitle_changed:
        merged = _merge_ranges(clip_ranges + sub_ranges)
        fps = float(new_tl.fps)
        for idx, m in enumerate(merged, start=1):
            start = round(m["start"], 3)
            end = round(m["end"], 3)
            f0 = max(0, int(math.floor(start * fps)))
            f1 = min(new_tl.frame_count, int(math.ceil(end * fps)))
            cmd = f'forge render "{Path(new_path).as_posix()}" --range {start:.3f}-{end:.3f} --out out/seg_{idx:02d}.mp4'
            result["segments"].append({
                "index": idx, "start": start, "end": end, "duration_s": round(end - start, 3),
                "reasons": m["reasons"], "changed_clips": m["changed_clips"], "changed_subtitles": m["changed_subtitles"],
                "frame_range": [f0, f1], "commands": [cmd],
            })
        result["commands"]["segments"] = [s["commands"][0] for s in result["segments"]]

    total_changed = sum(s["duration_s"] for s in result["segments"])
    result["total_changed_s"] = round(min(total_changed, new_tl.duration), 3)
    result["unchanged_s"] = round(max(0.0, new_tl.duration - result["total_changed_s"]), 3)
    result["changed_percent"] = round(100.0 * result["total_changed_s"] / new_tl.duration, 1) if new_tl.duration > 0 else 0.0

    any_content_change = bool(full_required or visual_changed or subtitle_changed or
                              result["changes"]["clips"]["removed"] or result["changes"]["clips"]["added"] or
                              result["changes"]["clips"]["timing"] or audio_changed or result["changes"]["meta"])
    identical = not any_content_change
    result["identical"] = identical
    result["re_render_needed"] = bool(full_required or visual_changed or subtitle_changed or
                                      result["changes"]["clips"]["removed"] or result["changes"]["clips"]["added"] or
                                      result["changes"]["clips"]["timing"])
    # audio-only change (no pixel work)
    result["audio_only_change"] = bool(audio_changed and not result["re_render_needed"] and not full_required)
    if result["audio_only_change"]:
        new_out = Path(new_path).with_suffix(".mp4").as_posix()
        result["commands"]["remux_audio"] = (
            f'forge render "{Path(new_path).as_posix()}" --remux-audio PREVIOUS.mp4 --out "{new_out}"'
        )
        result["remux_audio_note"] = ("only the audio track changed: copy the video stream of the previous MP4 and re-encode the BGM "
                                     "(replace PREVIOUS.mp4 with the path of the last rendered MP4)")
    return result


def format_diff_text(d: Dict[str, Any]) -> str:
    if not d.get("ok"):
        err = d.get("error", {})
        lines = [f"DIFF FAILED: could not load the {err.get('which', '?')} spec"]
        for i in err.get("issues", []):
            lines.append(f"  [{i.get('code')}] {i.get('message')}")
        return "\n".join(lines)
    if d["identical"]:
        return "No changes: the two timelines are identical (nothing to re-render)."
    lines: List[str] = []
    o, n = d["old"], d["new"]
    lines.append(f"Timeline diff  old {o['duration_s']:g} s -> new {n['duration_s']:g} s")
    if d["full_render_required"]:
        lines.append("FULL RE-RENDER REQUIRED: " + "; ".join(d["full_render_reasons"]))
    ch = d["changes"]
    if ch["meta"]:
        lines.append("Meta changes:")
        for m in ch["meta"]:
            lines.append(f"  ~ {m['field']}: {m['old']!r} -> {m['new']!r}" + ("  [full re-render]" if m["requires_full_render"] else "  [metadata only]"))
    for kind in ("added", "removed", "changed", "timing"):
        for c in ch["clips"][kind]:
            if kind == "added":
                lines.append(f"  + clip {c['id']!r} ({c['type']}) {c['start']:.2f}-{c['end']:.2f} s")
            elif kind == "removed":
                lines.append(f"  - clip {c['id']!r} was at {c['old_start']:.2f}-{c['old_end']:.2f} s")
            elif kind == "changed":
                lines.append(f"  ~ clip {c['id']!r} changed: {'; '.join(c['reasons'])}")
            else:
                lines.append(f"  ↕ clip {c['id']!r} moved: {c['old_start']:.2f}-{c['old_end']:.2f} -> {c['new_start']:.2f}-{c['new_end']:.2f} s")
    for kind in ("added", "removed", "changed"):
        for s in ch["subtitles"][kind]:
            if kind == "changed":
                lines.append(f"  ~ subtitle {s['index']} changed ({', '.join(s['fields'])}): {s['old']['text'][:40]!r} -> {s['new']['text'][:40]!r}")
            else:
                lines.append(f"  {('+' if kind == 'added' else '-')} subtitle {s['index']}: {s.get('text', '')[:50]!r} ({s.get('start', 0):.2f}-{s.get('end', 0):.2f} s)")
    if ch["audio"]["changed"]:
        lines.append(f"  ~ audio changed: {', '.join(ch['audio']['fields'])}")
    lines.append("")
    if d["segments"]:
        lines.append(f"Re-render {len(d['segments'])} segment(s): {d['total_changed_s']:g} s of {n['duration_s']:g} s ({d['changed_percent']:g}% changed, {d['unchanged_s']:g} s untouched)")
        for s in d["segments"]:
            lines.append(f"  [{s['index']}] {s['start']:.3f} - {s['end']:.3f} s  (frames {s['frame_range'][0]}-{s['frame_range'][1]})")
            for r in s["reasons"]:
                lines.append(f"        · {r}")
            lines.append(f"        $ {s['commands'][0]}")
    if d["audio_only_change"]:
        lines.append("Audio-only change: no pixels changed — remux the existing MP4 (video stream copied):")
        lines.append(f"  $ {d['commands']['remux_audio']}")
        lines.append("  (replace PREVIOUS.mp4 with the path of the last rendered MP4)")
    if not d["segments"] and not d["audio_only_change"] and not d["identical"]:
        lines.append("Only metadata changed (title/preset) — no re-render needed; regenerate the storyboard/HTML if you use them.")
    return "\n".join(lines)
