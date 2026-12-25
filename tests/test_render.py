"""Render pipeline: MP4 via FFmpeg, determinism, even padding, BGM, range, fallback, GIF, storyboard, HTML, remux."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from timeline_video_forge.render import (
    RenderError, RenderOptions, ValidationFailed, build_audio_filter, probe_media, remux_audio,
    render_single_frame, render_timeline, scale_timeline, slice_timeline,
)
from timeline_video_forge.schema import load_timeline_strict
from timeline_video_forge.storyboard import build_contact_sheet, build_html_player
from timeline_video_forge.util import sha256_file
from timeline_video_forge.validate import validate_timeline_obj

from conftest import HAS_FFMPEG, build, tiny_spec, write_json, write_logo, write_scene, write_tone

pytestmark = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not available")


def _spec_file(tmp_path, spec) -> Path:
    return write_json(tmp_path / "timeline.json", spec)


def _asset_spec() -> dict:
    spec = tiny_spec()
    spec["meta"] = {"title": "tiny test", "width": 128, "height": 72, "fps": 8}
    spec["clips"] = [
        {"id": "img", "type": "image", "source": "assets/scene.png", "duration": 1.0,
         "ken_burns": {"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.2, "x": 0.45, "y": 0.55}, "easing": "linear"},
         "titles": [{"text": "T", "position": "top", "size": 12, "start": 0.1, "end": 0.9}]},
        {"id": "end", "type": "endcard", "duration": 0.75, "title": "THANKS", "subtitle": "bye", "cta": "link",
         "logo": "assets/logo.png", "transition_in": {"type": "fade", "duration": 0.2}},
    ]
    spec["subtitles"] = [{"start": 0.1, "end": 0.9, "text": "hi"}]
    spec["audio"] = {"bgm": "assets/bgm.wav", "volume": 0.6, "fade_in": 0.2, "fade_out": 0.3, "loop": True}
    return spec


# --------------------------------------------------------------------------- MP4 basics
def test_render_mp4_basic(tmp_path, assets):
    spec = _asset_spec()
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    out = tmp_path / "out" / "video.mp4"
    m = render_timeline(tl, RenderOptions(out=out, storyboard_frames=4, storyboard_thumb_width=160))
    assert out.exists() and out.stat().st_size > 2000
    assert m["render"]["backend"] == "ffmpeg"
    v = m["verified"]
    assert v["width"] == 128 and v["height"] == 72 and v["codec"] == "h264" and v["pix_fmt"] == "yuv420p"
    assert v["has_audio"] is True and v["audio_codec"] == "aac"
    assert v["duration_s"] == pytest.approx(1.75, abs=0.08)
    assert v["nb_frames"] == m["timeline"]["frame_count"] == 14
    assert len(m["render"]["pixel_digest_sha256"]) == 64
    # manifest written next to the mp4 and JSON-serialisable
    mp = Path(m["outputs"]["manifest"])
    assert mp.exists()
    saved = json.loads(mp.read_text(encoding="utf-8"))
    assert saved["timeline"]["title"] == "tiny test"
    # assets hashed
    kinds = {a["kind"]: a for a in m["assets"]}
    assert kinds["source"]["sha256"] == sha256_file(assets / "scene.png")
    assert kinds["logo"]["sha256"] == sha256_file(assets / "logo.png")
    assert kinds["bgm"]["sha256"] == sha256_file(assets / "bgm.wav")
    # outputs
    assert Path(m["outputs"]["storyboard"]).exists()
    assert Path(m["outputs"]["html"]).exists()
    assert m["warnings"] == []


def test_render_is_deterministic(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    m1 = render_timeline(tl, RenderOptions(out=a, storyboard=False, html=False, manifest=False))
    m2 = render_timeline(tl, RenderOptions(out=b, storyboard=False, html=False, manifest=False))
    assert m1["render"]["pixel_digest_sha256"] == m2["render"]["pixel_digest_sha256"]
    assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()


def test_odd_resolution_is_padded_to_even(tmp_path):
    spec = tiny_spec()
    spec["meta"].update({"width": 97, "height": 55})
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    rep = validate_timeline_obj(tl, list(tl.issues))
    assert rep.ok and "W_ODD_DIMENSION" in [f["code"] for f in rep.findings]
    out = tmp_path / "odd.mp4"
    m = render_timeline(tl, RenderOptions(out=out, storyboard=False, html=False, manifest=False))
    assert m["timeline"]["padded_for_even"] is True
    assert m["verified"]["width"] == 98 and m["verified"]["height"] == 56


def test_audio_filter_envelope_and_volume(tmp_path, assets):
    spec = _asset_spec()
    tl = load_timeline_strict(_spec_file(tmp_path, spec))
    info = build_audio_filter(tl, 0.0, tl.duration)
    assert info is not None
    f = info["filter"]
    assert "volume=0.6000" in f and "afade=t=in:st=0:d=0.200000" in f
    fo_start = tl.duration - 0.3
    assert f"afade=t=out:st={fo_start:.6f}:d=0.300000" in f
    assert "adelay" not in f  # audio.start == 0
    # audio.start delays the BGM inside the segment
    tl.audio.start = 0.5
    info2 = build_audio_filter(tl, 0.0, tl.duration)
    assert "adelay=500:all=1" in info2["filter"] and "end=1.250000" in info2["filter"]
    # segment that begins after the BGM start: trim offset, no delay
    info3 = build_audio_filter(tl, 0.8, 1.6)
    assert info3 is not None and "atrim=start=0.300000" in info3["filter"] and "adelay" not in info3["filter"]
    # segment after the BGM began long ago: fade-in already finished -> no fade in
    info4 = build_audio_filter(tl, 1.0, 1.5)
    assert "t=in" not in info4["filter"]


def test_render_without_audio(tmp_path):
    spec = tiny_spec()
    spec["audio"] = {"bgm": "assets/bgm.wav"}  # missing file would fail validation, so test no-audio instead
    spec.pop("audio")
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    out = tmp_path / "na.mp4"
    m = render_timeline(tl, RenderOptions(out=out, storyboard=False, html=False, manifest=False))
    assert m["verified"]["has_audio"] is False and m["audio"]["muxed"] is False


def test_render_no_audio_flag_disables_mux(tmp_path, assets):
    p = _spec_file(tmp_path, _asset_spec())
    tl = load_timeline_strict(p)
    out = tmp_path / "mute.mp4"
    m = render_timeline(tl, RenderOptions(out=out, audio=False, storyboard=False, html=False, manifest=False))
    assert m["verified"]["has_audio"] is False


def test_render_range_segment(tmp_path):
    spec = tiny_spec()
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    out = tmp_path / "seg.mp4"
    m = render_timeline(tl, RenderOptions(out=out, range_spec=(0.5, 1.25), storyboard=False, html=False, manifest=False))
    assert m["timeline"]["segment"] == [0.5, 1.25]
    assert m["timeline"]["segment_duration_s"] == pytest.approx(0.75)
    assert m["timeline"]["frame_count"] == 6
    assert m["timeline"]["frame_index_range"] == [4, 10]
    assert m["verified"]["nb_frames"] == 6
    assert m["verified"]["duration_s"] == pytest.approx(0.75, abs=0.05)
    # invalid ranges
    with pytest.raises(RenderError):
        render_timeline(tl, RenderOptions(out=tmp_path / "x.mp4", range_spec=(1.2, 1.2), storyboard=False, html=False, manifest=False))
    with pytest.raises(RenderError):
        render_timeline(tl, RenderOptions(out=tmp_path / "x.mp4", range_spec=(5.0, 6.0), storyboard=False, html=False, manifest=False))


def test_render_scale_and_fps_override(tmp_path):
    spec = tiny_spec()
    spec["meta"].update({"width": 192, "height": 108})
    spec["style"]["subtitle"].update({"font_size": 20, "margin_v": 16})
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    out = tmp_path / "small.mp4"
    m = render_timeline(tl, RenderOptions(out=out, scale=0.5, fps=4, storyboard=False, html=False, manifest=False))
    assert m["verified"]["width"] == 96 and m["verified"]["height"] == 54
    assert m["timeline"]["fps"] == 4.0 and m["timeline"]["frame_count"] == 8
    assert m["verified"]["fps"] == pytest.approx(4.0)


def test_scale_timeline_scales_text_fields(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    s = scale_timeline(tl, 0.5)
    assert (s.width, s.height) == (48, 27) or (s.width % 2 == 0 and s.height == 28)
    assert s.style.subtitle.font_size == 6 or s.style.subtitle.font_size == max(8, round(12 * 0.5))
    assert s.clips[0].id == tl.clips[0].id and s.clips[0].duration == tl.clips[0].duration


def test_slice_timeline_rebases_and_clips(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    seg = slice_timeline(tl, 0.5, 1.5)
    assert [c.id for c in seg.clips] == ["a", "b"]
    assert seg.clips[0].start == pytest.approx(-0.5) and seg.clips[1].start == pytest.approx(0.5)
    assert seg.subtitles[0].start == pytest.approx(0.0) and seg.subtitles[0].end == pytest.approx(0.4)
    assert seg.duration == pytest.approx(1.5)


def test_render_validation_failure(tmp_path):
    spec = {"meta": {"width": 40, "height": 40, "fps": 10},
            "style": {"subtitle": {"font_size": 8, "margin_v": 4, "box_pad": 0, "box_color": None}},
            "clips": [{"id": "a", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.0},
                      {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "start": 1.5}]}
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    with pytest.raises(ValidationFailed) as ei:
        render_timeline(tl, RenderOptions(out=tmp_path / "bad.mp4", storyboard=False, html=False, manifest=False))
    assert ei.value.report.errors >= 1 and any(f["code"] == "E_GAP" for f in ei.value.report.findings)
    # --skip-validate renders anyway
    m = render_timeline(tl, RenderOptions(out=tmp_path / "ok.mp4", storyboard=False, html=False, manifest=False, validate=False))
    assert Path(m["outputs"]["mp4"]).exists()


# --------------------------------------------------------------------------- fallback / gif
def test_frames_fallback_and_script_execution(tmp_path, assets):
    p = _spec_file(tmp_path, _asset_spec())
    tl = load_timeline_strict(p)
    out = tmp_path / "fb" / "video.mp4"
    m = render_timeline(tl, RenderOptions(out=out, no_ffmpeg=True, storyboard=False, html=False))
    assert m["render"]["backend"] == "frames-fallback" and m["outputs"]["mp4"] is None
    frames_dir = Path(m["outputs"]["frames_dir"])
    frames = sorted(frames_dir.glob("frame_*.png"))
    assert len(frames) == m["timeline"]["frame_count"] == 14
    assert Image.open(frames[0]).size == (128, 72)
    gif = Path(m["outputs"]["gif"])
    assert gif.exists() and Image.open(gif).is_animated
    script = Path(m["outputs"]["ffmpeg_script"])
    assert script.exists() and script.stat().st_mode & 0o111
    text = script.read_text(encoding="utf-8")
    assert "frame_%06d.png" in text and "libx264" in text and "stream_loop" in text and "bgm.wav" in text
    # running the generated script on this FFmpeg machine produces the MP4
    res = subprocess.run(["bash", str(script)], cwd=str(script.parent), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    mp4 = script.parent / "video.mp4"
    assert mp4.exists()
    pr = probe_media(mp4)
    assert pr["width"] == 128 and pr["height"] == 72 and pr["has_audio"] is True
    assert pr["nb_frames"] == 14


def test_frames_only_with_ffmpeg(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    out = tmp_path / "fo" / "v.mp4"
    m = render_timeline(tl, RenderOptions(out=out, frames_only=True, storyboard=False, html=False, manifest=False))
    assert m["render"]["backend"] == "frames-only"
    assert m["outputs"]["mp4"] is None and Path(m["outputs"]["frames_dir"]).is_dir()
    assert Path(m["outputs"]["gif"]).exists() and Path(m["outputs"]["ffmpeg_script"]).exists()


def test_gif_option_with_mp4(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    out = tmp_path / "g.mp4"
    m = render_timeline(tl, RenderOptions(out=out, gif=True, storyboard=False, html=False, manifest=False))
    gif = Image.open(m["outputs"]["gif"])
    assert gif.is_animated and gif.n_frames >= 2


# --------------------------------------------------------------------------- storyboard / HTML
def test_storyboard_contact_sheet(tmp_path, assets):
    p = _spec_file(tmp_path, _asset_spec())
    tl = load_timeline_strict(p)
    out = tmp_path / "sheet.png"
    info = build_contact_sheet(tl, out, max_frames=4, thumb_width=160)
    assert out.exists() and info["frames"] == 2  # one per clip (image + endcard)
    assert [s["clip_id"] for s in info["samples"]] == ["img", "end"]
    im = Image.open(out)
    assert im.size == (info["width"], info["height"]) and info["width"] > 2 * 160


def test_html_player_self_contained_and_content(tmp_path, assets):
    p = _spec_file(tmp_path, _asset_spec())
    tl = load_timeline_strict(p)
    rep = validate_timeline_obj(tl, list(tl.issues))
    out = tmp_path / "player.html"
    info = build_html_player(tl, out, validation=rep.to_dict(), embed_video="never")
    html = out.read_text(encoding="utf-8")
    assert "@@DATA@@" not in html and "@@TITLE@@" not in html
    assert "window.__TIMELINE__ = {" in html
    assert 'src="http' not in html and "src='http" not in html and "<link" not in html
    assert "tiny test" in html
    assert "hi" in html and '"subtitles"' in html
    assert "data:image/jpeg;base64," in html and "data:audio/wav;base64," in html
    assert info["audio_embedded"] is True and info["video_embedded"] is False
    # keyframes: at least one per clip
    data = json.loads(re.search(r"window\.__TIMELINE__ = (\{.*?\});\s*</script>", html, re.S).group(1))
    assert {k["clipId"] for k in data["keyframes"]} == {"img", "end"}
    assert len(data["subtitles"]) == 1 and data["subtitles"][0]["cps"] == pytest.approx(2.5)
    assert data["validation"]["errors"] == 0
    # embed_video auto: small mp4 gets embedded after render
    out_mp4 = tmp_path / "v.mp4"
    m = render_timeline(tl, RenderOptions(out=out_mp4, storyboard=False, html=False, manifest=False))
    out2 = tmp_path / "player2.html"
    info2 = build_html_player(tl, out2, embed_video="auto", video_path=out_mp4)
    assert info2["video_embedded"] is True and "data:video/mp4;base64," in out2.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- video clip / remux / frame
def test_video_clip_frames_change_over_time(tmp_path):
    clip = tmp_path / "clip.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x36:rate=10:duration=1.5",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    spec = {"meta": {"width": 64, "height": 36, "fps": 10},
            "style": {"subtitle": {"font_size": 8, "margin_v": 4, "box_pad": 0, "box_color": None},
                      "safe_zone": {"top": 0.05, "bottom": 0.12, "left": 0.05, "right": 0.05}},
            "clips": [{"id": "v", "type": "video", "source": "clip.mp4", "duration": 1.2}]}
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    from timeline_video_forge.compose import Renderer

    r = Renderer(tl)
    r.prepare()
    f0, f5 = r.render(0.0), r.render(0.5)
    assert not (f0 == f5).all()
    r.close()
    out = tmp_path / "v.mp4"
    m = render_timeline(tl, RenderOptions(out=out, storyboard=False, html=False, manifest=False))
    assert m["verified"]["nb_frames"] == 12 and m["verified"]["width"] == 64


def test_video_clip_without_ffmpeg_fails_validation(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    spec = {"meta": {"width": 64, "height": 36, "fps": 10},
            "style": {"subtitle": {"font_size": 8, "margin_v": 4}},
            "clips": [{"type": "video", "source": "clip.mp4", "duration": 1.0}]}
    tl, issues = build(spec, tmp_path)
    rep = validate_timeline_obj(tl, issues, ffmpeg_available=False)
    assert "E_VIDEO_REQUIRES_FFMPEG" in [f["code"] for f in rep.findings]


def test_remux_audio_copies_video_and_swaps_bgm(tmp_path, assets):
    spec = _asset_spec()
    p = _spec_file(tmp_path, spec)
    tl = load_timeline_strict(p)
    base = tmp_path / "base.mp4"
    render_timeline(tl, RenderOptions(out=base, storyboard=False, html=False, manifest=False))
    tl.audio.volume = 0.9
    louder = tmp_path / "louder.mp4"
    m = remux_audio(tl, base, louder)
    assert m["render"]["backend"] == "remux-audio" and m["audio"]["muxed"] is True
    pr = probe_media(louder)
    assert pr["has_audio"] is True and pr["width"] == 128 and pr["nb_frames"] == 14
    # duration mismatch is refused
    short = tiny_spec()
    short["clips"] = [{"id": "a", "type": "solid", "color": "#000", "duration": 3.0}]
    short["subtitles"] = []
    short["audio"] = {"bgm": "assets/bgm.wav"}
    tl_short, _ = build(short, tmp_path)
    with pytest.raises(RenderError, match="duration mismatch"):
        remux_audio(tl_short, base, tmp_path / "no.mp4")


def test_render_single_frame(tmp_path):
    p = _spec_file(tmp_path, tiny_spec())
    tl = load_timeline_strict(p)
    res = render_single_frame(tl, 0.5, tmp_path / "f.png")
    assert Path(res["path"]).exists() and res["width"] == 96 and res["height"] == 54
    res_jpg = render_single_frame(tl, 0.5, tmp_path / "f.jpg")
    assert res_jpg["path"].endswith(".jpg")
    res_no = render_single_frame(tl, 0.5, tmp_path / "nosub.png", subtitles=False)
    assert not (Path(res["path"]).read_bytes() == Path(res_no["path"]).read_bytes())


def test_manifest_commands_and_metadata(tmp_path, assets):
    p = _spec_file(tmp_path, _asset_spec())
    tl = load_timeline_strict(p)
    m = render_timeline(tl, RenderOptions(out=tmp_path / "m.mp4", storyboard=False, html=False))
    cmd = m["render"]["command"]
    assert cmd[0].endswith("ffmpeg") and "-nostdin" in cmd and "libx264" in cmd and "+bitexact" in cmd
    assert "pipe:0" in cmd and "rawvideo" in cmd
    assert m["audio"]["muxed"] is True and m["audio"]["bgm"].endswith("bgm.wav")
    assert m["timeline"]["spec_path"] == str(p.resolve())
    assert len(m["timeline"]["spec_sha256"]) == 64
    assert m["verified"]["size_bytes"] == Path(m["outputs"]["mp4"]).stat().st_size
