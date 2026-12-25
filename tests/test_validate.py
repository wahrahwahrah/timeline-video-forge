"""Pre-flight validator & audit: gaps, overlaps, assets, CPS, safe zone, font overflow, odd sizes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from timeline_video_forge.presets import list_presets, starter_spec
from timeline_video_forge.schema import parse_timeline_dict
from timeline_video_forge.validate import format_report_text, validate_path, validate_timeline_obj

from conftest import build, tiny_spec, write_json, write_logo, write_scene, write_tone


def _codes(rep):
    return [f["code"] for f in rep.findings]


def _validate(tmp_path, spec, **kw):
    tl, issues = parse_timeline_dict(spec, tmp_path)
    return validate_timeline_obj(tl, issues, **kw)


def test_all_presets_starters_validate_strict_clean(tmp_path):
    for p in list_presets():
        rep = _validate(tmp_path, starter_spec(p), strict=True)
        assert rep.ok, [f["message"] for f in rep.findings if f["severity"] == "error"]
        assert rep.warnings == 0, [f["message"] for f in rep.findings if f["severity"] == "warning"]
        assert rep.strict_ok and rep.exit_code() == 0


def test_clean_tiny_is_ok(tmp_path):
    rep = _validate(tmp_path, tiny_spec())
    assert rep.ok and rep.errors == 0 and rep.warnings == 0
    assert rep.summary["duration_s"] == pytest.approx(2.0)
    assert rep.summary["clips"] == 2 and rep.summary["subtitles"] == 1
    assert rep.audit["subtitles"][0]["status"] == "ok"
    assert "OK:" in format_report_text(rep)


def test_gap_between_clips_is_error(tmp_path):
    spec = {"meta": {"width": 40, "height": 40, "fps": 10}, "clips": [
        {"id": "a", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.0},
        {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "start": 1.5}]}
    rep = _validate(tmp_path, spec)
    gaps = [f for f in rep.findings if f["code"] == "E_GAP"]
    assert gaps and gaps[0]["severity"] == "error"
    assert "0.500" in gaps[0]["message"] and gaps[0]["time_range"] == [1.0, 1.5]
    assert "suggestion" in gaps[0] and "1.000" in gaps[0]["suggestion"]
    assert rep.ok is False and rep.exit_code() == 1


def test_leading_gap_is_error(tmp_path):
    spec = {"clips": [{"id": "a", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.25}]}
    rep = _validate(tmp_path, spec)
    assert any(f["code"] == "E_GAP" and f["time_range"] == [0.0, 0.25] for f in rep.findings)


def test_overlap_without_transition_is_error(tmp_path):
    spec = {"clips": [
        {"id": "a", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.0},
        {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.6}]}
    rep = _validate(tmp_path, spec)
    ov = [f for f in rep.findings if f["code"] == "E_CLIP_OVERLAP"]
    assert ov and "0.400" in ov[0]["message"] and ov[0]["clip_id"] == "b"
    assert "start 1.000" in ov[0]["suggestion"]


def test_transition_overlap_mismatch(tmp_path):
    spec = {"clips": [
        {"id": "a", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.0},
        {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "start": 0.8,
         "transition_in": {"type": "crossfade", "duration": 0.5}}]}
    rep = _validate(tmp_path, spec)
    m = [f for f in rep.findings if f["code"] == "E_TRANSITION_OVERLAP"]
    assert m and "0.5 s" in m[0]["message"] and "0.200" in m[0]["message"]


def test_transition_too_long_and_long_warning(tmp_path):
    spec = {"clips": [
        {"id": "a", "type": "solid", "color": "#000", "duration": 1.0},
        {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "transition_in": {"type": "crossfade", "duration": 1.5}}]}
    rep = _validate(tmp_path, spec)
    assert "E_TRANSITION_TOO_LONG" in _codes(rep)
    spec2 = {"clips": [
        {"id": "a", "type": "solid", "color": "#000", "duration": 1.0},
        {"id": "b", "type": "solid", "color": "#000", "duration": 1.0, "transition_in": {"type": "crossfade", "duration": 0.7}}]}
    rep2 = _validate(tmp_path, spec2)
    assert "W_TRANSITION_LONG" in _codes(rep2) and rep2.ok


def test_transition_on_first_clip_warns(tmp_path):
    spec = {"clips": [{"type": "solid", "color": "#000", "duration": 1.0,
                       "transition_in": {"type": "crossfade", "duration": 0.3}}]}
    rep = _validate(tmp_path, spec)
    assert "W_TRANSITION_ON_FIRST" in _codes(rep) and rep.errors == 0


def test_missing_assets(tmp_path):
    spec = {"clips": [
        {"id": "im", "type": "image", "source": "nope.png", "duration": 1.0},
        {"id": "ec", "type": "endcard", "duration": 1.0, "title": "T", "logo": "nope_logo.png"},
    ], "audio": {"bgm": "nope.wav"}}
    rep = _validate(tmp_path, spec)
    missing = [f for f in rep.findings if f["code"] == "E_MISSING_ASSET"]
    assert len(missing) == 3


def test_unreadable_image_asset(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not an image at all")
    spec = {"clips": [{"id": "im", "type": "image", "source": "bad.png", "duration": 1.0}]}
    rep = _validate(tmp_path, spec)
    assert any(f["code"] == "E_ASSET_UNREADABLE" and f["clip_id"] == "im" for f in rep.findings)


def test_tiny_image_warning(tmp_path):
    from PIL import Image

    Image.new("RGB", (32, 32), (10, 10, 10)).save(tmp_path / "small.png")
    spec = {"meta": {"width": 200, "height": 100, "fps": 10},
            "clips": [{"type": "image", "source": "small.png", "duration": 1.0}]}
    rep = _validate(tmp_path, spec)
    assert "W_ASSET_SMALL" in _codes(rep)


def test_video_clip_requires_ffmpeg_flag(tmp_path):
    write_scene(tmp_path / "scene.png")
    (tmp_path / "clip.mp4").write_bytes(b"fake")
    spec = {"clips": [{"type": "video", "source": "clip.mp4", "duration": 1.0}]}
    rep_no = _validate(tmp_path, spec, ffmpeg_available=False)
    rep_yes = _validate(tmp_path, spec, ffmpeg_available=True)
    assert "E_VIDEO_REQUIRES_FFMPEG" in _codes(rep_no)
    assert "E_VIDEO_REQUIRES_FFMPEG" not in _codes(rep_yes)


def test_cps_limits(tmp_path):
    base = tiny_spec()
    base["style"]["subtitle"].update({"max_cps": 17, "warn_cps": 12, "max_lines": 3})
    base["clips"][0]["duration"] = 2.0
    base["clips"][1].pop("transition_in")
    base["clips"][1]["duration"] = 2.0
    spec = dict(base)
    spec["subtitles"] = [
        {"start": 0.1, "end": 1.1, "text": "이 자막은 일 초에 삼십 글자가 넘어갑니다 정말로 너무 빠릅니다"},  # > 17 CPS -> error
        {"start": 1.2, "end": 2.0, "text": "조금 빠른 자막입니다요"},  # 10 chars / 0.8 s = 12.5 -> warn
    ]
    rep = _validate(tmp_path, spec)
    e = [f for f in rep.findings if f["code"] == "E_CPS"]
    w = [f for f in rep.findings if f["code"] == "W_CPS"]
    assert len(e) == 1 and e[0]["subtitle_index"] == 0 and e[0]["cps"] > 17
    assert "end >=" in e[0]["suggestion"]
    assert len(w) == 1 and w[0]["subtitle_index"] == 1
    aud = {a["index"]: a for a in rep.audit["subtitles"]}
    assert aud[0]["status"] == "error" and aud[1]["status"] == "warn"


def test_cps_ignores_whitespace(tmp_path):
    spec = tiny_spec()
    spec["style"]["subtitle"].update({"max_cps": 17, "warn_cps": 12, "max_lines": 3})
    # 22 visible chars + 10 spaces = 32 characters; with spaces the 1.5 s caption would read 21.3 CPS
    # (an error over max_cps 17), while the whitespace-excluded count (22 / 1.5 = 14.7) only warns.
    spec["subtitles"] = [{"start": 0.05, "end": 1.55, "text": "가나 다라 마바 사아 자차 카타 파하 가나 다라 마바 사아"}]
    rep = _validate(tmp_path, spec)
    assert not any(f["code"] == "E_CPS" for f in rep.findings)
    aud = rep.audit["subtitles"][0]
    assert aud["chars"] == 22 and aud["cps_with_spaces"] == 21.33


def test_subtitle_range_errors(tmp_path):
    spec = tiny_spec()
    spec["subtitles"] = [
        {"start": 0.1, "end": 5.0, "text": "too long"},
        {"start": 0.5, "end": 0.4, "text": "backwards"},
    ]
    rep = _validate(tmp_path, spec)
    rng = [f for f in rep.findings if f["code"] == "E_SUBTITLE_RANGE"]
    assert len(rng) == 2 and {r["subtitle_index"] for r in rng} == {0, 1}


def test_subtitle_overlap_warning(tmp_path):
    spec = tiny_spec()
    spec["subtitles"] = [{"start": 0.1, "end": 1.0, "text": "first"}, {"start": 0.8, "end": 1.5, "text": "second"}]
    spec["clips"][1]["duration"] = 1.0
    rep = _validate(tmp_path, spec)
    assert any(f["code"] == "W_SUBTITLE_OVERLAP" and "0.20" in f["message"] for f in rep.findings)


def test_subtitle_short_warning(tmp_path):
    spec = tiny_spec()
    spec["subtitles"] = [{"start": 0.1, "end": 0.5, "text": "hi"}]
    rep = _validate(tmp_path, spec)
    assert "W_SUBTITLE_SHORT" in _codes(rep)


def test_font_overflow_error(tmp_path):
    spec = tiny_spec()
    spec["style"]["subtitle"].update({"font_size": 30, "max_lines": 1, "box_color": None})
    spec["subtitles"] = [{"start": 0.1, "end": 0.9, "text": "This subtitle is way too long for one line at this size"}]
    rep = _validate(tmp_path, spec)
    of = [f for f in rep.findings if f["code"] == "E_FONT_OVERFLOW"]
    assert of and "max_lines=1" in of[0]["message"]


def test_safe_zone_error_for_subtitle(tmp_path):
    spec = tiny_spec()
    spec["style"]["subtitle"]["margin_v"] = 0
    rep = _validate(tmp_path, spec)
    sz = [f for f in rep.findings if f["code"] == "E_SAFE_ZONE"]
    assert sz and sz[0]["safe_zone_intrusion_px"]["bottom"] > 0
    assert "margin_v" in sz[0]["suggestion"]


def test_title_safe_zone_and_overflow(tmp_path):
    spec = {"meta": {"width": 160, "height": 90, "fps": 10},
            "clips": [{"type": "solid", "color": "#000", "duration": 2.0,
                       "titles": [{"text": "EDGE", "position": "custom", "x": 0.02, "y": 0.5, "size": 20},
                                  {"text": "A very long title that cannot possibly fit into three lines at this canvas width and size",
                                   "position": "center", "size": 40}]}]}
    rep = _validate(tmp_path, spec)
    assert "E_SAFE_ZONE" in _codes(rep)
    assert "E_FONT_OVERFLOW" in _codes(rep)
    aud = rep.audit["titles"]
    assert len(aud) == 2 and aud[0]["position"] == "custom"


def test_title_subtitle_overlap_warning(tmp_path):
    spec = tiny_spec()
    spec["clips"][0]["titles"] = [{"text": "WORD", "position": "bottom", "size": 20, "start": 0.0, "end": 1.0}]
    rep = _validate(tmp_path, spec)
    assert "W_TITLE_SUBTITLE_OVERLAP" in _codes(rep)


def test_odd_dimension_warning_and_padding(tmp_path):
    spec = tiny_spec()
    spec["meta"].update({"width": 121, "height": 53})
    rep = _validate(tmp_path, spec, strict=True)
    odd = [f for f in rep.findings if f["code"] == "W_ODD_DIMENSION"]
    assert odd and "122x54" in odd[0]["message"] and odd[0]["severity"] == "warning"
    assert rep.summary["output_resolution"] == [122, 54] and rep.summary["padded_for_even"] is True
    assert rep.ok is True and rep.strict_ok is False


def test_audio_warnings(tmp_path):
    write_tone(tmp_path / "bgm.wav", seconds=2.0)
    spec = tiny_spec()
    spec["audio"] = {"bgm": "bgm.wav", "fade_in": 1.5, "fade_out": 1.5, "start": 5.0}
    rep = _validate(tmp_path, spec)
    assert "W_AUDIO_FADE" in _codes(rep) and "W_AUDIO_START" in _codes(rep)


def test_audio_requires_ffmpeg_warning(tmp_path):
    write_tone(tmp_path / "bgm.wav", seconds=2.0)
    spec = tiny_spec()
    spec["audio"] = {"bgm": "bgm.wav"}
    rep = _validate(tmp_path, spec, ffmpeg_available=False)
    assert "W_AUDIO_REQUIRES_FFMPEG" in _codes(rep)
    rep2 = _validate(tmp_path, spec, ffmpeg_available=True)
    assert "W_AUDIO_REQUIRES_FFMPEG" not in _codes(rep2)


def test_missing_explicit_font_error(tmp_path):
    spec = tiny_spec()
    spec["style"] = {"font": "/no/such/font.ttf", **spec["style"]}
    rep = _validate(tmp_path, spec)
    assert "E_FONT_NOT_FOUND" in _codes(rep)
    assert rep.ok is False


def test_strict_exit_codes(tmp_path):
    rep = _validate(tmp_path, starter_spec("drone-showreel"), strict=False)
    assert rep.ok and rep.warnings == 0
    spec = tiny_spec()
    spec["meta"].update({"width": 97})
    rep_warn = _validate(tmp_path, spec, strict=True)
    assert rep_warn.errors == 0 and rep_warn.warnings >= 1
    assert rep_warn.exit_code() == 1 and rep_warn.exit_code(strict=False) == 0
    assert rep_warn.strict_ok is False


def test_validate_path_missing_spec(tmp_path):
    rep = validate_path(tmp_path / "nope.json")
    assert rep.ok is False and rep.errors == 1 and rep.findings[0]["code"] == "E_SPEC_NOT_FOUND"


def test_validate_path_json_dict(tmp_path):
    p = write_json(tmp_path / "t.json", tiny_spec())
    rep = validate_path(p)
    d = rep.to_dict()
    json.dumps(d)  # JSON serializable
    assert d["ok"] is True and d["spec"] == str(p)
    assert d["audit"]["safe_zone"]["rect"][0] < d["audit"]["safe_zone"]["rect"][2]


def test_endcard_layout_overflow_reported(tmp_path):
    spec = {"meta": {"width": 120, "height": 60, "fps": 10},
            "clips": [{"type": "endcard", "duration": 1.0,
                       "title": "A very long endcard headline that cannot fit in three lines at this tiny width and big size",
                       "title_size": 40}]}
    rep = _validate(tmp_path, spec)
    assert "E_FONT_OVERFLOW" in _codes(rep)


def test_ken_burns_unused_warning(tmp_path):
    spec = {"clips": [{"type": "solid", "color": "#000", "duration": 1.0,
                       "ken_burns": {"from": {"zoom": 1.0}, "to": {"zoom": 1.2}}}]}
    rep = _validate(tmp_path, spec)
    assert "W_KEN_BURNS_UNUSED" in _codes(rep)
