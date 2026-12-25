"""Timeline spec loading: JSON and HTML data-clip parsing, auto-start chaining, schema errors."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from timeline_video_forge.presets import starter_spec
from timeline_video_forge.schema import (
    Clip, SubtitleStyle, SpecError, Timeline, load_timeline, load_timeline_strict, merge_subtitle_style,
    parse_timeline_dict, parse_timeline_html, parse_timeline_str,
)

from conftest import build, tiny_spec, write_json


def test_minimal_json_parse(tmp_path):
    tl, issues = build(tiny_spec(), tmp_path)
    assert issues == []
    assert isinstance(tl, Timeline)
    assert tl.width == 96 and tl.height == 54 and tl.fps == 8.0
    assert [c.id for c in tl.clips] == ["a", "b"]
    assert tl.clips[0].start == 0.0 and tl.clips[1].start == 1.0
    assert tl.duration == pytest.approx(2.0)
    assert tl.frame_count == 16
    assert tl.subtitles[0].text == "hi"
    assert tl.source_format == "json"


def test_auto_start_with_crossfade_and_wipe(tmp_path):
    spec = {
        "clips": [
            {"id": "a", "type": "solid", "color": "#000000", "duration": 2.0},
            {"id": "b", "type": "solid", "color": "#111111", "duration": 2.0,
             "transition_in": {"type": "crossfade", "duration": 0.5}},
            {"id": "c", "type": "solid", "color": "#222222", "duration": 1.0,
             "transition_in": {"type": "wipe", "duration": 0.25, "direction": "up"}},
            {"id": "d", "type": "solid", "color": "#333333", "duration": 1.0,
             "transition_in": {"type": "fade", "duration": 0.4}},
        ]
    }
    tl, issues = build(spec, tmp_path)
    assert issues == []
    assert [round(c.start, 4) for c in tl.clips] == [0.0, 1.5, 3.25, 4.25]
    assert tl.duration == pytest.approx(5.25)
    assert tl.clips[1].transition_in.direction == "right"  # default wipe direction
    assert tl.clips[2].transition_in.direction == "up"


def test_transition_string_and_alias():
    from timeline_video_forge.schema import parse_timeline_dict as p

    tl, issues = p({"clips": [
        {"type": "solid", "color": "#000", "duration": 1},
        {"type": "solid", "color": "#fff", "duration": 1, "transition_in": "dissolve:0.4:left:ease-out"},
    ]}, Path("."))
    assert issues == []
    tr = tl.clips[1].transition_in
    assert tr.type == "crossfade" and tr.duration == 0.4 and tr.easing == "ease-out"


def test_zero_and_negative_duration_are_issues(tmp_path):
    tl, issues = build({"clips": [{"id": "z", "type": "solid", "color": "#000", "duration": 0},
                                   {"id": "n", "type": "solid", "color": "#000", "duration": -1}]}, tmp_path)
    codes = [i["code"] for i in issues]
    assert codes.count("E_CLIP_DURATION") == 2
    assert tl is not None and all(c.duration == 0.0 for c in tl.clips)


def test_missing_duration(tmp_path):
    _, issues = build({"clips": [{"id": "x", "type": "solid", "color": "#000"}]}, tmp_path)
    assert any(i["code"] == "E_CLIP_DURATION" and "missing" in i["message"] for i in issues)


def test_unknown_clip_type(tmp_path):
    _, issues = build({"clips": [{"id": "x", "type": "hologram", "duration": 1}]}, tmp_path)
    assert any(i["code"] == "E_SCHEMA" and "unknown clip type" in i["message"] for i in issues)


def test_no_clips(tmp_path):
    tl, issues = build({"clips": []}, tmp_path)
    assert tl is not None
    assert any(i["code"] == "E_NO_CLIPS" for i in issues)


def test_duplicate_ids_renamed(tmp_path):
    tl, issues = build({"clips": [
        {"id": "dup", "type": "solid", "color": "#000", "duration": 1},
        {"id": "dup", "type": "solid", "color": "#111", "duration": 1},
    ]}, tmp_path)
    assert any(i["code"] == "E_DUPLICATE_ID" for i in issues)
    assert tl.clips[1].id != tl.clips[0].id
    assert [c.id for c in tl.clips] == ["dup", "dup-1"]


def test_negative_start(tmp_path):
    _, issues = build({"clips": [{"id": "a", "type": "solid", "color": "#000", "duration": 1, "start": -0.5}]}, tmp_path)
    assert any(i["code"] == "E_CLIP_RANGE" for i in issues)


def test_invalid_colors_and_transition(tmp_path):
    _, issues = build({"clips": [
        {"type": "solid", "color": "not-a-color", "duration": 1, "transition_in": {"type": "spin", "duration": 1}},
        {"type": "gradient", "colors": ["#fff"], "duration": 1},
    ], "style": {"safe_zone": {"top": 0.6}}}, tmp_path)
    codes = [i["code"] for i in issues]
    assert codes.count("E_TRANSITION") >= 1
    assert any("color" in i["message"] for i in issues)
    assert any("safe_zone" in i["message"] for i in issues)
    assert any("at least 2 colors" in i["message"] for i in issues)


def test_negative_ken_burns_zoom(tmp_path):
    _, issues = build({"clips": [{"type": "image", "source": "x.png", "duration": 2,
                                   "ken_burns": {"from": {"zoom": 0.8}, "to": {"zoom": 1.2}}}]}, tmp_path)
    assert any(i["code"] == "E_KEN_BURNS" for i in issues)


def test_remote_asset_rejected(tmp_path):
    tl, issues = build({"clips": [
        {"type": "image", "source": "https://example.com/a.jpg", "duration": 1},
    ]}, tmp_path)
    assert any(i["code"] == "E_REMOTE_ASSET" for i in issues)
    assert tl.clips[0].source is None


def test_top_level_endcard_shorthand(tmp_path):
    tl, issues = build({"clips": [{"id": "a", "type": "solid", "color": "#000", "duration": 2}],
                        "endcard": {"duration": 1.5, "title": "Thanks", "subtitle": "bye", "cta": "link"}}, tmp_path)
    assert issues == []
    assert [c.id for c in tl.clips] == ["a", "endcard"]
    ec = tl.clips[-1]
    assert ec.type == "endcard" and ec.start == pytest.approx(2.0) and ec.end == pytest.approx(3.5)
    assert ec.title == "Thanks" and ec.cta == "link"
    assert ec.color is not None  # preset default background


def test_gradient_stops_and_angle(tmp_path):
    tl, issues = build({"clips": [
        {"type": "gradient", "stops": [{"at": 1, "color": "#fff"}, {"at": 0, "color": "#000"}], "angle": 45, "duration": 1}]}, tmp_path)
    assert issues == []
    assert tl.clips[0].gradient_stops() == [(0.0, "#000"), (1.0, "#fff")]
    assert tl.clips[0].angle == 45.0


def test_preset_fills_defaults_and_explicit_wins():
    spec = {"meta": {"preset": "shorts-vertical", "width": 720}, "clips": [{"type": "solid", "color": "#000", "duration": 1}]}
    tl, issues = parse_timeline_dict(spec, Path("."))
    assert issues == []
    assert tl.height == 1920 and tl.width == 720  # height from preset, width explicit
    assert tl.fps == 30.0
    assert tl.style.subtitle.font_size == 66
    assert tl.style.safe_zone.bottom == pytest.approx(0.18)


def test_unknown_preset_issue(tmp_path):
    _, issues = build({"meta": {"preset": "vaporwave"}, "clips": [{"type": "solid", "color": "#000", "duration": 1}]}, tmp_path)
    assert any(i["code"] == "E_SCHEMA" and "preset" in i["message"] for i in issues)


def test_invalid_fps_and_resolution(tmp_path):
    tl, issues = build({"meta": {"fps": 0, "width": 4, "height": 9000},
                        "clips": [{"type": "solid", "color": "#000", "duration": 1}]}, tmp_path)
    msgs = " ".join(i["message"] for i in issues)
    assert "fps" in msgs and "width" in msgs and "height" in msgs


def test_load_timeline_file_errors(tmp_path):
    tl, issues = load_timeline(tmp_path / "missing.json")
    assert tl is None and issues[0]["code"] == "E_SPEC_NOT_FOUND"
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    tl, issues = load_timeline(bad)
    assert tl is None and issues[0]["code"] == "E_JSON_PARSE" and "line" in issues[0]["message"]
    empty = tmp_path / "empty.json"
    empty.write_text("   \n", encoding="utf-8")
    tl, issues = load_timeline(empty)
    assert tl is None and issues[0]["code"] == "E_SPEC_EMPTY"
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2, 3]", encoding="utf-8")
    tl, issues = load_timeline(arr)
    assert tl is None and issues[0]["code"] == "E_SCHEMA"


def test_load_timeline_strict_raises(tmp_path):
    p = write_json(tmp_path / "t.json", {"clips": [{"type": "solid", "color": "#000", "duration": 0}]})
    with pytest.raises(SpecError) as ei:
        load_timeline_strict(p)
    assert any(i["code"] == "E_CLIP_DURATION" for i in ei.value.issues)


def test_load_timeline_strict_ok(tmp_path):
    p = write_json(tmp_path / "t.json", tiny_spec())
    tl = load_timeline_strict(p)
    assert tl.source_path == p.resolve()


def test_to_dict_roundtrip(tmp_path):
    tl, _ = build(tiny_spec(), tmp_path)
    d = tl.to_dict()
    tl2, issues = parse_timeline_dict(json.loads(json.dumps(d)), tmp_path)
    assert issues == []
    assert tl2.to_dict() == d


def test_subtitle_style_aliases_merge():
    base = SubtitleStyle(font_size=40, color="#FFFFFF", box_color="#000000FF")
    out = merge_subtitle_style(base, {"size": 28, "box": {"color": "#112233CC", "pad": 5, "radius": 4}, "color": "#FF0000"})
    assert out.font_size == 28 and out.color == "#FF0000"
    assert out.box_color == "#112233CC" and out.box_pad == 5 and out.box_radius == 4


def test_subtitle_style_override_in_timeline(tmp_path):
    spec = tiny_spec()
    spec["subtitles"] = [{"start": 0.1, "end": 0.9, "text": "hi", "style": {"size": 9, "color": "#00FF00", "anchor": "top"}}]
    tl, issues = build(spec, tmp_path)
    assert issues == []
    st = tl.subtitle_style_for(tl.subtitles[0])
    assert st.font_size == 9 and st.color == "#00FF00" and st.anchor == "top"


# --------------------------------------------------------------------------- HTML markup
HTML = """
<html><body>
<div data-title="HTML demo" data-preset="shorts-vertical" data-bgm="bgm.wav" data-bgm-volume="0.7"
     data-bgm-fade-in="0.5" data-bgm-fade-out="1.0" data-subtitle-size="50" data-subtitle-margin-v="300">
  <section data-clip="gradient" data-id="open" data-colors="#111,#222" data-duration="2"
           data-title="Hello" data-title-position="top" data-title-start="0.2" data-title-end="1.8"></section>
  <section data-clip="image" data-id="shot" data-src="a.jpg" data-duration="3"
           data-transition-in="crossfade:0.5" data-ken-burns="1.0,0.5,0.5;1.2,0.4,0.4;ease-out">
    <p data-subtitle data-start="0.2" data-end="1.8">안녕하세요<br>반갑습니다</p>
    <p data-title data-start="0.5" data-end="2.5" data-position="lower-third">Scene title</p>
  </section>
  <p data-subtitle data-start="0.2" data-end="2.0" data-absolute="true">global caption</p>
  <section data-clip="endcard" data-id="end" data-duration="2" data-title="끝" data-subtitle="thanks" data-logo="logo.png"></section>
</div>
</body></html>
"""


def test_html_parse_basic(tmp_path):
    tl, issues = parse_timeline_html(HTML, tmp_path)
    assert issues == []
    assert tl.source_format == "html"
    assert tl.title == "HTML demo" and tl.preset == "shorts-vertical"
    assert tl.width == 1080 and tl.height == 1920
    assert [c.id for c in tl.clips] == ["open", "shot", "end"]
    assert [round(c.start, 3) for c in tl.clips] == [0.0, 1.5, 4.5]
    assert tl.clips[1].transition_in.type == "crossfade" and tl.clips[1].transition_in.duration == 0.5
    kb = tl.clips[1].ken_burns
    assert (kb.from_zoom, kb.to_zoom, kb.to_x, kb.to_y, kb.easing) == (1.0, 1.2, 0.4, 0.4, "ease-out")
    # titles
    assert tl.clips[0].title is None and tl.clips[0].titles[0].text == "Hello"
    assert tl.clips[0].titles[0].position == "top" and tl.clips[0].titles[0].end == 1.8
    assert tl.clips[1].titles[0].text == "Scene title" and tl.clips[1].titles[0].position == "lower-third"
    # subtitles: relative to clip start (1.5) + absolute global, sorted by start
    subs = [(round(s.start, 3), round(s.end, 3), s.text) for s in tl.subtitles]
    assert (0.2, 2.0, "global caption") in subs
    assert (1.7, 3.3, "안녕하세요\n반갑습니다") in subs
    assert [s.index for s in tl.subtitles] == list(range(len(tl.subtitles)))
    # audio
    assert tl.audio is not None and tl.audio.bgm == "bgm.wav" and tl.audio.volume == 0.7
    assert tl.audio.fade_in == 0.5 and tl.audio.fade_out == 1.0 and tl.audio.loop is True
    assert tl.audio.bgm_path == (tmp_path / "bgm.wav").resolve()
    # root style overrides
    assert tl.style.subtitle.font_size == 50 and tl.style.subtitle.margin_v == 300
    # endcard
    assert tl.clips[2].title == "끝" and tl.clips[2].subtitle == "thanks"
    assert tl.clips[2].logo_path == (tmp_path / "logo.png").resolve()


def test_html_without_clips(tmp_path):
    tl, issues = parse_timeline_html("<div data-width='320'><p data-subtitle data-start='0' data-end='1'>x</p></div>", tmp_path)
    assert tl is not None and any(i["code"] == "E_NO_CLIPS" for i in issues)


def test_html_attribute_title_not_captured_as_root_when_in_clip(tmp_path):
    # data-title on a clip must not overwrite the root title (fixed regression)
    tl, issues = parse_timeline_html(HTML, tmp_path)
    assert tl.title == "HTML demo"


def test_load_timeline_detects_html_by_extension_and_content(tmp_path):
    p = tmp_path / "spec.html"
    p.write_text(HTML, encoding="utf-8")
    tl, issues = load_timeline(p)
    assert tl is not None and tl.source_format == "html" and not issues
    p2 = tmp_path / "spec.txt"
    p2.write_text(HTML, encoding="utf-8")
    tl2, issues2 = load_timeline(p2)
    assert tl2 is not None and tl2.source_format == "html"


def test_parse_timeline_str_json_and_html(tmp_path):
    tl, issues = parse_timeline_str(json.dumps(tiny_spec()), tmp_path, "json")
    assert not issues and tl.width == 96
    tl2, issues2 = parse_timeline_str(HTML, tmp_path, "html")
    assert not issues2 and tl2.preset == "shorts-vertical"


def test_all_three_starters_parse_clean():
    from timeline_video_forge.presets import list_presets

    for p in list_presets():
        tl, issues = parse_timeline_dict(starter_spec(p), Path("."))
        assert issues == [], (p, issues)
        assert tl.preset == p and len(tl.clips) == 4 and tl.clips[-1].type == "endcard"


def test_invalid_subtitle_style_override_reports_issue(tmp_path):
    spec = tiny_spec()
    spec["subtitles"] = [
        {"start": 0.1, "end": 0.9, "text": "ok", "style": {"font_size": "big", "anchor": "sideways", "color": "nope"}},
    ]
    tl, issues = build(spec, tmp_path)
    msgs = " ".join(i["message"] for i in issues)
    assert "font_size" in msgs and "anchor" in msgs and "color" in msgs
    assert tl.subtitles[0].style == {}
