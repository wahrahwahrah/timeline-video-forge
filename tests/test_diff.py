"""forge diff: changed ranges, partial re-render hints, asset hashing, audio-only remux hints."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from timeline_video_forge.diff import clip_visual_fingerprint, diff_timelines, format_diff_text

from conftest import write_json, write_scene, write_tone


def base_spec() -> dict:
    return {
        "version": 1,
        "meta": {"title": "diff base", "width": 96, "height": 54, "fps": 8},
        "style": {"safe_zone": {"top": 0.05, "bottom": 0.12, "left": 0.05, "right": 0.05},
                  "subtitle": {"font_size": 12, "margin_v": 8, "box_pad": 3, "box_radius": 2, "max_cps": 30, "warn_cps": 25}},
        "clips": [
            {"id": "a", "type": "image", "source": "assets/scene.png", "duration": 2.0,
             "ken_burns": {"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.2, "x": 0.5, "y": 0.5}}},
            {"id": "b", "type": "gradient", "colors": ["#000000", "#FFFFFF"], "duration": 2.0,
             "transition_in": {"type": "crossfade", "duration": 0.4}},
            {"id": "c", "type": "solid", "color": "#111111", "duration": 2.0,
             "transition_in": {"type": "fade", "duration": 0.2}},
        ],
        "subtitles": [
            {"start": 0.2, "end": 1.8, "text": "first"},
            {"start": 2.2, "end": 3.8, "text": "second"},
            {"start": 4.4, "end": 5.6, "text": "third"},
        ],
        "audio": {"bgm": "assets/bgm.wav", "volume": 0.5},
    }


@pytest.fixture
def base(tmp_path):
    (tmp_path / "assets").mkdir()
    write_scene(tmp_path / "assets" / "scene.png", 120, 80)
    write_tone(tmp_path / "assets" / "bgm.wav", 3.0)
    old = write_json(tmp_path / "old.json", base_spec())
    return tmp_path, old


def _diff(tmp_path, old, new_spec, old_manifest=None):
    new = write_json(tmp_path / "new.json", new_spec)
    return diff_timelines(old, new, old_manifest=old_manifest)


def test_identical(tmp_path, base):
    _, old = base
    d = _diff(tmp_path, old, base_spec())
    assert d["ok"] is True and d["identical"] is True
    assert d["re_render_needed"] is False and d["segments"] == []
    assert d["changes"]["clips"] == {"added": [], "removed": [], "changed": [], "timing": []}
    assert d["changes"]["audio"]["changed"] is False
    assert "No changes" in format_diff_text(d)
    assert d["commands"]["full"].startswith("forge render ")


def test_subtitle_text_change_gives_exact_range(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["subtitles"][1]["text"] = "second edited"
    d = _diff(tmp_path, old, spec)
    assert d["re_render_needed"] is True and d["full_render_required"] is False
    assert len(d["segments"]) == 1
    s = d["segments"][0]
    assert (s["start"], s["end"]) == (2.2, 3.8)
    assert s["changed_subtitles"] == [1] and s["changed_clips"] == []
    assert "--range 2.200-3.800" in s["commands"][0] and "new.json" in s["commands"][0]
    assert d["commands"]["segments"] == [s["commands"][0]]
    assert d["total_changed_s"] == pytest.approx(1.6)
    assert d["unchanged_s"] == pytest.approx(5.6 - 1.6)
    assert d["changes"]["subtitles"]["changed"][0]["fields"] == ["text"]


def test_clip_field_change_range_padded_for_next_transition(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["clips"][1]["colors"] = ["#000000", "#00FF00"]
    d = _diff(tmp_path, old, spec)
    assert len(d["segments"]) == 1
    s = d["segments"][0]
    assert (s["start"], s["end"]) == (1.6, 3.6)  # b starts 1.6 (crossfade) and ends 3.6
    assert s["changed_clips"] == ["b"]
    ch = d["changes"]["clips"]["changed"][0]
    assert ch["id"] == "b" and ch["fields"] == ["colors"]
    # a change to clip a extends to the end of b's crossfade window (2.0)
    spec2 = base_spec()
    spec2["clips"][0]["ken_burns"]["to"]["zoom"] = 1.5
    d2 = _diff(tmp_path, old, spec2)
    assert (d2["segments"][0]["start"], d2["segments"][0]["end"]) == (0.0, 2.0)


def test_asset_content_change_is_detected_with_old_manifest(tmp_path, base):
    tmp_path, old = base
    spec = base_spec()
    d_same = _diff(tmp_path, old, spec)
    assert d_same["identical"] is True and d_same["asset_change_detection"] == "current-files"
    # a manifest from the previous render records the old asset hashes
    from timeline_video_forge.util import sha256_file

    manifest = write_json(tmp_path / "old.manifest.json", {"assets": [
        {"kind": "source", "path": str((tmp_path / "assets" / "scene.png").resolve()),
         "sha256": sha256_file(tmp_path / "assets" / "scene.png")},
        {"kind": "bgm", "path": str((tmp_path / "assets" / "bgm.wav").resolve()),
         "sha256": sha256_file(tmp_path / "assets" / "bgm.wav")},
    ]})
    # overwrite the asset pixels without touching the spec
    from PIL import Image

    Image.new("RGB", (120, 80), (10, 200, 30)).save(tmp_path / "assets" / "scene.png")
    d = _diff(tmp_path, old, spec, old_manifest=manifest)
    assert d["asset_change_detection"] == "old-manifest"
    assert d["identical"] is False
    ch = d["changes"]["clips"]["changed"]
    assert len(ch) == 1 and ch[0]["id"] == "a" and "asset_sha256" in ch[0]["fields"]
    assert "asset content changed" in ch[0]["reasons"][0]
    assert d["segments"][0]["start"] == 0.0
    # changing the referenced file path is detected even without a manifest
    spec2 = base_spec()
    write_scene(tmp_path / "assets" / "scene2.png", 120, 80)
    spec2["clips"][0]["source"] = "assets/scene2.png"
    d2 = _diff(tmp_path, old, spec2)
    assert d2["changes"]["clips"]["changed"][0]["id"] == "a"


def test_added_clip(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["clips"].append({"id": "d", "type": "solid", "color": "#222222", "duration": 1.0})
    d = _diff(tmp_path, old, spec)
    assert d["changes"]["clips"]["added"] == [{"id": "d", "type": "solid", "start": 5.6, "end": 6.6}]
    assert d["segments"][0]["start"] == 5.6 and d["segments"][0]["end"] == 6.6
    assert d["new"]["duration_s"] == pytest.approx(6.6)


def test_removed_clip_shifts_and_merges(tmp_path, base):
    _, old = base
    spec = base_spec()
    del spec["clips"][1]  # remove b -> c now starts at 2.0
    d = _diff(tmp_path, old, spec)
    assert d["changes"]["clips"]["removed"][0]["id"] == "b"
    assert d["changes"]["clips"]["timing"][0]["id"] == "c"
    assert len(d["segments"]) == 1
    assert d["segments"][0]["start"] == pytest.approx(1.6) and d["segments"][0]["end"] == pytest.approx(4.0)


def test_timing_change_only(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["clips"][2]["start"] = 4.0  # c moved later (gap before it -> unchanged geometry? c 4.0-6.0)
    d = _diff(tmp_path, old, spec)
    t = d["changes"]["clips"]["timing"]
    assert t and t[0]["id"] == "c" and t[0]["new_start"] == 4.0
    assert d["segments"] and d["segments"][0]["changed_clips"] == ["c"]


def test_meta_style_change_requires_full_render(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["meta"]["fps"] = 12
    d = _diff(tmp_path, old, spec)
    assert d["full_render_required"] is True and d["re_render_needed"] is True
    assert d["segments"][0]["start"] == 0.0 and d["segments"][0]["end"] == pytest.approx(5.6)
    assert d["segments"][0]["commands"] == [d["commands"]["full"]]
    assert any("fps" in r for r in d["full_render_reasons"])
    # style change also forces a full render
    spec2 = base_spec()
    spec2["style"]["subtitle"]["color"] = "#FF0000"
    d2 = _diff(tmp_path, old, spec2)
    assert d2["full_render_required"] is True
    assert any("subtitle" in r for r in d2["full_render_reasons"])
    spec3 = base_spec()
    spec3["style"]["accent_color"] = "#00FF00"
    assert _diff(tmp_path, old, spec3)["full_render_required"] is True


def test_title_is_metadata_only(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["meta"]["title"] = "new title"
    d = _diff(tmp_path, old, spec)
    assert d["identical"] is False and d["re_render_needed"] is False and d["segments"] == []
    m = d["changes"]["meta"][0]
    assert m["field"] == "title" and m["requires_full_render"] is False
    assert "metadata" in format_diff_text(d).lower()


def test_audio_only_change_suggests_remux(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["audio"]["volume"] = 0.8
    d = _diff(tmp_path, old, spec)
    assert d["audio_only_change"] is True and d["re_render_needed"] is False and d["segments"] == []
    assert d["changes"]["audio"] == {"changed": True, "fields": ["volume"]}
    assert "--remux-audio PREVIOUS.mp4" in d["commands"]["remux_audio"]
    assert "--range" not in d["commands"]["remux_audio"]
    txt = format_diff_text(d)
    assert "Audio-only change" in txt and "--remux-audio" in txt


def test_audio_file_content_change(tmp_path, base):
    tmp_path, old = base
    from timeline_video_forge.util import sha256_file

    manifest = write_json(tmp_path / "old.manifest.json", {"assets": [
        {"kind": "bgm", "path": str((tmp_path / "assets" / "bgm.wav").resolve()),
         "sha256": sha256_file(tmp_path / "assets" / "bgm.wav")},
    ]})
    write_tone(tmp_path / "assets" / "bgm.wav", 3.0, freq=440.0)
    d = _diff(tmp_path, old, base_spec(), old_manifest=manifest)
    assert d["changes"]["audio"]["changed"] is True
    assert "bgm_file_sha256" in d["changes"]["audio"]["fields"]
    assert d["audio_only_change"] is True


def test_two_far_changes_give_two_segments(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["subtitles"][0]["text"] = "first edited"      # 0.2-1.8
    spec["clips"][2]["color"] = "#222222"              # 3.6-5.6
    d = _diff(tmp_path, old, spec)
    assert len(d["segments"]) == 2
    assert (d["segments"][0]["start"], d["segments"][0]["end"]) == (0.2, 1.8)
    assert (d["segments"][1]["start"], d["segments"][1]["end"]) == (3.6, 5.6)
    assert d["total_changed_s"] == pytest.approx(1.6 + 2.0)
    assert d["commands"]["segments"][0].count("seg_01.mp4") == 1
    assert d["commands"]["segments"][1].count("seg_02.mp4") == 1


def test_adjacent_changes_merge_into_one_segment(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["subtitles"][0]["text"] = "first edited"      # 0.2-1.8
    spec["clips"][0]["ken_burns"]["to"]["zoom"] = 1.4  # 0.0-2.0
    d = _diff(tmp_path, old, spec)
    assert len(d["segments"]) == 1
    assert (d["segments"][0]["start"], d["segments"][0]["end"]) == (0.0, 2.0)
    assert sorted(d["segments"][0]["changed_clips"]) == ["a"] and d["segments"][0]["changed_subtitles"] == [0]


def test_subtitle_added_and_removed(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["subtitles"].append({"start": 4.0, "end": 5.0, "text": "fourth"})
    d = _diff(tmp_path, old, spec)
    assert d["changes"]["subtitles"]["added"][0]["index"] == 3
    assert (d["segments"][0]["start"], d["segments"][0]["end"]) == (4.0, 5.0)
    spec2 = base_spec()
    del spec2["subtitles"][2]
    d2 = _diff(tmp_path, old, spec2)
    assert d2["changes"]["subtitles"]["removed"][0]["index"] == 2
    assert (d2["segments"][0]["start"], d2["segments"][0]["end"]) == (4.4, 5.6)


def test_invalid_spec_reports_error(tmp_path, base):
    _, old = base
    bad = write_json(tmp_path / "bad.json", {"clips": [{"type": "solid", "color": "#000", "duration": 0}]})
    d = diff_timelines(old, bad)
    assert d["ok"] is False and d["error"]["which"] == "new"
    assert "DIFF FAILED" in format_diff_text(d)


def test_clip_visual_fingerprint_ignores_position(tmp_path, base):
    from timeline_video_forge.schema import load_timeline

    _, old = base
    tl, _ = load_timeline(old)
    c = tl.clips[0]
    moved = copy.deepcopy(c)
    moved.start += 3.0
    assert clip_visual_fingerprint(c) == clip_visual_fingerprint(moved)
    changed = copy.deepcopy(c)
    changed.ken_burns.to_zoom = 2.0
    assert clip_visual_fingerprint(c) != clip_visual_fingerprint(changed)


def test_diff_json_serialisable(tmp_path, base):
    _, old = base
    spec = base_spec()
    spec["subtitles"][1]["text"] = "x"
    d = _diff(tmp_path, old, spec)
    json.dumps(d)
