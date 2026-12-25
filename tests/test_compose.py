"""Frame composition: solid/gradient/endcard, Ken Burns, fades, crossfade, wipe, titles, subtitles, padding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from timeline_video_forge.compose import (
    Renderer, blend_frames, cps_for_text, gradient_array, layout_subtitle, layout_title, pad_to_even_frame,
    wipe_mask,
)
from timeline_video_forge.schema import parse_timeline_dict

from conftest import build, tiny_spec, write_logo, write_scene

SMALL_STYLE = {
    "safe_zone": {"top": 0.05, "bottom": 0.05, "left": 0.05, "right": 0.05},
    "subtitle": {"font_size": 10, "margin_v": 6, "box_pad": 2, "box_radius": 2, "box_color": None,
                 "max_cps": 60, "warn_cps": 50, "max_lines": 3},
}


def _tl(spec, tmp_path):
    import copy

    spec = copy.deepcopy(spec)
    style = spec.setdefault("style", {})
    for k, v in SMALL_STYLE["safe_zone"].items():
        style.setdefault("safe_zone", {}).setdefault(k, v)
    for k, v in SMALL_STYLE["subtitle"].items():
        style.setdefault("subtitle", {}).setdefault(k, v)
    spec["meta"] = {"width": spec.get("meta", {}).get("width", 200), "height": spec.get("meta", {}).get("height", 120),
                    "fps": spec.get("meta", {}).get("fps", 10), **spec.get("meta", {})}
    tl, issues = parse_timeline_dict(spec, tmp_path)
    assert issues == [], issues
    return tl


def test_solid_frame_is_exact_color(tmp_path):
    tl = _tl({"meta": {"width": 80, "height": 40, "fps": 10},
              "clips": [{"type": "solid", "color": "#C80000", "duration": 1.0}]}, tmp_path)
    r = Renderer(tl)
    arr = r.render(0.5)
    assert arr.shape == (40, 80, 3) and arr.dtype == np.uint8
    assert (arr == np.array([200, 0, 0], dtype=np.uint8)).all()
    r.close()


def test_gradient_horizontal_and_vertical():
    g = gradient_array(100, 10, [(0.0, "#000000"), (1.0, "#FFFFFF")], 90.0)
    assert g[5, 0, 0] < 6 and g[5, 99, 0] > 249
    assert abs(int(g[5, 50, 0]) - 128) <= 3
    gv = gradient_array(10, 100, [(0.0, "#000000"), (1.0, "#FFFFFF")], 180.0)
    assert gv[0, 5, 0] < 6 and gv[99, 5, 0] > 249
    # CSS convention: 0 deg = to top -> bottom black to top white
    g0 = gradient_array(10, 100, [(0.0, "#000000"), (1.0, "#FFFFFF")], 0.0)
    assert g0[0, 5, 0] > 249 and g0[99, 5, 0] < 6


def test_gradient_multi_stop():
    g = gradient_array(100, 4, [(0.0, "#FF0000"), (0.5, "#00FF00"), (1.0, "#0000FF")], 90.0)
    assert g[0, 0, 0] > 240 and g[0, 0, 1] < 10
    assert g[0, 50, 1] > 240 and g[0, 50, 0] < 12          # the 0.5 stop is pure green
    assert abs(int(g[0, 25, 0]) - 127) < 8 and abs(int(g[0, 25, 1]) - 127) < 8  # halfway red -> green
    assert g[0, 99, 2] > 240


def test_ken_burns_zoom_crops_left_or_right(tmp_path):
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    img.paste(Image.new("RGB", (50, 100), (255, 255, 255)), (50, 0))
    img.save(tmp_path / "split.png")

    def spec(x):
        return {"meta": {"width": 100, "height": 100, "fps": 10},
                "clips": [{"type": "image", "source": "split.png", "duration": 1.0,
                           "ken_burns": {"from": {"zoom": 2.0, "x": x, "y": 0.5}, "to": {"zoom": 2.0, "x": x, "y": 0.5}}}]}

    left = Renderer(_tl(spec(0.25), tmp_path)).render(0.5)
    right = Renderer(_tl(spec(0.75), tmp_path)).render(0.5)
    assert left.mean() < 3      # viewport 0..50 px of the source: all black
    assert right.mean() > 252   # viewport 50..100 px: all white


def test_ken_burns_animates_over_time(tmp_path):
    write_scene(tmp_path / "scene.png", 240, 160)
    spec = {"meta": {"width": 120, "height": 80, "fps": 10},
            "clips": [{"type": "image", "source": "scene.png", "duration": 2.0,
                       "ken_burns": {"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.6, "x": 0.3, "y": 0.4},
                                     "easing": "linear"}}]}
    tl = _tl(spec, tmp_path)
    r = Renderer(tl)
    f0, mid, f1 = r.render(0.0), r.render(1.0), r.render(1.99)
    assert not np.array_equal(f0, mid) and not np.array_equal(mid, f1)
    r.close()


def test_fade_transition_blends_from_background(tmp_path):
    spec = {"meta": {"width": 20, "height": 20, "fps": 10, "background": "#000000"},
            "clips": [{"type": "solid", "color": "#C80000", "duration": 1.0,
                       "transition_in": {"type": "fade", "duration": 0.4}}]}
    r = Renderer(_tl(spec, tmp_path))
    assert int(r.render(0.0).max()) == 0  # fully background at t=0
    mid = r.render(0.2)
    assert 80 < int(mid[..., 0].mean()) < 130  # smoothstep(0.5) = 0.5 -> ~100
    assert int(r.render(0.5)[..., 0].mean()) == 200
    r.close()


def test_crossfade_blends_previous_and_current(tmp_path):
    spec = {"meta": {"width": 20, "height": 20, "fps": 10},
            "clips": [{"id": "a", "type": "solid", "color": "#FF0000", "duration": 1.0},
                      {"id": "b", "type": "solid", "color": "#0000FF", "duration": 1.0,
                       "transition_in": {"type": "crossfade", "duration": 0.4}}]}
    tl = _tl(spec, tmp_path)
    assert tl.clips[1].start == pytest.approx(0.6)
    r = Renderer(tl)
    before = r.render(0.5)
    assert before[0, 0, 0] == 255 and before[0, 0, 2] == 0
    mid = r.render(0.8)  # 50 % through the crossfade
    px = mid[0, 0].astype(int)
    assert abs(px[0] - 128) <= 2 and abs(px[2] - 128) <= 2 and px[1] == 0
    after = r.render(1.2)
    assert after[0, 0, 0] == 0 and after[0, 0, 2] == 255
    r.close()


def test_wipe_reveal_direction(tmp_path):
    def spec(direction):
        return {"meta": {"width": 100, "height": 20, "fps": 10},
                "clips": [{"id": "a", "type": "solid", "color": "#FF0000", "duration": 1.0},
                          {"id": "b", "type": "solid", "color": "#0000FF", "duration": 1.0,
                           "transition_in": {"type": "wipe", "duration": 0.4, "direction": direction, "easing": "linear"}}]}

    r = Renderer(_tl(spec("right"), tmp_path))
    mid = r.render(0.8)  # 50 % of the wipe: edge travelled right half way
    assert mid[0, 5, 2] == 255 and mid[0, 5, 0] == 0      # left side already shows the new clip (blue)
    assert mid[0, 95, 0] == 255 and mid[0, 95, 2] == 0    # right side still the old clip (red)
    r.close()
    r = Renderer(_tl(spec("left"), tmp_path))
    mid = r.render(0.8)
    assert mid[0, 5, 0] == 255 and mid[0, 95, 2] == 255
    r.close()


def test_wipe_mask_up_down():
    m = wipe_mask(10, 20, 0.5, "down")
    assert m[0, 5] == 1.0 and m[19, 5] == 0.0 or m[19, 5] < 0.2
    m_up = wipe_mask(10, 20, 0.5, "up")
    assert m_up[19, 5] > m[19, 5]  # 'up' travels from the bottom edge upward


def test_blend_frames_endpoints():
    a = np.full((2, 2, 3), 10, dtype=np.uint8)
    b = np.full((2, 2, 3), 250, dtype=np.uint8)
    assert np.array_equal(blend_frames(a, b, 0.0), a)
    assert np.array_equal(blend_frames(a, b, 1.0), b)
    assert int(blend_frames(a, b, 0.5)[0, 0, 0]) == 130


def test_pad_to_even_frame():
    arr = np.full((91, 161, 3), 200, dtype=np.uint8)
    out = pad_to_even_frame(arr, (1, 2, 3))
    assert out.shape == (92, 162, 3)
    assert (out[:91, :161] == 200).all()
    assert (out[91, :] == np.array([1, 2, 3])).all() and (out[:, 161] == np.array([1, 2, 3])).all()
    same = pad_to_even_frame(np.zeros((10, 10, 3), dtype=np.uint8))
    assert same.shape == (10, 10, 3)


def test_title_overlay_and_fade(tmp_path):
    spec = {"meta": {"width": 200, "height": 100, "fps": 10},
            "style": {"safe_zone": {"top": 0.05, "bottom": 0.05, "left": 0.05, "right": 0.05}},
            "clips": [{"type": "solid", "color": "#000000", "duration": 2.0,
                       "titles": [{"text": "TITLE", "position": "center", "size": 30,
                                   "start": 0.5, "end": 1.5, "fade_in": 0.4, "fade_out": 0.4}]}]}
    r = Renderer(_tl(spec, tmp_path))
    before = r.render(0.2)
    assert int(before.max()) == 0
    fading = r.render(0.6)   # 0.1 s into a 0.4 s fade -> alpha 0.25
    full = r.render(1.0)
    assert full.max() > 200
    assert 30 < int(fading.max()) < int(full.max())
    after = r.render(1.8)
    assert int(after.max()) == 0
    r.close()


def test_title_subtext_uses_accent_color(tmp_path):
    spec = {"meta": {"width": 220, "height": 100, "fps": 10},
            "style": {"accent_color": "#00FF00"},
            "clips": [{"type": "solid", "color": "#000000", "duration": 1.0,
                       "titles": [{"text": "MAIN", "subtext": "sub line", "position": "center", "size": 24}]}]}
    arr = Renderer(_tl(spec, tmp_path)).render(0.5)
    assert arr[..., 1].max() > 200   # green accent present
    assert arr[..., 0].max() > 200   # white main title present


def test_subtitle_is_drawn_only_while_active(tmp_path):
    tl = _tl(tiny_spec(), tmp_path)
    r = Renderer(tl)
    with_sub = r.render(0.5, subtitles=True)
    without = r.render(0.5, subtitles=False)
    assert not np.array_equal(with_sub, without)
    diff = np.abs(with_sub.astype(int) - without.astype(int)).sum(axis=2) > 0
    ys = np.where(diff.any(axis=1))[0]
    assert ys.min() > tl.height * 0.4  # caption box sits in the lower part
    assert np.array_equal(r.render(1.5, subtitles=True), r.render(1.5, subtitles=False))  # after end=0.9
    r.close()


def test_subtitle_layout_shrinks_and_reports_overflow(tmp_path):
    spec = {"meta": {"width": 200, "height": 100, "fps": 10},
            "style": {"safe_zone": {"top": 0.05, "bottom": 0.10, "left": 0.05, "right": 0.05},
                      "subtitle": {"font_size": 30, "max_lines": 1, "box_color": None, "margin_v": 12, "max_cps": 50}},
            "clips": [{"type": "solid", "color": "#000", "duration": 2.0}],
            "subtitles": [{"start": 0, "end": 2, "text": "This caption is far too long for a single line at thirty pixels."}]}
    tl = _tl(spec, tmp_path)
    lay = layout_subtitle(tl, tl.subtitles[0])
    assert lay.shrunk is True and lay.font_size < 30
    assert lay.overflow is True and lay.overflow_lines >= 1
    assert len(lay.lines) > 1


def test_subtitle_layout_fits_normal_text(tmp_path):
    spec = tiny_spec()
    tl = _tl(spec, tmp_path)
    lay = layout_subtitle(tl, tl.subtitles[0])
    assert lay.overflow is False and lay.width_overflow is False and lay.shrunk is False
    assert lay.safe_intrusion_px == {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}


def test_subtitle_safe_zone_intrusion_detected(tmp_path):
    spec = tiny_spec()
    spec["style"]["subtitle"]["margin_v"] = 1
    tl = _tl(spec, tmp_path)
    lay = layout_subtitle(tl, tl.subtitles[0])
    assert lay.safe_intrusion_px["bottom"] > 0


def test_subtitle_anchor_top_and_center(tmp_path):
    for anchor in ("top", "center"):
        spec = tiny_spec()
        spec["style"]["subtitle"]["anchor"] = anchor
        spec["style"]["subtitle"]["margin_v"] = 4
        tl = _tl(spec, tmp_path)
        lay = layout_subtitle(tl, tl.subtitles[0])
        if anchor == "top":
            assert lay.box[1] == pytest.approx(4.0)
        else:
            assert (lay.box[1] + lay.box[3]) / 2 == pytest.approx(tl.height / 2, abs=1.0)


def test_title_layout_custom_position_intrusion(tmp_path):
    spec = {"meta": {"width": 200, "height": 100, "fps": 10},
            "clips": [{"type": "solid", "color": "#000", "duration": 1.0,
                       "titles": [{"text": "EDGE", "position": "custom", "x": 0.03, "y": 0.5, "size": 25}]}]}
    tl = _tl(spec, tmp_path)
    lay = layout_title(tl, tl.clips[0], tl.clips[0].titles[0], 0)
    assert lay.safe_intrusion_px["left"] > 0


def test_endcard_renders_title_logo_and_background(tmp_path):
    write_logo(tmp_path / "logo.png")
    spec = {"meta": {"width": 240, "height": 140, "fps": 10},
            "clips": [{"type": "endcard", "duration": 1.0, "title": "THANKS", "subtitle": "bye", "cta": "link",
                       "logo": "logo.png", "color": "#0B1220"}]}
    tl = _tl(spec, tmp_path)
    r = Renderer(tl)
    arr = r.render(0.5)
    assert tuple(arr[0, 0]) == (11, 18, 32)  # background color
    bright = (arr.astype(int).sum(axis=2) > 450).sum()
    assert bright > 40  # title/subtitle pixels
    assert (arr[..., 2].astype(int) - arr[..., 0].astype(int) > 80).sum() > 20  # accent cta / logo
    elay = r.endcard_layout(tl.clips[0])
    assert elay.overflow is False and elay.logo_box is not None
    r.close()


def test_endcard_gradient_background(tmp_path):
    spec = {"meta": {"width": 120, "height": 60, "fps": 10},
            "clips": [{"type": "endcard", "duration": 1.0, "title": "T", "background_colors": ["#000000", "#FFFFFF"],
                       "background_angle": 90}]}
    arr = Renderer(_tl(spec, tmp_path)).render(0.5)
    assert arr[10, 1, 0] < 25 and arr[10, 118, 0] > 225


def test_render_image_pads_odd_timeline(tmp_path):
    spec = {"meta": {"width": 97, "height": 55, "fps": 10},
            "clips": [{"type": "solid", "color": "#102030", "duration": 0.5}]}
    tl = _tl(spec, tmp_path)
    img = Renderer(tl).render_image(0.1)
    assert img.size == (98, 56)
    assert img.getpixel((96, 54)) == (0x10, 0x20, 0x30) or img.getpixel((96, 54)) == (16, 32, 48)


def test_inactive_gap_renders_background(tmp_path):
    spec = {"meta": {"width": 20, "height": 20, "fps": 10, "background": "#010203"},
            "clips": [{"type": "solid", "color": "#FFFFFF", "duration": 0.5, "start": 0.0},
                      {"type": "solid", "color": "#FFFFFF", "duration": 0.5, "start": 1.0}]}
    arr = Renderer(_tl(spec, tmp_path)).render(0.75)
    assert tuple(arr[0, 0]) == (1, 2, 3)


def test_cps_helper_zero_duration():
    c = cps_for_text("abc", 0.0)
    assert c["cps"] > 0 and c["chars"] == 3
