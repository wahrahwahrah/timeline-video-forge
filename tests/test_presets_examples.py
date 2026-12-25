"""Presets, repo examples and the JSON Schema stay consistent and strictly valid."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from timeline_video_forge.presets import PRESETS, get_preset, list_presets, starter_spec
from timeline_video_forge.validate import validate_path

ROOT = Path(__file__).resolve().parents[1]


def test_three_presets_with_expected_geometry():
    assert list_presets() == ["drone-showreel", "shorts-vertical", "product-launch"]
    d, s, p = get_preset("drone-showreel"), get_preset("shorts-vertical"), get_preset("product-launch")
    assert (d["width"], d["height"], d["aspect"]) == (1920, 1080, "16:9")
    assert (s["width"], s["height"], s["aspect"]) == (1080, 1920, "9:16")
    assert (p["width"], p["height"], p["aspect"]) == (1080, 1080, "1:1")
    for name in list_presets():
        pr = PRESETS[name]
        assert "transition" in pr and "ken_burns" in pr and "safe_zone" in pr and "subtitle" in pr


def test_preset_safe_zone_matches_subtitle_margin():
    """The preset caption box must sit inside its own safe zone at default settings."""
    for name in list_presets():
        pr = PRESETS[name]
        px_bottom = pr["safe_zone"]["bottom"] * pr["height"]
        assert pr["subtitle"]["margin_v"] >= px_bottom, name
        assert pr["subtitle"]["warn_cps"] <= pr["subtitle"]["max_cps"]


def test_starters_strict_validate():
    for name in list_presets():
        spec = starter_spec(name)
        assert spec["meta"]["preset"] == name
        assert spec["clips"][0]["transition_in"]["type"] == "fade"
        assert spec["endcard"]["title"]
        p = ROOT / "examples" / f"_starter_{name}.json"
        p.write_text(json.dumps(spec), encoding="utf-8")
        try:
            rep = validate_path(p, strict=True)
            assert rep.ok and rep.strict_ok, [f["message"] for f in rep.findings]
        finally:
            p.unlink()


@pytest.mark.parametrize("name", ["demo_showreel.json", "demo_shorts.json", "demo_product.json", "demo_html.html"])
def test_demo_examples_strict_validate(name):
    p = ROOT / "examples" / name
    assert p.exists(), f"run python examples/make_sample.py to regenerate {name}"
    rep = validate_path(p, strict=True)
    assert rep.ok and rep.strict_ok, [f"{f['code']}: {f['message']}" for f in rep.findings if f["severity"] in ("error", "warning")]
    assert rep.summary["has_audio"] is True


def test_demo_examples_have_three_canvas_shapes():
    shapes = {}
    for name in ("demo_showreel.json", "demo_shorts.json", "demo_product.json"):
        rep = validate_path(ROOT / "examples" / name)
        shapes[name] = tuple(rep.summary["resolution"])
    assert shapes["demo_showreel.json"] == (1920, 1080)
    assert shapes["demo_shorts.json"] == (1080, 1920)
    assert shapes["demo_product.json"] == (1080, 1080)


def test_schema_copies_match_and_are_valid_json():
    pkg = ROOT / "src" / "timeline_video_forge" / "timeline.schema.json"
    repo = ROOT / "schema" / "timeline.schema.json"
    assert pkg.read_text(encoding="utf-8") == repo.read_text(encoding="utf-8")
    s = json.loads(repo.read_text(encoding="utf-8"))
    assert s["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert s["properties"]["clips"]["type"] == "array"
    assert s["$defs"]["clip"]["properties"]["type"]["enum"] == ["image", "solid", "gradient", "video", "endcard"]
    # every clip type in the code is described in the schema
    from timeline_video_forge.schema import SCENE_TYPES

    assert tuple(s["$defs"]["clip"]["properties"]["type"]["enum"]) == SCENE_TYPES
