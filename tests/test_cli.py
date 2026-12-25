"""CLI surface (`forge ...` via main(argv)): exit codes, JSON output, subcommands."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from timeline_video_forge.cli import build_parser, main

from conftest import HAS_FFMPEG, tiny_spec, write_json


def _spec(tmp_path, spec=None):
    return write_json(tmp_path / "timeline.json", spec or tiny_spec())


def test_validate_ok_and_json(tmp_path, capsys):
    p = _spec(tmp_path)
    assert main(["validate", str(p)]) == 0
    out = capsys.readouterr().out
    assert "OK: 0 error(s), 0 warning(s)" in out and "Subtitle audit" in out
    assert main(["validate", str(p), "--json", "--quiet"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is True and d["summary"]["clips"] == 2 and len(d["audit"]["subtitles"]) == 1


def test_validate_gap_exit_1(tmp_path, capsys):
    spec = tiny_spec()
    spec["clips"][1]["start"] = 1.5
    p = _spec(tmp_path, spec)
    assert main(["validate", str(p)]) == 1
    out = capsys.readouterr().out
    assert "E_GAP" in out and "->" in out
    assert main(["validate", str(p), "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is False and d["errors"] >= 1


def test_validate_strict_warning_exit_1(tmp_path, capsys):
    spec = tiny_spec()
    spec["meta"]["width"] = 97
    p = _spec(tmp_path, spec)
    assert main(["validate", str(p)]) == 0
    capsys.readouterr()
    assert main(["validate", str(p), "--strict"]) == 1
    assert "W_ODD_DIMENSION" in capsys.readouterr().out


def test_validate_missing_spec(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "nope.json")]) == 1
    assert "E_SPEC_NOT_FOUND" in capsys.readouterr().out


def test_no_command_prints_help():
    assert main([]) == 2


def test_version_flag():
    with pytest.raises(SystemExit) as ei:
        main(["--version"])
    assert ei.value.code == 0


def test_new_preset_and_overwrite_guard(tmp_path, capsys):
    out = tmp_path / "starter.json"
    assert main(["new", "--preset", "shorts-vertical", "--out", str(out)]) == 0
    assert out.exists()
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["meta"]["preset"] == "shorts-vertical" and len(d["clips"]) == 3
    assert main(["new", "--preset", "shorts-vertical", "--out", str(out)]) == 2
    capsys.readouterr()
    assert main(["new", "--preset", "shorts-vertical", "--out", str(out), "--force", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["preset"] == "shorts-vertical"
    assert main(["new", "--preset", "unknown-preset", "--out", str(tmp_path / "x.json")]) == 2
    assert main(["validate", str(out), "--strict", "--quiet"]) == 0


def test_preset_list_and_show(capsys):
    assert main(["preset", "--list"]) == 0
    out = capsys.readouterr().out
    assert "drone-showreel" in out and "shorts-vertical" in out and "product-launch" in out
    assert main(["preset", "drone-showreel"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["width"] == 1920 and p["height"] == 1080
    assert main(["preset", "nope"]) == 2


def test_schema_command(tmp_path, capsys):
    assert main(["schema", "--out", str(tmp_path / "schema.json")]) == 0
    capsys.readouterr()
    schema = json.loads((tmp_path / "schema.json").read_text(encoding="utf-8"))
    assert schema["title"].startswith("timeline-video-forge")
    assert "clip" in schema["$defs"] and "transition" in schema["$defs"]
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["$schema"].startswith("https://json-schema.org/")


def test_info_json(tmp_path, capsys):
    p = _spec(tmp_path)
    assert main(["info", str(p), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["summary"]["frame_count"] == 16
    assert d["validation"]["ok"] is True and d["clips"][0]["id"] == "a"


def test_frame_command(tmp_path, capsys):
    p = _spec(tmp_path)
    out = tmp_path / "frame.png"
    assert main(["frame", str(p), "--time", "0.5", "--out", str(out)]) == 0
    assert out.exists() and Image.open(out).size == (96, 54)
    assert "wrote frame" in capsys.readouterr().out
    assert main(["frame", str(p), "--time", "0.5", "--out", str(tmp_path / "f.json"), "--json"]) == 0


def test_storyboard_and_preview_commands(tmp_path, capsys):
    p = _spec(tmp_path)
    sb = tmp_path / "sheet.png"
    html = tmp_path / "player.html"
    assert main(["storyboard", str(p), "--out", str(sb), "--html", str(html), "--thumb-width", "160", "--max-frames", "2"]) == 0
    assert sb.exists() and html.exists()
    assert "wrote storyboard" in capsys.readouterr().out
    out2 = tmp_path / "preview.html"
    assert main(["preview", str(p), "--out", str(out2), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert Path(info["path"]).exists() and info["keyframes"] >= 2


def test_diff_cli_check_and_json(tmp_path, capsys):
    a = _spec(tmp_path)
    spec = tiny_spec()
    spec["subtitles"][0]["text"] = "changed text"
    b = write_json(tmp_path / "new.json", spec)
    assert main(["diff", str(a), str(a), "--check", "--quiet"]) == 0
    assert main(["diff", str(a), str(b), "--check"]) == 1
    out = capsys.readouterr().out
    assert "Re-render 1 segment" in out and "--range 0.100-0.900" in out
    assert main(["diff", str(a), str(b), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["segments"][0]["changed_subtitles"] == [0]
    assert main(["diff", str(a), str(tmp_path / "missing.json")]) == 2


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not available")
def test_render_cli_json_and_outputs(tmp_path, capsys):
    p = _spec(tmp_path)
    out = tmp_path / "out" / "v.mp4"
    assert main(["render", str(p), "--out", str(out), "--json"]) == 0
    m = json.loads(capsys.readouterr().out)
    assert Path(m["outputs"]["mp4"]).exists() and m["verified"]["width"] == 96
    assert Path(m["outputs"]["storyboard"]).exists() and Path(m["outputs"]["html"]).exists()
    assert Path(m["outputs"]["manifest"]).exists()
    # text summary mode with --no-extras
    out2 = tmp_path / "out" / "v2.mp4"
    assert main(["render", str(p), "--out", str(out2), "--no-extras", "--no-manifest", "--quiet"]) == 0
    assert out2.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not available")
def test_render_cli_validation_error_exit_1(tmp_path, capsys):
    spec = tiny_spec()
    spec["clips"][1]["start"] = 1.5
    p = _spec(tmp_path, spec)
    assert main(["render", str(p), "--out", str(tmp_path / "x.mp4"), "--quiet"]) == 1
    err = capsys.readouterr().err
    assert "E_GAP" in err


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not available")
def test_render_cli_fallback_and_remux(tmp_path, capsys):
    p = _spec(tmp_path)
    out = tmp_path / "fb" / "v.mp4"
    assert main(["render", str(p), "--out", str(out), "--no-ffmpeg", "--json", "--no-storyboard", "--no-html"]) == 0
    m = json.loads(capsys.readouterr().out)
    assert m["render"]["backend"] == "frames-fallback" and Path(m["outputs"]["ffmpeg_script"]).exists()
    # full render then remux with the same audio
    out2 = tmp_path / "full.mp4"
    assert main(["render", str(p), "--out", str(out2), "--quiet", "--no-extras"]) == 0
    out3 = tmp_path / "remux.mp4"
    assert main(["render", str(p), "--out", str(out3), "--remux-audio", str(out2), "--json"]) == 0
    m3 = json.loads(capsys.readouterr().out)
    assert m3["render"]["backend"] == "remux-audio" and out3.exists()


def test_render_cli_range_parser_error(tmp_path, capsys):
    p = _spec(tmp_path)
    with pytest.raises(SystemExit) as ei:
        main(["render", str(p), "--range", "bad", "--out", str(tmp_path / "x.mp4")])
    assert ei.value.code == 2


def test_parser_has_expected_commands():
    parser = build_parser()
    actions = [a for a in parser._actions if getattr(a, "choices", None)]
    names = set(actions[0].choices.keys())
    assert {"validate", "render", "frame", "storyboard", "preview", "diff", "info", "preset", "new", "schema"} <= names
