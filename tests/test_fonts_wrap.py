"""Font discovery, text measurement, Korean/English wrapping and CPS counting."""
from __future__ import annotations

import pytest

from timeline_video_forge import fonts
from timeline_video_forge.compose import cps_for_text
from timeline_video_forge.fonts import (
    contains_cjk, discover_font, load_font, system_font_report, text_width, tokenize, wrap_text,
)

from conftest import CJK_FONT

CLOSING = set(".,!?;:)]}」』】〉》”’、。！？…%")


def test_discover_font_returns_consistent_info():
    res = discover_font(None, "bold")
    rep = system_font_report()
    assert res.path == rep["path"]
    assert res.source in ("bundled", "system", "default", "env")
    assert isinstance(res.has_cjk, bool)
    f = load_font(24)
    assert f is not None


def test_explicit_missing_font_reports_missing():
    res = discover_font("/definitely/not/a/font.ttf", "bold")
    assert res.source == "missing" and res.path is None
    # unknown family names do not raise
    load_font(20, "bold", "NoSuchFontFamilyXYZ")


def test_explicit_real_font(tmp_path):
    res0 = discover_font(None, "bold")
    if not res0.path:
        pytest.skip("no system font file available")
    res = discover_font(res0.path, "bold")
    assert res.source == "explicit" and res.path == res0.path


@pytest.mark.skipif(not CJK_FONT, reason="no Korean-capable font on this machine")
def test_korean_font_has_real_hangul_glyphs():
    res = discover_font(None, "bold")
    assert res.has_cjk is True
    assert contains_cjk("안녕하세요")


def test_text_width_scales_with_size():
    f1, f2 = load_font(20), load_font(40)
    w1, w2 = text_width(f1, "Hello"), text_width(f2, "Hello")
    assert w2 > w1 * 1.5
    assert text_width(f1, "") == 0.0


def test_tokenize_kinsoku():
    units = tokenize("안녕, 세상! (ok)")
    joined = "".join(units)
    assert ", " not in "".join(units).replace(" ", "")  # no lone closing punctuation unit
    assert all(u[0] not in CLOSING for u in units if u != " ")
    assert "(" in joined


def test_wrap_korean_loses_no_chars_and_respects_width():
    font = load_font(40)
    text = "안녕하세요 여러분 오늘은 드론으로 교량 균열을 점검하는 방법을 알려드립니다"
    r = wrap_text(text, font, 420)
    assert len(r.lines) >= 2
    assert not r.overflow
    for ln, w in zip(r.lines, r.widths):
        assert w <= 420 + 0.5
        assert ln[0] not in CLOSING, ln
        assert not ln.endswith("(")
    assert "".join(l.replace(" ", "") for l in r.lines) == text.replace(" ", "")


def test_wrap_english_keeps_words_whole():
    font = load_font(32)
    text = "The quick brown fox jumps over the lazy dog."
    r = wrap_text(text, font, 260)
    assert len(r.lines) >= 2
    for ln in r.lines:
        for word in ln.split():
            assert word in text.split() or word == "dog."
    assert " ".join(r.lines) == text


def test_wrap_explicit_newlines_are_respected():
    font = load_font(24)
    r = wrap_text("first line\nsecond line\n\nfourth", font, 500)
    assert r.lines == ["first line", "second line", "", "fourth"]


def test_wrap_splits_unbreakable_long_word():
    font = load_font(30)
    word = "A" * 60
    r = wrap_text(word, font, 150)
    assert len(r.lines) > 1
    assert "".join(r.lines) == word
    assert not r.overflow


def test_wrap_mixed_korean_english_numbers():
    font = load_font(36)
    text = "균열 폭은 0.5 mm(등급 B) 입니다."
    r = wrap_text(text, font, 380)
    assert max(r.widths) <= 380 + 0.5
    for ln in r.lines:
        assert ln[0] not in CLOSING
    assert "".join(l.replace(" ", "") for l in r.lines) == text.replace(" ", "")


def test_wrap_overflow_flag_when_glyph_wider_than_box():
    font = load_font(80)
    r = wrap_text("한", font, 10)
    assert r.overflow is True
    assert r.lines and len(r.lines[0]) == 1


def test_wrap_max_lines_reports_overflow_lines():
    font = load_font(30)
    text = "one two three four five six seven eight nine ten eleven twelve"
    r = wrap_text(text, font, 120, max_lines=1)
    assert len(r.lines) > 1
    assert r.overflow_lines == len(r.lines) - 1 and r.overflow is False


def test_cps_excludes_whitespace():
    c = cps_for_text("안녕 하세요!", 2.0)
    assert c["chars"] == 6  # 안녕하세요! -> 5 syllables + '!'
    assert c["chars_with_spaces"] == 7
    assert c["cps"] == 3.0
    assert c["cps_with_spaces"] == 3.5
    c2 = cps_for_text("line one\nline two", 1.0)
    assert c2["chars"] == 14  # newline removed, spaces excluded
    assert c2["chars_with_spaces"] == 16
    assert cps_for_text("x", 0.0)["cps"] > 0  # tiny duration guard (no ZeroDivisionError)
