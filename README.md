# timeline-video-forge

**Deterministic, code-driven video rendering from a declarative timeline.** An AI agent (or a human) writes a `timeline.json` — or HTML with `data-clip` markup — and `forge` renders it to an **MP4** with scenes, Ken Burns moves, fades / cross-dissolves / wipes, titles, timed subtitles, an endcard and a BGM track.

What makes it different from "another slideshow script":

* **Pre-flight validator & audit** — catches scene overlaps, uncovered gaps, missing assets, **subtitle reading speed (CPS)**, **safe-zone intrusions measured in pixels** and **font overflow** *before* wasting a render; every finding carries a code, severity and a concrete suggested fix.
* **Edit diff for agents** — `forge diff old.json new.json` says exactly which time ranges changed (padding crossfades/wipes, hashing asset files) and prints ready-to-run **partial re-render** commands (`forge render new.json --range A-B`). Audio-only edits turn into a `--remux-audio` command that copies the video stream.
* **Two output paths, one result** — native **FFmpeg** encoding (raw RGB piped to `libx264`, `yuv420p`, BGM mixed with `volume`/`afade`/`adelay`, `+bitexact` so renders are byte-reproducible); with **no FFmpeg** it falls back to a PNG frame sequence + animated GIF + a ready-to-run `*_render.sh` script + the offline HTML previewer.
* **Storyboard contact sheet + offline HTML timeline previewer** — a labelled PNG (subtitle pixels exactly as rendered) and a single self-contained HTML file with keyframes, live caption overlay, scrub bar, clip/subtitle inspector and the pre-flight findings.
* **Korean-first text handling** — auto-discovers a CJK font, wraps Hangul per character and Latin per word (kinsoku: no line starts with `, . ! ? )`), measures real glyph widths.
* **3 format presets** — `drone-showreel` (16:9), `shorts-vertical` (9:16), `product-launch` (1:1).
* **Pure Python** — Pillow + NumPy only; FFmpeg is optional. No network, no telemetry, no downloads.

```
timeline.json ──► forge validate ──► forge render ──► MP4 + storyboard.png + preview.html + manifest.json
                       │                   ▲
                       └─ findings         └── forge diff old.json new.json ──► --range A-B / --remux-audio
```

Dependencies: Python ≥ 3.9, `Pillow`, `numpy`. FFmpeg/FFprobe are detected at run time (optional).

---

## Install

```bash
git clone https://github.com/wahrahwahrah/timeline-video-forge.git
cd timeline-video-forge
pip install -e .            # console script: forge (and timeline-video-forge)
forge --version             # timeline-video-forge 0.1.0
```

If your `pip` puts scripts outside `PATH` (common with `--user`): `export PATH="$HOME/.local/bin:$PATH"`, or run `python -m timeline_video_forge ...`.
Without installing: `PYTHONPATH=src python -m timeline_video_forge --version`.

Run the tests and regenerate the demo assets:

```bash
pytest                      # 163 tests
python examples/make_sample.py   # procedurally draws examples/assets/* (scenes, logo, BGM WAV) + demo specs
```

---

## Quick start

```bash
forge new --preset drone-showreel --out timeline.json     # ready-to-render starter (no external assets needed)
forge validate timeline.json --strict                      # pre-flight audit (exit 1 on errors / warnings)
forge render timeline.json --out out/video.mp4             # MP4 + out/video.storyboard.png + out/video.preview.html + out/video.manifest.json
forge diff timeline.json edited.json                       # what changed → what to re-render
```

Or render the bundled demo (synthetic bridge / concrete wall / tower scenes with a Korean caption track and a generated BGM):

```bash
forge validate examples/demo_showreel.json --strict
forge render examples/demo_showreel.json --out out/showreel.mp4
# compact copy committed in the repo:
#   examples/demo/demo_showreel.mp4 (960x540, 12.4 s, h264 + AAC, 1.5 MB)
#   examples/demo/demo_showreel.storyboard.png · examples/demo/demo_showreel.preview.html
```

### Real `forge validate` output

```
$ forge validate examples/demo_showreel.json
Timeline: 'Bridge & wall inspection — demo showreel'  preset=drone-showreel  1920x1080 @ 30 fps  duration 12.4 s (372 frames)
  font: NotoSansCJKkr-Regular.ttf (system, korean=yes)  |  clips=4  subtitles=3  titles=3  audio=yes
  safe zone: L115.2 T64.8 R1804.8 B982.8 px
OK: 0 error(s), 0 warning(s)

Subtitle audit (CPS = visible chars/s; spaces excluded):
   #   start     end   dur chars   CPS lines   px status
   0    0.60    3.40  2.80    18   6.4     1   52     ok
   1    3.80    7.20  3.40    20   5.9     1   52     ok
   2    7.30   10.20  2.90    18   6.2     1   52     ok
```

A failing spec reports findings with codes and suggested fixes, e.g.:

```
[ERROR] E_GAP: 0.500 s gap between clip 'a' (ends 1.000 s) and clip 'b' (starts 1.500 s)
        -> move clip 'b' to start 1.000 s or insert a solid clip for the pause
[ERROR] E_CPS: subtitle 0: 24.1 CPS exceeds the limit 17 CPS (24 chars in 1.00 s) t=[0.1, 1.1]
        -> show it for at least 1.41 s (end >= 1.51 s) or shorten the text to <= 17 chars
[ERROR] E_SAFE_ZONE: subtitle 0: caption box intrudes into the safe zone by {'bottom': 8.6} px
        -> increase style.subtitle.margin_v to >= 105 px (now 96 px), or lower font_size / max_lines
[WARNING] W_ODD_DIMENSION: frame size 1921x1080 has an odd side; frames will be padded to 1922x1080 (even) so libx264 / yuv420p accepts the stream
        -> set width/height to 1922x1080 to avoid the 1 px pad
```

`--json` returns the whole audit as strict JSON (`summary`, `audit.subtitles[]` with `cps`, `lines`, `font_size_used`, `shrunk`, `box`, `safe_zone_intrusion_px`, `status`, plus `findings[]`).

### Real `forge render` output

```
$ forge render examples/demo_showreel.json --out out/demo/showreel_1080.mp4
backend: ffmpeg  |  1920x1080 @ 30 fps  |  12.4 s  |  372 frames  |  11764 ms
mp4:        /…/out/demo/showreel_1080.mp4  [verified: 1920x1080, h264 yuv420p, 12.4 s, audio=yes]
storyboard: /…/out/demo/showreel_1080.storyboard.png
html:       /…/out/demo/showreel_1080.preview.html
manifest:   /…/out/demo/showreel_1080.manifest.json
pixel sha256: 77d2e44f03c78232e4200bbf5598244472d072ba4e9742a5b5ed52c6a117f190
```

Rendering the same spec twice produces the **same pixel digest and the same MP4 bytes** (same FFmpeg build). The manifest records the FFmpeg command, FFprobe verification, asset hashes and per-render frame count for auditability.

---

## The timeline spec (`timeline.json`)

A complete example (`examples/demo_showreel.json`, abridged):

```json
{
  "version": 1,
  "meta": {"title": "Bridge & wall inspection — demo showreel", "preset": "drone-showreel"},
  "clips": [
    {
      "id": "bridge", "type": "image", "source": "assets/scene_bridge.jpg", "duration": 4.0,
      "transition_in": {"type": "fade", "duration": 0.5},
      "ken_burns": {"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.18, "x": 0.58, "y": 0.56}, "easing": "ease-in-out"},
      "titles": [{"text": "Dusk bridge sweep", "position": "lower-third", "start": 0.5, "end": 3.4}]
    },
    {
      "id": "wall", "type": "image", "source": "assets/scene_wall.jpg", "duration": 4.0,
      "transition_in": {"type": "crossfade", "duration": 0.6},
      "titles": [{"text": "0.5 mm crack · grade B", "position": "top", "start": 0.6, "end": 3.2, "size": 48}]
    },
    {
      "id": "data", "type": "gradient", "colors": ["#0B1220", "#1E3A5F", "#0EA5E9"], "angle": 135, "duration": 3.0,
      "transition_in": {"type": "wipe", "duration": 0.5, "direction": "right"},
      "titles": [{"text": "GSD 0.25 mm/px\nGrade B ±0.10 mm", "position": "center", "subtext": "measured, not guessed", "start": 0.5, "end": 2.6}]
    }
  ],
  "subtitles": [
    {"start": 0.6, "end": 3.4, "text": "교량 하부와 외벽을 드론으로 점검합니다."},
    {"start": 3.8, "end": 7.2, "text": "균열 폭은 보정값과 신뢰구간을 함께 적습니다."},
    {"start": 7.3, "end": 10.2, "text": "모든 수치는 감사 로그와 함께 재현됩니다."}
  ],
  "endcard": {"duration": 2.5, "title": "DRONE INSPECTION", "subtitle": "bridge · facade · crack metrology",
              "cta": "your.link/contact", "logo": "assets/logo.png", "transition_in": {"type": "fade", "duration": 0.4}},
  "audio": {"bgm": "assets/bgm.wav", "volume": 0.8, "fade_in": 0.6, "fade_out": 1.2, "loop": true}
}
```

### Timing model

* `clips[]` are placed **sequentially** when `start` is omitted. A clip with a `crossfade` or `wipe` `transition_in` of `d` seconds **overlaps the previous clip** and automatically starts at `prev_end − d`. A `fade` does not overlap (it fades in from the background during its first `d` seconds). `start` can be given explicitly — the validator then checks that the overlap equals the declared transition and that nothing is left uncovered.
* `endcard` at the top level is shorthand for an extra `endcard` clip (`id: "endcard"`) appended after the last clip.
* Timeline duration = end of the last clip. Frame `i` is rendered at `t = i / fps`; `frame_count = round(duration × fps)`.

### Clip types

| type | required | optional fields |
|---|---|---|
| `image` | `source` | `fit` (`cover`/`contain`/`stretch`), `ken_burns`, `titles`, `transition_in` |
| `solid` | `color` | `titles`, `transition_in` |
| `gradient` | `colors` (≥ 2 hex) or `stops` | `angle` (CSS convention: 0 = to top, 90 = to right, 180 = to bottom, 135 = to bottom-right) |
| `video` | `source` | `fit`, `titles`, `transition_in` — decoded with FFmpeg at the timeline fps, held on the last frame if shorter than the clip |
| `endcard` | `duration` | `title`, `subtitle`, `cta`, `logo`, `color` or `background_colors`+`background_angle`, `title_size`, `subtitle_size`, `cta_size`, `logo_height`, `logo_scale`, `transition_in` |

`ken_burns`: `{"from": {"zoom": 1.0, "x": 0.5, "y": 0.5}, "to": {"zoom": 1.2, "x": 0.5, "y": 0.5}, "easing": "ease-in-out"}` — `zoom ≥ 1` (1 = cover fit), `x`/`y` = viewport centre as fractions of the source image. Easings: `linear`, `ease-in`, `ease-out`, `ease-in-out` (smoothstep), `ease-in-cubic`, `ease-out-cubic`, `ease-in-out-cubic`, `ease-out-expo`.

`transition_in`: `{"type": "fade" | "crossfade" | "wipe", "duration": s, "direction": "left" | "right" | "up" | "down", "easing": ...}` (`direction` = direction the wipe edge travels: `right` reveals from the left edge). `"dissolve"` is accepted as an alias for `crossfade`; `"cut"`/`"none"` means no transition.

`titles[]` (any non-endcard clip): `text`, optional `subtext` (smaller, accent color), `start`/`end` (seconds **relative to the clip**), `position` (`center`, `top`, `bottom`, `lower-third`, `custom` + `x`/`y`), `size` (px; default scales with frame height), `color`, `stroke_color`, `stroke_width`, `align`, `max_width` (fraction), `fade_in`, `fade_out`, `box_color`, `box_pad`, `box_radius`.

`subtitles[]`: `start`, `end`, `text` (explicit `\n` respected), optional per-caption `style` overriding `style.subtitle` (`font_size`/`size`, `color`, `box` or `box_color`/`box_pad`/`box_radius`, `anchor` = `bottom`/`top`/`center`, `margin_v`, `align`, `stroke_color`, `stroke_width`, `max_lines`, `fade`, `uppercase`, `font_weight`).

`style`: `font` (path/family; default = auto-discovered CJK font), `accent_color`, `safe_zone` (`top`/`bottom`/`left`/`right` as frame fractions), `subtitle` (`font_size`, `color`, `stroke_color`, `stroke_width`, `box_color` RGBA hex, `box_pad`, `box_radius`, `anchor`, `margin_v`, `align`, `max_lines`, `line_spacing`, `max_cps`, `warn_cps`, `fade`, `uppercase`, `min_font_scale`).

The machine-readable schema is in [`schema/timeline.schema.json`](schema/timeline.schema.json) and printable with `forge schema`.

### HTML `data-clip` markup (equivalent input)

Any element with `data-clip="<type>"` is a clip; the root element carries the frame/audio attributes; nested `<p data-subtitle>` / `<p data-title>` become caption / title elements. See [`examples/demo_html.html`](examples/demo_html.html):

```html
<div data-title="HTML data-clip timeline demo" data-preset="drone-showreel"
     data-bgm="assets/bgm.wav" data-bgm-volume="0.7" data-bgm-fade-in="0.5" data-bgm-fade-out="1.0">
  <section data-clip="image" data-id="bridge" data-src="assets/scene_bridge.jpg" data-duration="3.5"
           data-transition-in="fade:0.5" data-ken-burns="1.0,0.5,0.5;1.15,0.56,0.54;ease-in-out"
           data-title="Bridge sweep" data-title-position="lower-third" data-title-start="0.4" data-title-end="3.0">
    <p data-subtitle data-start="0.4" data-end="3.2">HTML markup becomes one timeline spec.</p>
  </section>
  <section data-clip="endcard" data-id="endcard" data-duration="2.5" data-title="THANK YOU"
           data-subtitle="your.link/contact" data-logo="assets/logo.png" data-transition-in="fade:0.4"></section>
</div>
```

Attribute map: `data-transition-in="type:duration[:direction[:easing]]"`, `data-ken-burns="z0,x0,y0;z1,x1,y1[;easing]"`, `data-colors="#111,#222"`, `data-src`, `data-fit`, `data-color`, `data-angle`, `data-logo`, `data-cta`, `data-background-colors`. Nested subtitle/title times are **relative to their clip** unless `data-absolute="true"`. Root attributes: `data-title`, `data-width`, `data-height`, `data-fps`, `data-preset`, `data-background`, `data-safe="top,bottom,left,right"`, `data-font`, `data-subtitle-size`, `data-subtitle-color`, `data-subtitle-box`, `data-subtitle-margin-v`, `data-subtitle-max-cps`, `data-subtitle-anchor`, `data-accent-color`, `data-bgm`, `data-bgm-volume`, `data-bgm-fade-in`, `data-bgm-fade-out`, `data-bgm-start`, `data-bgm-loop`. Both syntaxes normalize to the same model (`to_dict()` round-trips).

### Presets

| preset | frame | defaults |
|---|---|---|
| `drone-showreel` | 1920×1080 (16:9) @ 30 fps | safe zone 6/9/6/6 %, caption 52 px in `#0B1220CC` box at 104 px from the bottom, `crossfade` 0.6 s, Ken Burns 1.0→1.12 |
| `shorts-vertical` | 1080×1920 (9:16) @ 30 fps | safe zone bottom 18 % (platform UI), caption 66 px at 380 px from the bottom, `wipe` 0.35 s from below, Ken Burns 1.04→1.16, max CPS 15 |
| `product-launch` | 1080×1080 (1:1) @ 30 fps | caption 44 px, `fade` 0.4 s, Ken Burns 1.0→1.08, accent `#A78BFA` |

A preset only fills in geometry and style defaults that the spec leaves out; explicit values always win. `forge preset <name>` prints the resolved preset JSON; `forge new --preset <name>` writes a strict-valid starter timeline.

---

## The validator & audit (`forge validate`)

| code | severity | meaning |
|---|---|---|
| `E_CLIP_OVERLAP` | error | clips overlap more than their declared transition |
| `E_TRANSITION_OVERLAP` | error | crossfade/wipe declared but the overlap is shorter |
| `E_GAP` | error | uncovered gap (incl. before the first clip) → background visible |
| `E_CLIP_DURATION` | error | missing / zero / negative clip duration |
| `E_TRANSITION_TOO_LONG` / `W_TRANSITION_LONG` | error / warning | transition longer than the shorter shot / more than half of it |
| `W_TRANSITION_ON_FIRST` | warning | overlap transition on the first clip (rendered as a fade) |
| `E_MISSING_ASSET` / `E_ASSET_UNREADABLE` / `W_ASSET_SMALL` / `E_REMOTE_ASSET` | — | image/video/logo/BGM checks; remote URLs are rejected (offline renderer) |
| `E_VIDEO_REQUIRES_FFMPEG` | error | video clip but no FFmpeg to decode it |
| `E_CPS` / `W_CPS` | error / warning | reading speed above `max_cps` / above `warn_cps` |
| `E_FONT_OVERFLOW` | error | caption/title/endcard text exceeds `max_lines` or the safe width even after shrinking (to `min_font_scale`, 55 % default) |
| `E_SAFE_ZONE` | error | a caption/title/endcard box intrudes into the safe zone (reported per edge in px) |
| `E_SUBTITLE_RANGE` / `W_SUBTITLE_SHORT` / `W_SUBTITLE_OVERLAP` | — | bad timing, < 0.7 s on screen, two captions on screen together |
| `W_TITLE_SUBTITLE_OVERLAP` | warning | a title and a caption share screen time *and* overlap on screen |
| `E_TITLE_RANGE` / `W_TITLE_RANGE` | — | title timing outside its clip |
| `W_ODD_DIMENSION` | warning | odd frame size → frames are padded to even (libx264/yuv420p) |
| `W_KEN_BURNS_UNUSED` / `W_KEN_BURNS_IGNORED` | warning | Ken Burns on solid/gradient/endcard, or with `fit: contain` |
| `E_ENDCARD_EMPTY` | error | endcard without any text |
| `W_AUDIO_FADE` / `W_AUDIO_START` / `W_AUDIO_REQUIRES_FFMPEG` | warning | fades longer than the timeline, BGM starting after the end, no FFmpeg in the fallback path |
| `E_FONT_NOT_FOUND` / `W_FONT_NO_CJK` | error / warning | explicit font missing; no Korean-capable font while Hangul text is present |

**CPS convention** — `cps = visible characters / duration`, where whitespace and line breaks are **not** counted (conservative for Korean captions; broadcast-style counting including spaces is reported alongside as `cps_with_spaces`). Defaults: `max_cps` 17 (shorts 15), `warn_cps` 12 (shorts 11).

**Shrink-to-fit** — captions are first wrapped at the safe width (box padding included); if the result needs more than `max_lines` lines, the font is stepped down to `min_font_scale`; if it still overflows, validation fails and the renderer draws what it has so the problem is visible.

**Exit codes** — `validate`: 0 ok, 1 errors (or warnings with `--strict`). `render`: 0 ok, 1 validation failed, 2 render error. `diff --check`: 0 identical, 1 anything changed, 2 unreadable spec.

---

## Edit diff & partial re-render (`forge diff`)

```
$ forge diff examples/demo_showreel.json edited.json
Timeline diff  old 12.4 s -> new 12.4 s
  ~ subtitle 1 changed (text): '균열 폭은 보정값과 신뢰구간을 함께 적습니다.' -> '균열 폭은 보정값과 신뢰구간을 꼭 함께 적습니다.'

Re-render 1 segment(s): 3.4 s of 12.4 s (27.4% changed, 9 s untouched)
  [1] 3.800 - 7.200 s  (frames 114-216)
        · subtitle 1 changed (text)
        $ forge render "edited.json" --range 3.800-7.200 --out out/seg_01.mp4
```

* **Changed clips** are found by a visual fingerprint (`clip.to_dict()` minus `start`/`duration` + SHA-256 of the referenced image/video/logo file). Each range is padded to the end of the *next* clip's crossfade/wipe window, adjacent/near ranges are merged (≤ 0.02 s apart), and every segment carries its frame range and `forge render … --range A-B --out …` command.
* **Global changes** (width, height, fps, background, font, accent color, subtitle style, safe zone) → `full_render_required: true` with the reason list and a full-render command.
* **Title / preset only** → reported as metadata changes; no re-render.
* **Removed clips / timing shifts** → the removed old range plus the moved clips are merged from the splice point onwards.
* **Asset files overwritten in place** — pass the manifest of the previous render: `forge diff old.json new.json --old-manifest old.manifest.json`. It carries the SHA-256 values the old render actually used, so replacing `camera.jpg` with different pixels is caught even though the spec is unchanged. (Without it, asset hashes are read from the files as they are now, which cannot see in-place edits.)
* **Audio-only change** → `audio_only_change: true`, no segments, and a remux command:

```
$ forge diff old.json louder.json
  ~ audio changed: volume
Audio-only change: no pixels changed — remux the existing MP4 (video stream copied):
  $ forge render "louder.json" --remux-audio PREVIOUS.mp4 --out louder.mp4
```

`--json` prints the full structure (`changes`, `segments`, `total_changed_s`, `changed_percent`, `commands`); `--check` makes it a CI gate (exit 1 when anything changed).

---

## Rendering

```
forge render spec.json --out out/video.mp4 [--range A-B] [--scale 0.5] [--fps 24] [--crf 20]
                       [--no-audio] [--gif] [--frames-only] [--frames-dir DIR] [--keep-frames]
                       [--no-storyboard] [--no-html] [--no-extras] [--no-manifest] [--no-ffmpeg]
                       [--embed-video auto|always|never] [--font PATH] [--json]
```

* **Frame composition** — Pillow/NumPy. Solid fills, linear gradients (`angle` CSS convention, multi-stop), Ken Burns crop-resize (float box, bicubic), titles with fade in/out, subtitle boxes (RGBA rounded rect, stroke, anchor bottom/top/centre, align left/center/right), endcard stack (logo → title → subtitle → accent CTA) centred inside the safe zone.
* **Transitions** — `fade` blends from the background during the first `d` seconds; `crossfade` = eased linear blend of both rendered frames; `wipe` = soft-edged reveal mask in the given direction (6 % feather), eased.
* **FFmpeg path** — one process: raw RGB24 frames on `stdin` (`-f rawvideo … -i pipe:0`) → `libx264 -pix_fmt yuv420p -crf 20 -preset medium -g 2·fps`, BGM (looped with `-stream_loop -1`) through `atrim → asetpts → aresample=48000 → volume → afade in → afade out → adelay → aac 192k`, `-t duration -movflags +faststart`. `-fflags +bitexact -flags:v +bitexact -flags:a +bitexact -map_metadata -1` keep output byte-reproducible. Odd dimensions are padded to even (`W + W%2`, `H + H%2`) before piping.
* **Audio envelope** — `volume`, `fade_in` (from the moment the BGM starts, `audio.start`), `fade_out` (ending at the end of the timeline), `loop`, `start`. `--range` renders keep the absolute-time envelope (e.g. no fade-in on a slice after the fade-in has finished).
* **Fallback path** (`--no-ffmpeg`, or simply no `ffmpeg` on PATH) — writes `frames/frame_000000.png …`, an animated GIF (≤ 15 fps, ≤ 480 px wide), a runnable `<name>_render.sh` (FFmpeg command over the image sequence, BGM included via relative path) and the HTML previewer. Running the generated script on a machine with FFmpeg reproduces the MP4.
* **Determinism** — same spec + assets + FFmpeg build ⇒ identical `pixel_digest_sha256` (SHA-256 over all raw RGB frames) and identical MP4 bytes (tested).
* **Manifest** (`<out>.manifest.json`) — tool version, `spec_sha256`, rendered `spec_sha256`, segment, frame index range, fps/resolution/output resolution, FFmpeg version + full command, pixel digest, audio filter chain, output paths, FFprobe verification (`verified`), asset SHA-256 list, validation summary, warnings, elapsed ms.

### Storyboard & HTML previewer

```bash
forge storyboard examples/demo_showreel.json --out out/sheet.png --html out/player.html
forge preview    examples/demo_showreel.json --out out/player.html --video out/showreel.mp4
forge frame      examples/demo_showreel.json --time 1.8 --out out/frame_018.png
```

* **Storyboard** — one mid-clip thumbnail per clip (plus the endcard), rendered with captions *as they appear in the video*, cropped to the frame, labelled with timecode / clip id / type / `t=`. Grid columns default to `ceil(sqrt(n))`.
* **HTML previewer** — a single offline file (`examples/demo/demo_showreel.preview.html`): keyframes per clip (captions baked out), a **live caption overlay** built with the same `font_size`/`margin_v`/box/anchor/style numbers as the renderer, play/pause (space), scrub bar, clickable clip strip, clip list, subtitle list with CPS badges (ok / warn / error), pre-flight findings, safe-zone toggle, embedded audio (≤ 1.5 MB) and — when the MP4 is small enough (≤ 2.5 MB, `--embed-video auto`) — the MP4 itself; otherwise a link. No external requests (`src`, `<link>`, scripts are all inline).

---

## CLI reference

| command | what it does |
|---|---|
| `forge validate SPEC [--json] [--strict] [--quiet] [--font PATH] [--no-ffmpeg]` | pre-flight validation + subtitle/safe-zone audit |
| `forge render SPEC --out OUT …` | render MP4 (+ storyboard, HTML, manifest); `--range A-B` partial re-render; `--remux-audio OLD.mp4` copy video and swap BGM |
| `forge frame SPEC --time T --out IMG [--scale S] [--no-subtitles]` | single frame (PNG/JPEG, even-padded) |
| `forge storyboard SPEC --out PNG [--html HTML] [--max-frames N] [--thumb-width PX] [--columns N]` | contact sheet PNG (+ optional HTML previewer) |
| `forge preview SPEC --out HTML [--video MP4] [--embed-video auto\|always\|never]` | offline HTML timeline previewer |
| `forge diff OLD NEW [--old-manifest MANIFEST] [--json] [--check]` | edit diff with re-render hints |
| `forge info SPEC [--json]` | summary + validation status |
| `forge preset [NAME] [--list] [--json]` | list or print built-in presets |
| `forge new --preset NAME --out FILE [--force]` | write a starter timeline |
| `forge schema [--out FILE]` | print the JSON Schema of `timeline.json` |

Python API: `timeline_video_forge.schema.load_timeline`, `.validate.validate_path`, `.render.render_timeline(tl, RenderOptions(...))`, `.diff.diff_timelines`, `.storyboard.build_contact_sheet / build_html_player`, `.compose.Renderer`.

---

## Re-review & test coverage (`pytest`, 163 tests)

| file | covers |
|---|---|
| `test_schema.py` (30) | JSON + HTML `data-clip` parsing, auto-start chaining with crossfades/wipes, zero/negative durations, duplicate ids, missing/unknown types, remote URL rejection, invalid colors/transitions/Ken Burns, presets, subtitle style aliases, `to_dict` round-trip, corrupted/empty/non-object JSON |
| `test_fonts_wrap.py` (14) | font discovery & missing-font reporting, real Hangul glyph check, kinsoku tokenizer, Korean/English/mixed wrapping without lost characters, long-word splitting, overflow flag, CPS whitespace rule |
| `test_compose.py` (24) | exact solid color, gradient endpoints/multi-stop/angles, Ken Burns crop math & animation, fade/crossfade/wipe direction masks, title fade alpha, subtitle drawing only while active, shrink-to-fit & overflow, safe-zone intrusion, anchor top/center, endcard logo/text/background, even padding, gap renders background |
| `test_validate.py` (30) | gaps/overlap/transition mismatch/too-long, missing/unreadable assets, video without FFmpeg, CPS error/warn/whitespace exclusion, subtitle timing/overlap/short, font overflow (subtitle/title/endcard), safe-zone errors, odd dimensions, audio warnings, strict exit codes, missing font |
| `test_render.py` (21) | MP4 + FFprobe verification, byte-level determinism, odd-size padding, BGM filter envelope (fade/volume/delay/segment), range renders, scale/fps overrides, timeline slice, validation-failure gate, frames fallback + **executing the generated FFmpeg script**, frames-only, GIF, contact sheet, HTML previewer self-containment & payload, video clip decode, remux-audio (and duration-mismatch refusal), single frame, manifest metadata |
| `test_diff.py` (17) | identical, subtitle/clip/asset changes, crossfade padding, add/remove/timing shifts, meta/style full-render, metadata-only, audio-only remux hint, audio file hash, multi-segment/merge, JSON serialisability, fingerprint position independence |
| `test_cli.py` (18) | exit codes for every subcommand, JSON outputs, preset/new/storyboard/preview/schema/info/diff/render/remux/range-arg errors |
| `test_presets_examples.py` (9) | preset geometry & safe-zone/margin consistency, starters strict-valid, all demo examples strict-valid, schema copy sync |

Bugs found and fixed during the re-review (kept as regression tests where practical):

1. **Odd-size padding swapped width/height** — `pad_to_even_frame` unpacked `even_size(w, h)` as `(height, width)`, crashing on any odd-sized timeline (`ValueError: could not broadcast (91,161,3) into (91,92,3)`); fixed and covered by `test_pad_to_even_frame` / `test_odd_resolution_is_padded_to_even`.
2. **HTML parser captured `data-title` on clips as the root title** — any clip with `data-title` started a text capture and swallowed the following markup; root attributes are now only read outside clips, and nested titles/subtitles only open a capture inside a clip (or for `data-subtitle` orphans) — `test_html_attribute_title_not_captured_as_root_when_in_clip`.
3. **HTML relative subtitles were lost when audio was present** — audio root attributes triggered a second parse that discarded the clip-relative captions; merged into one pass — `test_html_parse_basic`.
4. **Title fade alpha was ignored on RGB images** — Pillow's `ImageDraw.Draw(img, "RGBA")` does not blend text alpha on an RGB target; titles are now drawn on an RGBA layer and alpha-composited — `test_title_overlay_and_fade`.
5. **`box: {color, pad, radius}` subtitle override stored the dict as a color** — alias mapping ran before the dict check — `test_subtitle_style_aliases_merge`.
6. **Negative clip durations leaked into the model** — clamped to 0 with the `E_CLIP_DURATION` issue — `test_zero_and_negative_duration_are_issues`.
7. **Per-subtitle style overrides were unvalidated** — a typo (`font_size: "big"`, unknown anchor) could crash layout at render time; now normalized/validated at load with `E_SCHEMA` findings.
8. **`forge diff` could not see assets overwritten in place** — added `--old-manifest` (manifest asset hashes) — `test_asset_content_change_is_detected_with_old_manifest`, `test_audio_file_content_change`.
9. **Starter template put `ken_burns` on a gradient clip** — flagged by its own validator (`W_KEN_BURNS_UNUSED`); removed so all three starters pass `--strict`.
10. **Manifest output paths mixed relative and absolute forms** — all outputs are now absolute in the manifest (`_abs`).

---

## Limitations (by design)

* Composition is 2D and deterministic: no 3D transforms, masks, blend modes or keyframed colour grading; text decoration is limited to stroke and box (no rich-text markup; `\n` and automatic wrapping only).
* Video clips are decoded to the timeline fps and cover/contain/stretch-fitted; no audio from video clips (BGM only).
* The HTML previewer is a keyframe + live-caption *timeline preview*, not a frame-accurate player (the MP4 is embedded/linked for that).
* FFmpeg is required to produce the MP4; without it the fallback gives frames + GIF + script.
* Font coverage depends on installed fonts — pass `--font`/`style.font` or set `TIMELINE_FORGE_FONT` for a specific face (bundled/Linux Noto CJK, macOS Apple SD Gothic, Windows Malgun are auto-detected).
* HTML parsing supports the documented `data-*` attribute subset only (no arbitrary CSS/JS layout).

## Repository layout

```
src/timeline_video_forge/   schema · presets · fonts · compose · validate · render · diff · storyboard · cli · templates/player.html · timeline.schema.json
schema/timeline.schema.json JSON Schema (copy synced with the package)
examples/                   make_sample.py · demo_showreel.json · demo_shorts.json · demo_product.json · demo_html.html · assets/ · demo/
tests/                      163 pytest tests
```

## License

MIT © Seokjong Yoon
