# 🎬 Turn Match Footage into Share-Ready Highlight Reels

[中文](README.md) · **English**

<p align="center">
  <img src="docs/poster-opensource-1080x1920.png" alt="Football Highlight Studio · open source" width="330">
</p>

A locally-run highlight editor for football (soccer) footage: drop in one or several match recordings, and it automatically picks the exciting moments, trims them at frame level, schedules cuts according to action intensity, and outputs a reel you can share as-is.

**The whole pipeline runs on your own machine** — nothing is uploaded to any server, and models are loaded locally with no network inference.

```
Upload (multiple clips OK)
  → Rule signals + YOLO detection + source-slice probe + Qwen semantic review (four evidence tracks)
  → Two-tier screening and review budget → unified clip selection across all sources
  → Adaptive cross-dissolve assembly → independent QC → final reel
```

<p align="center">
  <img src="docs/ui-screenshot.png" alt="UI: settings on the left, job queue on the right" width="820">
  <br>
  <sub>The first screen · left panel sets the editing style, right panel is a job queue showing progress</sub>
</p>

## Features

| Capability | Detail |
|---|---|
| Multi-source merge | Up to 8 recordings per job, each analyzed independently then merged into one reel; normalized to a single resolution and frame rate |
| Camera adaptation | Detects fixed-camera vs. first-person footage automatically; the two modes use different candidate-generation strategies |
| Rules + AI | Rule signals propose candidates and activity levels, the model adds semantic judgment; if the model is unavailable only that stage degrades — no fabricated clips |
| Two-tier screening | Candidates are split into `focus` (rule peaks / detection changes / ball trajectory) and `probe` (periodic windows / back-fill); model compute only goes to promising windows |
| Shot transitions | Cross-dissolve **0.08–0.22 s**, driven by both "frame difference + action intensity": crisp cuts at climaxes, soft fades in ordinary passages; title and end cards cross-fade with the body instead of hard cuts |
| Motion effects | Filters by **intensity**: shots / saves / goals always get a punch-in, ordinary clips get a light push only if they rank in the top 40% (coverage ≤ 50%, crop ≤ 13%) |
| Vertical 9:16 | Crops a vertical frame from landscape footage, positioned on the subject; output snapped to 1080/720/540 tiers, upscaling capped at 1.5× |
| Title / end card | 2 s title card + 1.6 s end card, generated purely with ffmpeg `drawtext` — no external assets needed |
| Background music | Looped to fill the reel, ducked to −18 dB so it never masks ambient sound; when the source has no audio, BGM becomes the only track |
| Share-grade output | Limited range + BT.709 + AAC 192k + loudness normalized to −16 LUFS + faststart |
| UI | 8 px grid, labels and controls strictly left-aligned, options equal-height 56 px and equal-width, tabular figures; five-stage progress with percentage and ETA |
| Performance | Two batched review passes (batch 4) measured at 3.8× throughput; per-stage caching — changing render settings doesn't re-analyze |
| Verifiable | Every job emits a full report; QC independently re-decodes and compares; `tools/hardware_check.py` provides measured evidence that accelerators are actually used |

## Quick Start

### 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-app.txt
# For GPU inference: install the PyTorch build matching your CUDA version first, then run the line above
```

Requires Python 3.11+, FFmpeg 6+ (`imageio-ffmpeg` ships a bundled copy), and optionally an NVIDIA GPU (8 GB+ VRAM recommended).

### 2. Models (not in the repo — fetch them yourself)

| File | Purpose | How to get it |
|---|---|---|
| `models/yolo11s.pt` | Object detection (people / ball) | Official Ultralytics weights — note AGPL-3.0 (see `NOTICE.md`) |
| `models/qwen3-vl-2b/` | Semantic review of candidates | Qwen3-VL-2B from ModelScope (use the ModelScope SDK if Hugging Face is unreachable) |

The app is strictly offline: models load only from the paths above and are **never downloaded automatically**. When missing, the related stage degrades and records it in the report — you still get a reel, just with rule-based selection only.

### 3. Confirm your hardware is really being used

```powershell
python -m tools.hardware_check
```

No configuration guessing — it gives evidence via VRAM deltas and GPU/CPU timing comparison:

```
[PASS] CUDA: torch 2.x+cu12x · NVIDIA GPU (12.88 GB VRAM) · compute 8.9
[PASS] YOLO detection: device=cuda:0 · VRAM delta 0.10 GB · GPU 8 ms/frame vs CPU 79 ms/frame (10.0x)
[PASS] Qwen review: device=cuda:0 dtype=torch.bfloat16 · 4.22 GB loaded · 4.80 GB peak
[WARN] Encoder: x264 0.57s/4.63MB · nvenc 0.85s/8.96MB (speed 0.67x, size 1.94x)
Acceleration path: detect=cuda:0  review=cuda:0  encode=h264_nvenc
```

> **NVENC available ≠ faster**: this project's end-to-end bottleneck is decoding and filters — on a real 23-clip, 113-second reel, x264 and nvenc were essentially tied (0.99×). On short clips NVENC's init overhead dominates and it can be slower. The tool reports WARN honestly.

### 4. Produce a reel

**Web UI (recommended)**

```powershell
.\启动足球集锦.bat        # keep the console window open
# open http://127.0.0.1:8765 in your browser
```

Pick footage (multi-select) → choose an editing style → start. The page shows five-stage progress, percentage, elapsed and ETA; when done you can play it inline, and clicking any row of the segment list starts playback from that segment.

**Command line**

```powershell
# Single source, 2-minute reel
python -m football.cli --input "match.mp4" --out "data/my-highlights" --target 120

# Multiple sources merged + vertical + title card + background music
python -m football.cli --input "first-half.mp4" "second-half.mp4" --out "data/full-match" `
    --target 180 --delivery vertical --title "Sample highlight title" --bgm "music.mp3"
```

Re-running the same command reuses the cache; **use a new output directory whenever you change the input footage**.

## Measured Results

Everything below comes from real footage (phone-recorded, night match) that actually ran end to end — no synthetic data:

| Scenario | Input | Output | Time |
|---|---|---|---|
| Single 2.7K match | 23.8 min | 17 clips · 86.8 s | **8.0 min** |
| Two matches merged | 51.3 min (2 clips) | 12 clips · 118 s | 33 min |

Technical metrics:

| Metric | Measured |
|---|---|
| Reel duration error | **0.000–0.022 s** (frame-level cut points) |
| Full-reel brightness jumps | **0 above 10** (over 1734 sample points), median 0.08 |
| Title / end seam jumps | 39.9 / 43.6 before → **3.2 / 3.8** after |
| Motion coverage | **41%** (92% before; continuous motion tires viewers and removes rhythm contrast) |
| Sampled quality | PSNR 26–49 dB, no black frames |
| Output loudness | **−17.2 LUFS** (target −16, within tolerance) |
| Review speed | **2.9 s per window** (18.4 s per-item, 6.4× after batching + prompt optimization) |

## Project Structure

```
football/
  pipeline.py    Orchestration: Config, four stage signatures, resume-from-checkpoint (run entry)
  candidates.py  L2 decisions: candidate generation (rule peaks / detection changes / ball trajectory / back-fill), two-tier screening, cluster review
  selection.py   L2 decisions: fused scoring, valley cut-point snapping, overlap merging, temporal NMS, duration budget, short-clip rhythm
  goals.py       L1 geometry: goal-area estimation (temporal voting), goalmouth pressure anchors
  models.py      L1 models: YOLO detection, source-slice probe, Qwen semantic review (batched)
  media.py       L1 media utils: probing, delivery specs, proxies, window decoding, frame reading
  render.py      L3 rendering: clip encoding, checkpoint reuse, cross-dissolve assembly, motion, master, QC
  motion.py      L3 motion: type → push/pull/pan mapping; filters and QC reference frames share the same math
  intervals.py   Time interval arithmetic
  cli.py / server.py / ui.html   CLI and web entry points
tools/
  hardware_check.py   Hardware & model effectiveness self-check (VRAM delta + timing)
  benchmark.py        Accuracy benchmark (recall / false picks / boundary error)
  technical_check.py  Independent technical validation (re-decodes everything, outputs HTML)
tests/              99 regressions (93 offline + upload worker)
```

**Layering principle**: stages only pass JSON file contracts between each other, never in-memory objects; `media.py` serves only the analysis side and `render.py` only the render side — so "changing the render" never invalidates the expensive analysis cache.

## Output

```
data/<job-id>/
  highlight.mp4      The reel (absent when no usable segments)
  timeline.csv       Segment list: source, real timecode, event type, score, motion, AI-confirmed
  report.json        Candidate/review stats, degradation warnings, QC results, acceleration path, segment length distribution
  events.json        All candidates with their evidence (traceable to the model's stated reason)
  clips/             Individual clips and encoding specs (the basis for checkpoint reuse)
  src_001/…          Per-source analysis artifacts (signals, detection, probe, review)
```

## FAQ

**The .bat closes instantly?** The virtual environment is missing. Create `.venv` as in "Quick Start".

**The browser shows an old UI?** The server already sends `no-store`; press `Ctrl + Shift + R` to hard refresh. The bottom-right corner shows a "UI v2 · date" marker so you can confirm the version.

**The layout collapsed to one column?** The two-column breakpoint is 860 px of CSS width. With Windows scaling at 150% the window's CSS width shrinks — lower browser zoom or maximize the window.

**Can't open it from my phone?** The server listens on `127.0.0.1` only, so it is reachable from this computer alone. LAN access requires changing the bind address and allowing it through the firewall.

**A great play I know of isn't in the reel?** The review budget may not have reached it (raise "analysis detail" to 120), the model may have judged it `none`, or the segment's activity level was low (unobvious good plays are a current capability limit).

**I changed code but don't want to re-analyze?** The cache invalidates per stage: changing only selection/render parameters skips analysis and re-produces the reel in seconds to a minute.

## Documentation

The in-depth documents are written in Chinese; English versions are available for the user guide and the developer notes.

| File | Content |
|---|---|
| [使用指南.md](使用指南.md) · **[English](USER-GUIDE.en.md)** | User-facing instructions and shooting tips |
| [DEVELOPMENT.md](DEVELOPMENT.md) · **[English](DEVELOPMENT.en.md)** | Architecture, stage contracts, configuration, **known issues and design decisions (19 measured conclusions)** |
| [流程架构与开发决策.md](流程架构与开发决策.md) | Layered design and the criteria for "code vs. model" |
| [精确剪辑与拼接方案.md](精确剪辑与拼接方案.md) | Frame-level cutting, assembly, validation and measured data |
| [精彩片段判定依据.md](精彩片段判定依据.md) | How "exciting" is decomposed into measurable proxy metrics |
| [模型选型与接入.md](模型选型与接入.md) | Candidate model comparison and integration |
| [NOTICE.md](NOTICE.md) | **Dependency licenses and AGPL compliance notes** |

## Known Limitations

- **No public benchmark for selection accuracy**: the in-repo benchmark only holds a few manually verified event timestamps (`benchmark/`), not per-segment annotation of whole matches; recall on the author's two matches is about 76%
- **Goals are not confirmed**: there is no goal-geometry decision, only weak anchors based on goalmouth pressure; the OCR-scoreboard route was ruled out because the author's footage has no scoreboard
- **Semantic review uses 8 ordered frames** (16 on conflict), not a dense video action model, so fast actions can still be missed
- **360° auto-framing, personal identification and multi-camera sync** are not implemented
- Seek decoding accounts for ~75% of the probe stage's time; sequential-decoding optimization is not done yet
- Vertical output keeps only about 1/3 of the landscape width, so edge information such as the goal is cropped (a physical limit of 9:16)

## Contributing

See `CONTRIBUTING.md`. Running the tests:

```powershell
python -m tests.run_offline          # 93 offline regressions (no HTTP)
python -m unittest discover -s tests # all 99 (including the upload worker)
python prototype/selftest.py         # legacy rule prototype self-test
```

## License

Code is **MIT** (see `LICENSE`). **Dependency licenses are separate** — notably Ultralytics YOLO's **AGPL-3.0**: serving the software over a network or distributing it with that component may require open-sourcing under AGPL. See [`NOTICE.md`](NOTICE.md) for details and AGPL-free alternatives (YOLOX / RT-DETR).
