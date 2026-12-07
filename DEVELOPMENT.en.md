# Local Football Highlight Tool · First Release

[中文](DEVELOPMENT.md) · **English**

## Usage

Double-click `启动足球集锦.bat` in the project root, keep the console window running, then open the following **on the computer running the tool**:

http://127.0.0.1:8765

Choose flat video files, shooting mode and desired duration, then click "Upload and generate". Jobs queue up, one heavy job runs at a time, and results play in the page. Footage is copied to `data/<job-id>/`, so reserve space for the source copy, proxies and the reel.

The service currently listens on the loopback address only. On another computer or phone, `127.0.0.1` points at that device, not this machine. Remote service is not opened up for now; for remote use, operate this machine through Cindy, or transfer the footage here and run the CLI. Do not expose the service to the public internet.

## Implemented

- Fixed-camera, first-person and motion-heuristic auto mode.
- **Rules and AI are always combined (the single processing path)**: rule signals generate candidates and report activity, detection and semantic review add judgment; the selection score = 0.75 × model value + 0.25 × rule activity. When a model is unavailable only that stage degrades and it is recorded in the report — there is no switch to a second pipeline.
- Real integration with local YOLO11s + ByteTrack/BoT-SORT, storing timestamped detections and sampled tracking results.
- Real integration with Qwen3-VL-2B, 8 frames initially; when activity/football evidence conflicts with a negative result, or the model is uncertain, up to 16 frames are reviewed once more. If escalation fails the first judgment is kept — never forced into a highlight.
- Source-slice probe of small patches at three time points near each candidate, 640-pixel overlapping patches, at most 12 patches per frame, coordinates mapped back to the source and deduplicated; partial coverage is recorded explicitly.
- Rule peaks, detection changes, short-horizon ball trajectory changes for fixed cameras, and periodic windows in union; time gaps are back-filled, and candidate and successful-review coverage are reported separately.
- Frame sampling is decoded continuously per window in a single seek, returning real PTS, with a 32 MiB bounded frame cache; phone rotation metadata is probed once per file version.
- Preference ranking, overlap merging, temporal-interval NMS, duration budget; low-scoring segments that still overlap are dropped whole rather than cutting the action arbitrarily.
- Re-encoded frame-level trimming from the source, individual clips, assembly, full decode and duration validation.
- **Delivery spec**: `--delivery auto|source|1080p|4k` sets the reel spec before cropping; by default sources above 1080p are delivered at 1080p. Aspect ratios within 3% are scaled directly, otherwise letterboxed; vertical sources match on the short side.
- **Encoder**: `--encoder auto|x264|nvenc`. `auto` first does a real one-frame test encode to confirm NVENC works, falling back to x264 — never failing silently.
- **Sampled quality check**: per-segment sampling of the reel against the render source for PSNR plus black-frame detection; segments without effects below 28 dB, motion segments below 25 dB, or any black frame, get a warning in the report (motion reference frames are composited through crop + resample, a deterministic loss ceiling of about 27 dB; a wrong-segment scenario only reaches ~11 dB, so discrimination is ample).
- **Clip-level checkpointing**: each clip's encoding spec (source file, interval, frame rate, encoder) is written to `clips/00N.json`; it is reused only when the spec matches and the duration checks out, so a rerun renders only missing clips.
- **Disk pre-check and ETA**: before starting, proxy/mezzanine/clip space is reserved based on source duration and the job fails immediately if short; the status file carries `elapsed_seconds` and `eta_seconds`.
- **Two-tier screening**: candidates are tagged `focus` (rule peaks / detection changes / ball trajectory) and `probe` (periodic windows / back-fill); only `focus` and windows with football evidence enter source probing and semantic review, the rest fill in by budget, and unreviewed windows have their selection score capped at 0.30.
- **Adaptive windows**: window length follows the activity curve (a 3-second action is not stretched into 16 seconds), still bounded by `window_seconds`.
- **Optional mezzanine**: `--mezzanine auto|always|never`. A mezzanine is a whole-reel cost and only worth it for repeated output or a fixed spec; by default only an existing mezzanine is reused, never generated proactively.
- **Motion effects**: disable with `--no-motion`. Fixed-camera push/pull/pan is matched automatically to clip type (the EFFECTS table in `football/motion.py`); `zoompan` crops from the source resolution straight to the delivery size with no added borders; 15–20% of the frame edge is cropped and render time rises about 20%; unreviewed clips get no styling.
- Upload, queue, progress, stage-level cache recovery, stop requests, reports and preview.
- Explicit degradation reports when models fail; no forcing clips when static footage shows no signal or the model finds no events.

## Usage Boundaries

- Accuracy has not yet been validated on the user's real football footage. Synthetic tests can only validate the engineering chain.
- Input is flat video in MP4/MOV/MKV/AVI/M4V/WEBM/MTS; raw formats such as Insta360 INSV and 360° auto-framing are not implemented.
- Whole-reel detection runs on a proxy capped at 960 px on the long edge; candidate probing returns to the source, but generic YOLO weights are still used, so 4K footage may only cover part of the patches and distant small balls can still be missed.
- Semantic analysis uses 8/16 ordered frames, not a dense raw-video action model. Windows default to 16 seconds, periods to 30 seconds, and time gaps get extra windows; 100% candidate time coverage does not mean 100% event recall.
- No automatic goal calibration, ball-speed estimation, goal confirmation, personal identification or long-term multi-person identity tracking.
- Boundaries are a model suggestion plus 1 second of context; when the model is unavailable the activity window is kept; over-long clips are limited using the action center / rule key moment as an anchor, and a standalone per-frame action-boundary model is not implemented.
- The `personal` preference is passed to the video model and does not mean identity recognition; a fixed camera still processes the whole pitch.
- The target duration is an upper bound; when complete windows exceed the budget there may be no selectable segments. A target of 60 seconds or more is recommended for a first run.
- Completed stages and successfully reviewed candidates are resumable; after an interruption during detection that stage reruns, and after an interruption during rendering the render reruns.
- Stop requests take effect at stage/candidate-window boundaries; proxy generation, rule scanning and a single render may need to finish first.
- Do not start multiple service instances or run multiple CLI processes against the same result directory; after an abnormal shutdown, confirm the old process has exited before resuming.
- Passing items in the validation report cover full decode, duration, audio track and sampled quality — they are not the same as detected perceptual audio-video sync or a subjective quality score.
- Semantic review is limited by `review_budget` (default 60 windows). Windows outside the budget are selected in degraded form based on rule activity only, and `budget.review_skipped` in the report states how many.
- The mezzanine is not generated automatically for "one-off output": cutting a 2-minute reel from 28 minutes of source is faster directly from the source, because a mezzanine processes the whole reel. One side decodes + scales + encodes 28 minutes, the other 2 minutes; the previous version's automatic mezzanine was a design error and is now optional.

## Command Line

Run in the project root; quote paths that contain spaces:

```powershell
.\.venv\Scripts\python.exe -m football.cli --input "D:\footage\match.mp4" --out "data\my-match" --mode sideline --target 120
.\.venv\Scripts\python.exe -m football.cli --input "D:\footage\first-person.mp4" --out "data\first-person" --mode pov --target 120
# 4K source: deliver at 1080p, use NVENC when a GPU is available
.\.venv\Scripts\python.exe -m football.cli --input "D:\footage\4k.mp4" --out "data\4k-highlights" --delivery 1080p --encoder auto
```

Repeating the same command reuses the cache. Since 0.4 the cache invalidates per stage: changing only selection parameters such as `--target` keeps detection and semantic-review results and resumes automatically from the selection stage; changing analysis parameters (mode, detection frame rate, window, review budget, etc.) reruns analysis and everything downstream; only **changing the source file** requires a new output directory. Stage grouping is defined by `ANALYSIS_CONFIG / SELECTION_CONFIG / RENDER_CONFIG` in `football/pipeline.py`. If a direct CLI run finds a `cancel.request`, confirm the old process has exited and then delete that request file.

Advanced parameters: use `--config settings.json` with the fields `mode, target_seconds, preference, detection_fps, scan_stride, window_seconds, min_seconds, max_seconds, fps, delivery, encoder, mezzanine, review_budget, review_batch, unverified_min_activity, quality_check, transitions, motion_effects, normalize_audio, title, subtitle, branding, bgm, bgm_level`. Equivalent CLI flags: `--delivery`, `--encoder`, `--mezzanine`, `--review-budget`, `--no-quality`, `--no-transitions`, `--no-motion`. The config file takes precedence over other CLI parameters, and value ranges are validated by the program. See `Config` in `football/pipeline.py`. `max_seconds` defaults to 20 seconds and limits the length of a single selected clip; merging adjacent windows also respects this cap.

## Output

```text
data/<job-id>/
  source_001.mp4      Copy of the uploaded footage (source_002… for multiple sources, up to 8)
  request.json        Original filenames and input paths (sources is the source list)
  config.json         UI job configuration
  status.json         Status and progress (incl. elapsed_seconds / eta_seconds)
  sources.json        Filename, duration, dimensions and virtual-timeline offset per source
  manifest.json       Stage-grouped signatures: input/analysis/selection/render
  input.json          Aggregated media metadata (duration is the sum of all sources)
  src_001/            One working directory per source (same structure for a single source)
    proxy.mp4           Analysis proxy for that source
    signals.json        Rule signals
    detections.json     Object detection
    ball_refinement.json Source-slice probe
    reviews.json        Semantic review
    goals.json          Goal area and goal anchors (optional)
    events.json         Candidates for that source (real time)
  events.json         Aggregated candidates (with source_index and virtual_start/virtual_end)
  timeline.json/csv   Unified cross-source selection: start/end are virtual time, real_start/real_end are real time in that source
  mezzanine.mp4       Delivery mezzanine (single source + --mezzanine always only)
  clips/001.mp4       Individual clips (in timeline order, possibly from different sources)
  clips/001.json      Clip encoding spec (basis for checkpoint reuse)
  highlight.mp4       Validated reel (absent when there are no clips)
  report.json         Results, timings, degradations and current limits (incl. sources and shared_review_audit)
  run.log             Process log for UI jobs
```

## Share-Grade Output Spec

The reel must match how platforms interpret video by default, or it will look washed out and off-color:

| Item | Value | Reason |
|---|---|---|
| Color range | `limited` (tv) | Phone sources are often `yuvj420p` (full); platforms play as limited, so full comes out washed out |
| Color space | BT.709 explicitly tagged | Otherwise the VUI is missing and every player guesses |
| Audio | AAC 192 kbps / 48 kHz / stereo | 128k is clearly insufficient for sports scenes (cheering, impacts) |
| Resolution / frame rate | ≤ 1080p / 30fps | Sharing-platform friendly, controllable size |
| Container | MP4 + faststart | Playable while downloading |

`media.describe` decides full range by whether `pix_fmt` starts with `yuvj`; rendering appends `scale=in_range=full:out_range=limited`. QC reference frames do the same `_to_limited()` so a color-convention mismatch doesn't drag PSNR down.

## Vertical 9:16 Framing

`--delivery vertical` (choose "vertical 9:16" in the UI): **crops** from landscape footage rather than adding borders, snapping output to 1080×1920 / 720×1280 / 540×960 according to source capability, with upscaling capped at 1.5× (the vertical crop is only 9/16 of the source height, so hard upscaling blurs).

- The crop window (`media.crop_window`) keeps 9:16, about 1/3 of the source frame width, retaining the full pitch vertically
- Horizontal position follows the **average subject position** in that clip (centers of detected person/ball boxes, `_crop_centers`) rather than dead center — centering a wide football shot crops away the attacking side
- Framing is fixed within a clip (no per-frame following), so the image doesn't wobble; the cost is that the subject may briefly leave frame during fast lateral movement
- QC reference frames are cropped the same way, otherwise the comparison misjudges; the threshold for that tier is lowered by another 1.0 dB

## Background Music

`bgm` selects an audio file and `bgm_level` (default −18 dB) sets its volume. It is mixed into the reel at the end:

- `-stream_loop -1` loops it across the whole reel + `-shortest`, so a 4-second BGM can cover 2 minutes
- `amix=inputs=2:duration=first:normalize=0` — **`normalize=0` is mandatory**, otherwise the original audio is attenuated by 6 dB per track count
- Mixing happens **after** title/end card assembly so the music runs through the title
- 1.5-second fade in/out at both ends

Ambient sound is the informational core of a sports highlight, so BGM sits low by default. Each segment is already loudness-normalized, so BGM does not change overall loudness noticeably (measured: −30 dB vs −6 dB differ by only 0.2 LU).

## Title and End Cards

When `title` is non-empty and `branding=True`, a 2.0-second title card is prepended and a 1.6-second end card appended:
generated purely with ffmpeg `lavfi color` + `drawtext`, with no external assets; the font is auto-detected (cards are skipped if none is found).
When the subtitle is left empty, a source summary is generated automatically.

Key points:
- In Windows font paths the drive colon must be escaped as `C\:/Windows/...`, and commas/colons/brackets in titles must be escaped too
- Cards must carry an `anullsrc` silent track, otherwise the assembled reel loses its audio track
- Cards are hard-cut onto the body (the cards carry their own fades) rather than going through xfade, to keep the duration accounting simple
- Card assembly must happen **before** full-decode validation, otherwise validation inspects the pre-assembly file

## Loudness and Timeline Contract

**Loudness**: each segment's audio is `loudnorm=I=-16:TP=-1.5:LRA=11` before assembly. Recording levels across sources can differ by more than ten dB, so per-segment normalization is what keeps the reel from jumping in volume; −16 LUFS also suits sharing platforms (which typically play at −14) with 2 dB of headroom. `normalize_audio` defaults to on.

**Timeline**: in `timeline.json`, `start/end` are virtual time (accumulated offsets with multiple sources) and `real_start/real_end` are real time within that source file. **Every produced clip path must carry the `real_*` values** (handled uniformly by `selection._with_real`), with a fallback conversion and out-of-range rejection on the render side — missing it makes multi-source jobs cut at completely wrong positions.

## Performance and Hardware Utilization

Review is the main bottleneck (47–70%), and two things were done about it:

1. **Format example + strict enum in the prompt**: the first-output format correctness rate went from 0% to 100%, eliminating the second model call for "format repair"
2. **Two batched review passes**: both the 8-frame coarse judgment and the 16-frame escalated review infer in batches of `review_batch` (default 4). The GPU idles heavily during single-sample per-token decoding (36 ms/token, independent of batch size); at batch=4 measured throughput is 3.8× with 5.4 GB VRAM

Measured on the same 23.8-minute source: total time 33.6 → 10.8 minutes, review 18.4 → 2.9 seconds per window.
Source probing was also changed to "one forward pass for all patches of a frame" instead of per-patch calls.

`review_batch` VRAM grows linearly with batch size: ≤4 recommended on a 12 GB card, 2 on an 8 GB card.

## Assembly and Transitions

Segments are joined with **xfade cross-dissolves** (adaptive 0.12–0.22 s): the previous segment fades out while the next fades in, with no black flash.
The duration is chosen from the visual difference of adjacent clips: 0.22 s for the same scene, 0.12 s for a camera change.
- Reel duration = sum of segments − sum of transitions; `validation.transition_plan` records each duration and `join` records `xfade` or `concat`
- Audio uses `acrossfade` over the same overlap
- When a segment is shorter than 3× the transition duration it falls back to a hard cut; a failed cross-dissolve also falls back and writes a warning
- `--no-transitions` disables transitions and falls back to hard cuts (duration equals the sum of segments)

## Multi-Source Merge

`--input` accepts several paths and merges them into one reel in the given order:

```powershell
# First and second half recorded separately, merged into a 3-minute reel
.\.venv\Scripts\python.exe -m football.cli --input "first-half.mp4" "second-half.mp4" --out "data\full-match" --target 180
```

How it works:
1. Each source runs the full analysis independently (signals → detection → probe → semantic review), with artifacts in its own `src_NNN/`
2. Candidates are aggregated onto one virtual timeline (the N-th source's virtual time = sum of preceding durations + its real time)
3. Cross-source ranking, deduplication and duration-budget selection happen once; cut-point snapping uses **that source's own** activity curve
4. At render time each segment is cut from its own source file by `real_start/real_end` and output to one common spec

Spec unification rule (`pipeline.unified_plan`): take the **smallest** width and height across the sources' delivery plans so no source is upscaled; letterbox when the aspect ratio differs by more than 3%, never stretch. Multi-source jobs do not use a mezzanine (a mezzanine only corresponds to a single source).

## Environment and Installation

This machine already has Python 3.13, CUDA PyTorch and the model weights; the application dependencies were installed this round. Models load only from `models/yolo11s.pt` and `models/qwen3-vl-2b/`, and the semantic model is forbidden from downloading online.

For a new environment install the PyTorch build matching your driver first, then the application and model dependencies. `requirements-lock.txt` is a snapshot of this machine's validated environment including CUDA packages — not a guarantee of cross-machine installation. Licenses of models and third-party components must be checked before distribution, and the installer does not include models by default.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip install -r prototype/requirements-models.txt
```

## Validation

```powershell
# Technical self-check: independent re-decode measurement, single-file HTML report
.\.venv\Scripts\python.exe -m tools.technical_check --input footage.mp4 --out tmp/techcheck --target 30
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_app.py -v
# Offline regressions without starting an HTTP service (skips upload-worker tests)
.\.venv\Scripts\python.exe -m tests.run_offline
.\.venv\Scripts\python.exe prototype/selftest.py
.\.venv\Scripts\python.exe -m tests.smoke_models
.\.venv\Scripts\python.exe -m pip check
```

Automated tests cover parameter and model-response validation, static no-event footage, selection budget/dedup, source cut points, audio-track retention, missing audio track, variable frame rate, cancel/resume, caching and invalidation, the upload queue, corrupt-file recovery, cross-site request blocking, the file-access allowlist and video Range requests; they also cover delivery specs, disk pre-check, mezzanine generation and reuse, clip-level checkpoints, sampled quality, two-tier screening budget and adaptive windows (`tests/test_delivery.py`).

## Next: Validate on Real Footage

First validate short clips separately for fixed camera and first-person, checking `report.json` for degradations and coverage, `events.json` for first and escalated review evidence, and the reel's integrity; then handle a full match. Source probing and gap back-fill add time, and real accuracy and full-match speed still need measuring on real footage. Extra weights such as T-DEED/ActionFormer are not wired in yet.

## Code Structure

```
football/
  pipeline.py    Orchestration: Config, stage signatures, resume (the run entry)
  candidates.py  L2 decisions · candidate generation (rule peaks / periodic windows / detection changes / ball trajectory / gap back-fill, cluster review)
  selection.py   L2 decisions · selection orchestration (evidence-fusion scoring, valley cut-point snapping, overlap merging, NMS, duration budget, short-clip rhythm)
  goals.py       L1 geometry: fixed-camera goal-area estimation (temporal voting), ball-in-goal anchors
  models.py      L1 models: YOLO detection, source-slice probe, Qwen semantic review
  media.py       L1 media utils: probing, delivery specs, proxies, window decoding, frame reading (analysis side)
  render.py      L3 rendering: clip encoding, checkpoint reuse, cross-dissolve assembly, mezzanine, sampled QC
  motion.py      L3 motion effects: clip type → push/pull/pan mapping; filter generation and QC reference frames share the same math
  intervals.py   Time interval arithmetic
  cli.py / server.py / ui.html   CLI and web entry points
tools/benchmark.py  Accuracy benchmark: annotated event timestamps vs. the selection timeline (recall / false picks / boundary error)
benchmark/          Annotations and benchmark results (validation only, never used for training)
```

## Known Issues and Design Decisions

These are judgments that measurement overturned or corrected — read them before touching the related code.

### Quality and Audio

- **Full-range color must be converted to limited**. Phone footage is often `yuvj420p` (full range 0–255),
  and platforms interpreting it as limited play it washed out and low-contrast. `format=yuv420p` only changes the
  pixel format, **not the value range**; you must use `scale=in_range=full:out_range=limited` and explicitly tag
  `-color_range tv -colorspace bt709`.
- **`amix` requires `normalize=0`**, otherwise the original audio is attenuated by 6 dB per track count.
- **Loudness normalization uses single-pass `loudnorm`** to −16 LUFS: measured −35 → −17.3 LUFS with 9.3 LU of
  remaining dynamics, so cheers and whistles aren't flattened. `dynaudnorm` compresses far too hard (LRA 6.6) and is not used.
- **When the source has no audio, BGM must be the sole track**: the condition cannot be written as
  `if source_has_audio and bgm`, which would silently drop the music of a user who recorded silent video.

### Editing and Assembly

- **Title/end cards cannot be hard-cut**: the cards have a dark background (luminance ≈ 21) while the body is a bright
  pitch (≈ 60+), so concat produces a **40-level luminance jump** — the only seam visible to the naked eye in the whole reel.
  Use `xfade` so they genuinely overlap (0.9 s), with a separate 1.5 s fade-out on the card's side toward the body.
  Measured jump 39.9 → 3.2.
- **Card cross-fades shorten the reel**, so duration accounting must be calibrated with the **measured duration** returned
  by `attach_card`, not computed from the nominal card length (xfade's offset aligns to frames; two accumulations
  drift by 0.12 s).
- **Transition durations must be recorded per joint**: with varying lengths (0.08–0.22 s), a QC step that subtracts
  only an "average" drifts further with every segment (measured: 0.15 s of error dropped PSNR to 15 dB).
- **Motion is emphasis, not a default state**: giving all 17 segments motion (13–20% crop) tires the viewer and
  removes rhythm contrast. Target coverage **≤ 50%**: shots/saves/goal anchors always get it, ordinary clips only
  if they rank in the top 40% of the reel for a light move.
- **Climax segments get shorter transitions** (0.08 s, close to a hard cut) so the climax "pops";
  ordinary passages use a softening 0.12–0.22 s.
- **`zoompan` outputs at 25 fps by default and ignores input timestamps**; `fps=` must be passed explicitly,
  otherwise clip durations drift (measured: a 30 fps source was stretched 1.2×).
- **A 0.4-second cross-dissolve is too long for action clips**: the action is unreadable during the blend, and
  switches with large composition differences show ghosting. Measured convergence is 0.12–0.22 s (adaptive to frame difference).
- **Do not layer black fades inside segments**: stacked with a cross-dissolve it becomes "fade to black → black to
  bright → cross-dissolve again", more garish than a hard cut.
- **Very short clips (< 3× transition duration) fall back to hard cuts**, otherwise the overlap eats too much content.
- **The timeline must be written twice**: `start/end` is virtual time and `real_start/real_end` is real time in that
  source. Every path that back-fills or merges must carry `real_*`, otherwise multi-source jobs cut at completely
  wrong positions.

### Review and Budget

- **The prompt needs a format example + strict enum**: without them the first-output correctness rate measured 0%,
  always requiring a second "format repair" question — double the calls; with them, 0% → 100%.
- **Batched review yields 3.8× throughput**: the GPU idles heavily during single-sample per-token decoding
  (36 ms/token, independent of batch size). Both coarse and escalated review must be batched.
- **Sharing a review verdict within a cluster must be boundary-validated**: after converting the action into a member
  window it must overlap the original window by 60% or more to be shared, otherwise the result is fake clips
  where "the action isn't in the picture" (measured at 27% of a reel).
- **Anchor candidates should not be up-weighted**: goalmouth anchors measured a lower-than-average positive review
  rate, so giving them budget priority crowds out more promising candidates.

### Engineering and Caching

- **`media.py` and `render.py` must stay separate**: stage signatures group by file, and mixing them means
  "one line of render code changed → the entire analysis stage reruns" (measured: 33 minutes of wasted waiting).
- **ffmpeg does not error on out-of-range timelines**: it repeats the last frame or silently truncates, so durations
  must be clamped and validated by us.
- **Models load only from local paths; online downloads are forbidden**; when missing, degrade and write the reason
  into the report.
- **Unavailable GPU must be warned about**, never silently falling back to CPU — the `compute` section of
  `report.json` records the actual device per stage.
