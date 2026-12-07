# User Guide: Upload Footage, Get a Highlight Reel

[中文](使用指南.md) · **English**

For: automatically turning a full match recording (sideline fixed camera **or** first-person view) into a highlight reel.
No parameter picking, no timestamp marking — **upload and go**.

---

## 1. Three Steps to a Reel

1. Double-click `启动足球集锦.bat` and keep the black console window open
2. On **this computer**, open <http://127.0.0.1:8765> in a browser
3. Choose your video (multi-select allowed) → leave the shooting mode on "auto detect" → click "Start generating"

### Merging Several Sources into One Video

You can pick **multiple recordings** at once (up to 8). The tool will:

1. **Analyze each source independently** (signals, detection and AI review each run on their own)
2. Place all candidates on one **unified timeline** and sort them
3. Select across sources within the target duration and merge them into a single reel

This suits a match split into several files by the device, first and second halves recorded separately, or the same match shot from multiple cameras.

Notes:
- **Analysis time adds up** — two 25-minute sources need roughly 30–40 minutes, not 18
- Order follows your **selection order** (the order in which you multi-select in the file manager); for one match, select in playing order
- When sources differ in resolution, they are unified to the **smallest workable size**; large aspect-ratio differences get letterboxing (no stretching)
- Multi-source jobs do not use a mezzanine master (that is per single source); clips are cut straight from each source

Jobs queue automatically. The page shows five-stage progress (prepare / frame detection / AI review / edit & assembly / output validation), percentage, elapsed time and ETA. When finished you can play the reel inline — **clicking a row in the segment list starts playback at that segment** — or grab the file from `data/<job-id>/highlight.mp4`.

Editing options you can adjust before uploading (all have defaults; skip them if you're not sure):

| Option | What it does | Suggestion |
|---|---|---|
| Output spec | Auto / 1080p / 4K / source / vertical 9:16 | For Douyin or Channels pick **vertical 9:16**; 1080p is plenty for Moments |
| Analysis detail | Number of AI review windows (40/60/120) | For an important match choose "fine" — better coverage, roughly double the time |
| Max segment length | 5–120 seconds | Want a tighter rhythm? Lower it to 12–16 |
| Transitions | On / off | On by default: **cross-dissolve**, overlapped by 0.4 s rather than a black flash |
| Motion effects | On / off | On by default, matched automatically to the clip type (see below) |

Motion effects are the "cinematic feel" enhancement added in 0.7; the same style is never repeated across the whole reel:

| Clip type | Motion | Effect |
|---|---|---|
| Sustained attack `attack` | Slow push 1.00→1.22 | Moving in on the action, builds tension |
| Shot / save / goalmouth anchor | Punch-in 1.08→1.25 | Completed in the first 40% of frames, strong impact |
| Dribble `dribble` | Pan 1.15× | Alternating left/right, follows the run |
| Passing `pass` | Slow pull 1.20→1.05 | Pulls back to set the scene |
| Celebration `celebration` | Pull out 1.25→1.00 | Releases the emotion |
| Tackle `tackle` | Light push 1.00→1.15 | Mild emphasis |
| Unreviewed clips | None | No styling of unconfirmed content |

Note: motion effects crop 15–20% off the frame edges and add about 20% render time. If you care more about the complete composition (e.g. seeing the whole pitch), turn them off.

**Time reference** (measured on a local RTX 4070): a 25–30 minute match produces a reel in about 17–18 minutes, mostly spent on AI semantic review. No need to watch it — just minimize the window.

---

## 2. Both Shooting Styles Work, With Requirements

| Style | How to do it right | What the tool detects automatically |
|---|---|---|
| **Sideline fixed camera** | Phone/camera on a **fixed spot** (tripod, fence), do not move it during the match | Recognized as fixed camera; uses whole-pitch activity plus goal-direction cues to find attacks |
| **First-person** | Head or chest mount worn steady, play normally | Recognized as first-person; judges by shake plus your own involvement |

Detection relies on camera displacement (measured: fixed-camera displacement ≈ 0, which separates the two reliably). **The worst case is "semi-fixed"**: mounted but often nudged by hand — it may be classified as first-person and hurt selection quality. Set it up and leave it alone.

Shooting tips:

- **Record the whole match continuously** rather than stopping and restarting (you can still upload in parts — one job per segment)
- 360 cameras (Insta360 etc.): first **export to flat video** (MP4) in the official app; the raw INSV format is not yet supported
- Vertical, 4K and high-bitrate footage can be uploaded directly — the tool downscales to 1080p delivery, no manual transcoding needed

---

## 3. Want to Adjust the Reel? Seconds to Redo, No Re-Analysis

Since 0.5 the cache works per stage: **detection and semantic review (the expensive part) are kept**, so changing only selection parameters re-produces a reel in seconds.

You can re-upload from the page with a different duration, but the command line (run in the project root) is faster:

```powershell
# 120 seconds feels too long, switch to 60 — new reel in about a minute
.\.venv\Scripts\python.exe -m football.cli --input "path/to/original.mp4" --out "data\the-same-job-dir" --mode auto --target 60
```

| What you change | What reruns | Approximate time |
|---|---|---|
| Target duration `--target` | Selection + render only | < 1 minute |
| Preference in `--config` | Review + selection + render | ~10 minutes |
| Shooting mode `--mode` | All analysis | ~17 minutes for a full match |
| A different video file | Must use a **new** output directory | ~17 minutes for a full match |

---

## 4. Reading the Results

Each job directory `data/<job-id>/` contains:

| File | Purpose |
|---|---|
| `highlight.mp4` | **The reel**, watch it directly |
| `timeline.csv` | Start/end time, type (attack/dribble/pass…), score per segment; opens in Excel |
| `report.json` | Technical report: candidate count, review count, degradation warnings, quality checks |
| `goals.json` | Goal area and goal anchors (only with a fixed camera and a detected goal) |
| `intro.mp4` / `outro.mp4` | Title and end cards (only when a title is set) |
| `clips/` | Every individual clip, for your own re-editing |

The `event` column in `timeline.csv`: `attack` = sustained attack, `dribble` = dribbling run, `pass` = passing move, `shot/save` = shot/save, `unverified_activity` = high activity but not AI-confirmed (score capped at 0.3, ordered after confirmed clips).

---

## 5. Quality Boundaries (Straight Talk)

- **"Highlight" is voted by three parties**: rule signals + YOLO detection + Qwen semantic review. If the model says it isn't exciting, no clip is forced — fewer, better picks. So reels lean "safe" and may miss some unobvious good plays.
- The default AI review budget is 60 windows: for a 25–30 minute match that covers roughly the most suspicious quarter of the time, the rest is filled in by rule-based activity. For broader coverage raise `review_budget` to 120 via `--config` (roughly double the time).
- Not yet possible: confirming goals (no goal-geometry decision), "only my shots", 360° auto-framing, vertical short-video layouts.
- First-person auto-detection is backed by synthetic-footage tests; selection quality on real first-person footage has not been validated over full matches — for your first run, watch the reel and tell me what looks wrong.

---

## 6. FAQ

**The page won't open?** Check that the black console window is still running; the service only works on this computer (another computer's `127.0.0.1` won't find it).

**Stuck in the queue after uploading?** Only one heavy job runs at a time (to protect VRAM); the next one starts automatically.

**What if it's interrupted?** The page offers a resume button; from the command line just rerun the same command — completed analysis stages are not recomputed.

**How much disk space?** Source copy + proxy + reel, roughly 1.5–2× the source size; insufficient space is reported clearly before starting, never halfway through.

**A segment I know was exciting isn't in the reel?** Note the rough timestamp and tell me. Likely causes: the review budget never reached it (raise `review_budget`), the model judged it `none` (the conflict-review threshold needs tuning), or the segment's activity was low (an unobvious good play — a current capability limit).
