#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_highlight.py —— 足球视频自动集锦（v2：区分「场边广角」和「第一视角」两种拍法）

两种模式用完全不同的信号，这是可靠性的关键：

  场边广角（固定机位）
    · 背景建模（EMA）→ 前景占比 = 画面里有多少人在动
    · 前景变化率 = 攻防节奏
    · 可选 --roi 指定球门区域：球门区有人有球 = 危险
    · 音频瞬态（踢球声、哨声、喊声）
    注意：固定机位下"帧差"几乎全是球员，直接当运动分会让所有时刻都像精彩时刻，
    必须用「前景占画面比例」而不是「帧差总量」。

  第一视角（POV / 头戴胸前）
    · 镜头一直在动，帧差恒定很高 → 运动通道完全失效
    · 取而代之：抖动能量（高频分量）= 冲刺、急停、对抗
    · 音频瞬态权重最高
    · 长时间低分（走路、站着）= 无效时间，直接丢弃

用法：
  python auto_highlight.py --input game.mp4 --mode auto --review
  python auto_highlight.py --input game.mp4 --mode sideline --roi 0.55,0.2,0.45,0.6
  python auto_highlight.py --input game.mp4 --mode pov
  python auto_highlight.py --input game.mp4 --from-csv selected.csv

只依赖：ffmpeg + numpy。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass

import numpy as np

ALGO_VERSION = "2.2"  # 算法版本，写进 run_meta.json 便于回溯
SR = 16000            # 音频采样率
AUDIO_HOP = 160       # 10ms
VIDEO_FPS = 5         # 画面分析帧率
VIDEO_W, VIDEO_H = 160, 90
GRID = 0.1            # 统一打分时间网格（秒）


# ----------------------------------------------------------------------------- 基础工具
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    sys.exit("未找到 ffmpeg。请安装 ffmpeg 并加入 PATH，或：pip install imageio-ffmpeg")


def probe_duration(ffmpeg: str, path: str) -> float:
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = (p.stderr or "") + (p.stdout or "")
    i = txt.find("Duration: ")
    if i < 0:
        return 0.0
    try:
        h, m, s = txt[i + 10: i + 21].split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return 0.0


def has_audio(ffmpeg: str, path: str) -> bool:
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return "Audio:" in (p.stderr or "")


def norm(v: np.ndarray) -> np.ndarray:
    """中位数/95 分位归一化，抗离群，输出 0~3。"""
    if len(v) == 0:
        return v
    med = float(np.median(v))
    hi = float(np.percentile(v, 95)) - med
    return np.clip((v - med) / (hi + 1e-9), 0.0, 3.0)


def movmean(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    ker = np.ones(k, dtype=np.float32) / k
    return np.convolve(x, ker, mode="same")


# ----------------------------------------------------------------------------- 音频
def audio_scores(ffmpeg: str, path: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """返回 (时间轴, 音频精彩度, 是否有音轨)。"""
    if not has_audio(ffmpeg, path):
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), False

    cmd = [ffmpeg, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunk = SR * 30
    rms_parts, total = [], 0
    carry = np.zeros(0, dtype=np.float32)
    while True:
        raw = proc.stdout.read(chunk * 2)
        if not raw:
            break
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        x = np.concatenate([carry, x])
        n = len(x) // AUDIO_HOP
        if n == 0:
            carry = x
            continue
        rms_parts.append(np.sqrt(np.mean(x[: n * AUDIO_HOP].reshape(n, AUDIO_HOP) ** 2, axis=1) + 1e-12))
        carry = x[n * AUDIO_HOP:]
        total += n * AUDIO_HOP
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError("音频解码失败，请检查源文件和 FFmpeg")
    if not rms_parts:
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), False

    rms = np.concatenate(rms_parts).astype(np.float32)
    # 瞬态：RMS 正向差分。踢球/哨声/喊叫都是能量突变
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    onset = movmean(onset, 3)
    score = 0.6 * norm(rms) + 0.9 * norm(onset)
    t = np.arange(len(score), dtype=np.float32) * (AUDIO_HOP / SR)
    return t, score.astype(np.float32), True


# ----------------------------------------------------------------------------- 画面
@dataclass
class VideoSignals:
    t: np.ndarray
    diff: np.ndarray      # 相邻帧平均绝对差（全画面）
    fg: np.ndarray        # 前景占比（相对 EMA 背景）
    fg_roi: np.ndarray    # ROI 内前景占比（没给 ROI 时全 0）
    shift: np.ndarray     # 全局位移（像素，按 160 宽基准）
    shake: np.ndarray     # 抖动高频分量
    has_roi: bool = False


def _phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """相位相关估计帧间平移（像素）。a/b 是同一尺寸的 float32 灰度图。"""
    fa = np.fft.rfft2(a - a.mean())
    fb = np.fft.rfft2(b - b.mean())
    R = fa * np.conj(fb)
    R /= (np.abs(R) + 1e-8)
    r = np.fft.irfft2(R, s=a.shape).real
    idx = int(np.argmax(r))
    dy, dx = divmod(idx, a.shape[1])
    h, w = a.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dx), float(dy)


def analyze_video(ffmpeg: str, path: str, roi: tuple[float, float, float, float] | None
                  ) -> VideoSignals:
    cmd = [ffmpeg, "-v", "error", "-i", path, "-an",
           "-vf", f"fps={VIDEO_FPS},scale={VIDEO_W}:{VIDEO_H},format=gray",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fsize = VIDEO_W * VIDEO_H

    if roi:
        x0 = int(np.clip(roi[0], 0, 1) * VIDEO_W)
        y0 = int(np.clip(roi[1], 0, 1) * VIDEO_H)
        x1 = min(VIDEO_W, x0 + max(1, int(np.clip(roi[2], 0, 1) * VIDEO_W)))
        y1 = min(VIDEO_H, y0 + max(1, int(np.clip(roi[3], 0, 1) * VIDEO_H)))
        roi_slice = np.s_[y0:y1, x0:x1]
    else:
        roi_slice = None

    prev = None
    bg = None
    diff_l, fg_l, fg_roi_l, shift_l = [], [], [], []
    buf = b""
    alpha = 0.02          # 背景更新速度：越小越"记得"没人的样子

    while True:
        raw = proc.stdout.read(fsize * 50)
        if not raw:
            break
        buf += raw
        n = len(buf) // fsize
        if n == 0:
            continue
        frames = np.frombuffer(buf[: n * fsize], dtype=np.uint8).reshape(n, VIDEO_H, VIDEO_W)
        buf = buf[n * fsize:]

        if prev is None:
            bg = frames[0].astype(np.float32)
            prev = frames[0]
            # 首帧由下面循环处理一次，避免多出一个样本造成时间偏移。

        for f in frames:
            f32 = f.astype(np.float32)
            diff_l.append(float(np.mean(np.abs(f32 - prev.astype(np.float32)))))
            mask = np.abs(f32 - bg) > 22.0
            fg_l.append(float(mask.mean()))
            fg_roi_l.append(float(mask[roi_slice].mean()) if roi_slice is not None else 0.0)
            dx, dy = _phase_shift(prev.astype(np.float32), f32)
            shift_l.append(abs(dx) + abs(dy))
            bg += alpha * (f32 - bg)
            prev = f
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError("画面解码失败，请检查源文件和 FFmpeg")

    if not diff_l:
        sys.exit("画面解码失败。")

    diff = np.asarray(diff_l, dtype=np.float32)
    fg = np.asarray(fg_l, dtype=np.float32)
    fg_roi = np.asarray(fg_roi_l, dtype=np.float32)
    shift = np.asarray(shift_l, dtype=np.float32)
    # 抖动 = 帧差里去掉 1 秒级别的缓慢变化后剩下的高频部分
    shake = np.abs(diff - movmean(diff, VIDEO_FPS))
    t = np.arange(len(diff), dtype=np.float32) / VIDEO_FPS
    return VideoSignals(t, diff, fg, fg_roi, shift, shake.astype(np.float32), roi is not None)


def detect_mode(vs: VideoSignals) -> tuple[str, float]:
    """按全局位移判断：固定机位位移极小，手持/头戴位移明显。返回 (模式, 位移占画面宽度比例)。"""
    med = float(np.median(vs.shift))
    ratio = med / VIDEO_W
    return ("sideline" if ratio < 0.004 else "pov"), ratio


# ----------------------------------------------------------------------------- 选段
@dataclass
class Clip:
    start: float
    end: float
    peak: float
    audio: float
    motion: float
    score: float
    mode: str = ""


def load_extra_score(path: str) -> tuple[np.ndarray, np.ndarray]:
    """读取外部模型打分（CSV：t,score）。用于接入球检测等模型算出的危险度曲线。"""
    ts, ss = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["t"]))
            ss.append(float(row["score"]))
    order = np.argsort(ts)
    return np.asarray(ts, dtype=np.float32)[order], np.asarray(ss, dtype=np.float32)[order]


def build_score(mode: str, vs: VideoSignals, ta, sa, w_audio: float,
                extra: tuple[np.ndarray, np.ndarray, float] | None = None) -> np.ndarray:
    """把各通道对齐到 0.1s 网格并融合。"""
    dur = max(float(ta[-1]) if len(ta) else 0.0,
              float(vs.t[-1]) if len(vs.t) else 0.0)
    grid = np.arange(0, dur + GRID, GRID, dtype=np.float32)

    a = np.interp(grid, ta, sa)
    fg = np.interp(grid, vs.t, vs.fg)
    fg_roi = np.interp(grid, vs.t, vs.fg_roi)
    diff = np.interp(grid, vs.t, vs.diff)
    shake = np.interp(grid, vs.t, vs.shake)

    if mode == "sideline":
        # 固定机位：看"画面里活动区域有多大 / 变化多剧烈 / 球门区有没有人"
        fg_change = np.abs(np.diff(fg, prepend=fg[0]))
        fg_change = movmean(fg_change, 5)
        s = 0.55 * norm(fg) + 0.35 * norm(fg_change)
        if vs.has_roi:
            s = s + 0.85 * norm(fg_roi)
        s = w_audio * norm(a) + s
    else:
        # POV：运动总量没有意义，看抖动和突变
        s = w_audio * norm(a) + 0.55 * norm(shake) + 0.25 * norm(diff)

    if extra is not None:
        te, se, we = extra
        if len(te) > 0:
            s = s + we * norm(np.interp(grid, te, se))

    return movmean(s.astype(np.float32), 10)   # 1 秒平滑


def pick_clips(grid: np.ndarray, score: np.ndarray, duration: float,
               pre: float, post: float, min_gap: float, top: int,
               max_total: float, threshold_pct: float, mode: str) -> list[Clip]:
    if score.max() <= 0:
        return []
    thr = float(np.percentile(score, threshold_pct))
    idx = np.where((score[1:-1] >= thr) &
                   (score[1:-1] >= score[:-2]) &
                   (score[1:-1] >= score[2:]))[0] + 1
    peaks = sorted(idx.tolist(), key=lambda i: -score[i])
    if not peaks:
        peaks = [int(np.argmax(score))]

    chosen: list[int] = []
    for i in peaks:
        if all(abs(grid[i] - grid[j]) >= min_gap for j in chosen):
            chosen.append(i)

    clips: list[Clip] = []
    for i in chosen:
        t = float(grid[i])
        s, e = max(0.0, t - pre), min(duration, t + post)
        if e - s >= 1.0:
            clips.append(Clip(s, e, t, 0.0, 0.0, float(score[i]), mode))

    clips.sort(key=lambda c: -c.score)
    picked, total = [], 0.0
    for c in clips:
        if len(picked) >= top:
            break
        if max_total > 0 and total + (c.end - c.start) > max_total:
            continue
        if any(not (c.end <= p.start or c.start >= p.end) for p in picked):
            continue
        picked.append(c)
        total += c.end - c.start
    picked.sort(key=lambda c: c.start)
    return picked


# ----------------------------------------------------------------------------- 输出
def read_clips_csv(path: str) -> list[Clip]:
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out.append(Clip(float(row["start"]), float(row["end"]),
                            float(row.get("peak") or 0), float(row.get("audio") or 0),
                            float(row.get("motion") or 0), float(row.get("score") or 0),
                            row.get("mode") or ""))
    out.sort(key=lambda c: c.start)
    return out


def make_contact_sheet(ffmpeg: str, src: str, clips: list[Clip], outdir: str,
                       cols: int = 5) -> str | None:
    """给每个候选抽一帧，拼成一张预览图，方便人工快速筛选。"""
    if not clips:
        return None
    tdir = os.path.join(outdir, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    made = 0
    for i, c in enumerate(clips, 1):
        p = os.path.join(tdir, f"t{i:03d}.jpg")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-ss", f"{max(0.0, c.peak - 0.5):.2f}",
                        "-i", src, "-frames:v", "1", "-vf", "scale=320:-2", p])
        if os.path.exists(p):
            made += 1
    if made == 0:
        return None
    cols = max(1, min(cols, made))
    rows = (made + cols - 1) // cols
    # tile 需要正好填满格子，不足的用最后一张补
    for k in range(made + 1, cols * rows + 1):
        shutil.copy(os.path.join(tdir, f"t{made:03d}.jpg"), os.path.join(tdir, f"t{k:03d}.jpg"))
    sheet = os.path.join(outdir, "candidates_sheet.jpg")
    subprocess.run([ffmpeg, "-y", "-v", "error", "-i", os.path.join(tdir, "t%03d.jpg"),
                    "-vf", f"tile={cols}x{rows}", "-frames:v", "1", sheet])
    for k in range(made + 1, cols * rows + 1):
        try:
            os.remove(os.path.join(tdir, f"t{k:03d}.jpg"))
        except OSError:
            pass
    return sheet if os.path.exists(sheet) else None


def probe_info(ffmpeg: str, path: str) -> tuple[int, int, float]:
    """取源视频的宽高和帧率，用于把所有片段归一化到同一规格。"""
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = (p.stderr or "") + (p.stdout or "")
    m = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1280, 720)
    # 手机竖拍的显示旋转：ffmpeg 解码时会自动旋转，这里要把宽高换过来
    rot = re.search(r"rotation of (-?\d+(?:\.\d+)?) degrees", txt)
    if rot and abs(float(rot.group(1))) % 180 == 90:
        w, h = h, w
    fm = re.search(r"([\d.]+) fps", txt) or re.search(r"([\d.]+) tbr", txt)
    fps = float(fm.group(1)) if fm else 30.0
    return w - w % 2, h - h % 2, max(1.0, fps)


def refine_clips(clips: list[Clip], vs: VideoSignals, mode: str,
                 min_len: float = 3.0, max_len: float = 20.0,
                 search: float = 2.0) -> list[Clip]:
    """把切点吸附到活动量最低的位置：不把动作拦腰截断，也不切在鼓点上。"""
    act = vs.fg if mode == "sideline" else vs.diff
    if len(act) < 3 or not clips:
        return clips
    act_s = movmean(act.astype(np.float32), VIDEO_FPS)      # 1 秒平滑
    t = vs.t

    def low_point(t0: float, direction: int) -> float:
        lo, hi = t0 - search * (direction < 0), t0 + search * (direction > 0)
        lo, hi = max(0.0, min(lo, hi)), max(0.0, max(lo, hi))
        i0, i1 = int(lo * VIDEO_FPS), min(len(act_s) - 1, int(hi * VIDEO_FPS))
        if i1 - i0 < 2:
            return t0
        seg = act_s[i0:i1 + 1]
        k = int(np.argmin(seg)) if direction < 0 else int(np.argmin(seg)) + 0
        # 往回找时取"最后一个低点"，往后找时取"第一个低点"
        idx = i0 + (len(seg) - 1 - int(np.argmin(seg[::-1])) if direction < 0 else k)
        if act_s[idx] > 0.75 * act_s[min(len(act_s) - 1, max(0, int(t0 * VIDEO_FPS)))]:
            return t0
        return float(t[idx])

    out = []
    for c in clips:
        s = low_point(c.start, -1)
        e = low_point(c.end, +1)
        # 约束长度
        if e - s < min_len:
            mid = (s + e) / 2
            s, e = mid - min_len / 2, mid + min_len / 2
        if e - s > max_len:
            mid = (s + e) / 2
            s, e = mid - max_len / 2, mid + max_len / 2
        s = max(0.0, s)
        out.append(Clip(s, e, c.peak, c.audio, c.motion, c.score, c.mode))
    # 吸附后可能产生重叠，合并
    out.sort(key=lambda c: c.start)
    merged: list[Clip] = []
    for c in out:
        if merged and c.start <= merged[-1].end:
            merged[-1].end = max(merged[-1].end, c.end)
            merged[-1].score = max(merged[-1].score, c.score)
        else:
            merged.append(c)
    return merged


def _build_graph(clips: list[Clip], W: int, H: int, fps: float,
                 has_audio: bool, xfade: float) -> tuple[str, float, bool]:
    """构造 trim → 归一化 → concat/xfade 的滤镜图。"""
    parts: list[str] = []
    labels: list[str] = []

    # 统一规格：帧率、分辨率、SAR、像素格式全部对齐，否则 concat/xfade 会花屏或音画不同步
    for i, c in enumerate(clips):
        d = c.end - c.start
        parts.append(
            f"[0:v]trim=start={c.start:.3f}:end={c.end:.3f},setpts=PTS-STARTPTS,"
            f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=decrease,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]"
        )
        if has_audio:
            fo = max(0.0, d - 0.03)   # 30ms 淡出，消除切点爆音
            parts.append(
                f"[0:a]atrim=start={c.start:.3f}:end={c.end:.3f},asetpts=PTS-STARTPTS,"
                f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"afade=t=in:st=0:d=0.03,afade=t=out:st={fo:.3f}:d=0.03[a{i}]"
            )
            labels.append(f"[v{i}][a{i}]")
        else:
            labels.append(f"[v{i}]")

    use_xfade = (xfade > 0 and len(clips) > 1
                 and all((c.end - c.start) > xfade + 0.3 for c in clips))

    if use_xfade:
        cur_v, cur_a = "[v0]", "[a0]"
        offset = (clips[0].end - clips[0].start) - xfade
        for i in range(1, len(clips)):
            nv = f"[xv{i}]"
            parts.append(f"{cur_v}[v{i}]xfade=transition=fade:duration={xfade:.3f}:offset={offset:.3f}{nv}")
            cur_v = nv
            if has_audio:
                na = f"[xa{i}]"
                parts.append(f"{cur_a}[a{i}]acrossfade=d={xfade:.3f}:c1=tri:c2=tri{na}")
                cur_a = na
            offset += (clips[i].end - clips[i].start) - xfade
        graph = ";".join(parts) + f";{cur_v}null[vo]" + (f";{cur_a}anull[ao]" if has_audio else "")
        expected = sum(c.end - c.start for c in clips) - xfade * (len(clips) - 1)
    else:
        n_a = 1 if has_audio else 0
        graph = (";".join(parts) + ";" + "".join(labels) +
                 f"concat=n={len(clips)}:v=1:a={n_a}[vo]" + ("[ao]" if has_audio else ""))
        expected = sum(c.end - c.start for c in clips)
    return graph, expected, use_xfade


def _encode(ffmpeg: str, src: str, graph: str, out: str, fps: float, has_audio: bool,
            encoder: str = "x264") -> None:
    if encoder == "nvenc":
        vcodec = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"]
    else:
        vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    cmd = [ffmpeg, "-y", "-v", "warning", "-stats", "-i", src,
           "-filter_complex", graph, "-map", "[vo]"] + \
          (["-map", "[ao]"] if has_audio else []) + vcodec + ["-r", f"{fps}",
                                                             "-movflags", "+faststart"]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd.append(out)
    subprocess.run(cmd, check=False)


def render(ffmpeg: str, src: str, clips: list[Clip], out: str,
           fps: float = 30.0, has_audio: bool = True, xfade: float = 0.0,
           encoder: str = "x264") -> float:
    """精确剪切 + 拼接。返回预期时长（秒），便于事后校验。"""
    if not clips:
        print("没有候选片段，跳过渲染。")
        return 0.0

    W, H, src_fps = probe_info(ffmpeg, src)
    fps = fps or src_fps
    graph, expected, use_xfade = _build_graph(clips, W, H, fps, has_audio, xfade)

    print(f"\n▶ 渲染 {len(clips)} 段 → {out}"
          f"{'（交叉淡入 %.2fs）' % xfade if use_xfade else ''}")

    # Windows 命令行长度上限约 32k：片段太多时按批编码，再用 concat 无损拼接
    if len(graph) > 18000:
        if use_xfade:
            print("  ⚠ 片段过多，批处理模式下降级为硬切（跨批次的淡入无法保证）")
            xfade = 0.0
        tmpdir = tempfile.mkdtemp(prefix="ah_batch_")
        batch = 16
        files, exp = [], 0.0
        try:
            for bi in range(0, len(clips), batch):
                sub = clips[bi:bi + batch]
                g, e, _ = _build_graph(sub, W, H, fps, has_audio, 0.0)
                p = os.path.join(tmpdir, f"part{bi // batch:03d}.mp4")
                _encode(ffmpeg, src, g, p, fps, has_audio, encoder)
                files.append(p)
                exp += e
            listfile = os.path.join(tmpdir, "list.txt")
            with open(listfile, "w", encoding="utf-8") as f:
                for p in files:
                    f.write("file '%s'\n" % p.replace("\\", "/"))
            cmd = [ffmpeg, "-y", "-v", "warning", "-f", "concat", "-safe", "0",
                   "-i", listfile, "-c", "copy", "-movflags", "+faststart", out]
            subprocess.run(cmd, check=False)
            expected = exp
            print(f"  （滤镜图过长，分 {len(files)} 批编码后无损拼接）")
        finally:
            for p in files:
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                os.remove(os.path.join(tmpdir, "list.txt"))
                os.rmdir(tmpdir)
            except OSError:
                pass
    else:
        _encode(ffmpeg, src, graph, out, fps, has_audio, encoder)

    actual = probe_duration(ffmpeg, out)
    if actual > 0:
        err = actual - expected
        flag = "PASS" if abs(err) <= max(0.3, 0.02 * expected) else "FAIL"
        print(f"  时长校验: 预期 {expected:.2f}s / 实际 {actual:.2f}s / 误差 {err:+.2f}s  [{flag}]")
    return expected


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description="足球视频自动集锦（场边广角 / 第一视角）")
    ap.add_argument("--input", required=True, help="输入视频")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--profile", default="", help="预设文件（profiles/ 下的名字或 .json 路径）")
    ap.add_argument("--mode", choices=["auto", "sideline", "pov"], default=None,
                    help="auto=自动判断；sideline=场边固定机位；pov=第一视角")
    ap.add_argument("--roi", default="", help="sideline 专用：球门区域 x,y,w,h（0~1 归一化）")
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--pre", type=float, default=None, help="峰值前秒数")
    ap.add_argument("--post", type=float, default=None, help="峰值后秒数")
    ap.add_argument("--min-gap", type=float, default=None)
    ap.add_argument("--max-total", type=float, default=None, help="集锦总长上限（秒），0=不限")
    ap.add_argument("--threshold-pct", type=float, default=None)
    ap.add_argument("--w-audio", type=float, default=None)
    ap.add_argument("--extra-score", default="", help="外部模型打分 CSV（列：t,score），如球检测算出的危险度曲线")
    ap.add_argument("--w-extra", type=float, default=None, help="外部打分的权重")
    ap.add_argument("--min-clip", type=float, default=None, help="片段最短时长（秒）")
    ap.add_argument("--max-clip", type=float, default=None, help="片段最长时长（秒）")
    ap.add_argument("--xfade", type=float, default=None, help="片段间交叉淡入时长（秒），0=硬切")
    ap.add_argument("--fps", type=float, default=None, help="输出帧率（统一到同一帧率避免拼接错乱）")
    ap.add_argument("--encoder", choices=["x264", "nvenc"], default="x264",
                    help="x264=CPU（默认，质量好）；nvenc=显卡硬件编码（快 2~3 倍）")
    ap.add_argument("--review", action="store_true", help="只出候选表，不渲染")
    ap.add_argument("--thumbs", action="store_true", help="额外生成候选预览拼图 candidates_sheet.jpg")
    ap.add_argument("--from-csv", help="跳过分析，按 CSV 渲染")
    ap.add_argument("--name", default="highlight.mp4")
    args = ap.parse_args()

    # ---- 预设加载：命令行 > 预设文件 > 内置默认
    prof: dict = {}
    prof_name = ""
    if args.profile:
        p = args.profile
        if not os.path.exists(p):
            base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiles")
            cand = os.path.join(base, p if p.endswith(".json") else p + ".json")
            if not os.path.exists(cand):
                sys.exit(f"找不到预设：{p}（也不在 {base} 下）")
            p = cand
        with open(p, encoding="utf-8") as f:
            prof = json.load(f)
        prof_name = os.path.splitext(os.path.basename(p))[0]
        print(f"预设: {prof_name}  {prof}")

    def pick(name: str, builtin):
        v = getattr(args, name)
        if v is not None:
            return v
        if name in prof:
            return prof[name]
        alt = name.replace("_", "-")
        if alt in prof:
            return prof[alt]
        return builtin

    for k, builtin in (("top", 30), ("max_total", 300.0), ("w_extra", 1.0),
                       ("min_clip", 3.0), ("max_clip", 20.0), ("xfade", 0.0), ("fps", 30.0),
                       # 这几项保持 None，让后面的「模式默认值」逻辑决定
                       ("pre", None), ("post", None), ("min_gap", None),
                       ("threshold_pct", None), ("w_audio", None)):
        setattr(args, k, pick(k, builtin))
    args.mode = pick("mode", "auto")
    if not args.roi and prof.get("roi"):
        r = prof["roi"]
        args.roi = ",".join(str(x) for x in r) if isinstance(r, (list, tuple)) else str(r)

    if not os.path.exists(args.input):
        sys.exit(f"找不到输入文件：{args.input}")
    os.makedirs(args.outdir, exist_ok=True)
    ffmpeg = find_ffmpeg()

    if args.from_csv:
        clips = read_clips_csv(args.from_csv)
        print(f"从 {args.from_csv} 读取 {len(clips)} 段，"
              f"合计 {sum(c.end - c.start for c in clips) / 60:.1f} 分钟")
        if args.thumbs:
            make_contact_sheet(ffmpeg, args.input, clips, args.outdir)
        render(ffmpeg, args.input, clips, os.path.join(args.outdir, args.name),
               fps=args.fps, has_audio=has_audio(ffmpeg, args.input), xfade=args.xfade,
               encoder=args.encoder)
        return

    dur = probe_duration(ffmpeg, args.input)
    print(f"ffmpeg: {ffmpeg}\n时长: {dur/60:.1f} 分钟" if dur else f"ffmpeg: {ffmpeg}")

    roi = None
    if args.roi:
        try:
            roi = tuple(float(v) for v in args.roi.split(","))  # type: ignore[assignment]
            assert len(roi) == 4
        except Exception:
            sys.exit("--roi 格式应为 x,y,w,h，例如 0.55,0.2,0.45,0.6")

    print("① 音频分析…")
    ta, sa, audio_ok = audio_scores(ffmpeg, args.input)
    if not audio_ok:
        print("   ⚠ 没有音轨：只能靠画面，命中率会明显下降（拍摄时请开麦克风）")

    print("② 画面分析（前景建模 + 全局位移 + 抖动）…")
    vs = analyze_video(ffmpeg, args.input, roi)

    detected, ratio = detect_mode(vs)
    mode = args.mode if args.mode != "auto" else detected
    print(f"   全局位移中位数 {ratio*100:.2f}% 画面宽 → 判断为 "
          f"{'场边固定机位' if detected == 'sideline' else '第一视角'}"
          f"{'' if args.mode == 'auto' else f'；用户指定 {args.mode}'}")

    if mode == "sideline" and not roi:
        print("   提示：加 --roi 标出球门区域，能明显提高进球/射门的权重")

    # 不同模式的默认参数
    if mode == "sideline":
        pre = args.pre if args.pre is not None else 4.5
        post = args.post if args.post is not None else 5.0
        min_gap = args.min_gap if args.min_gap is not None else 20.0
        thr = args.threshold_pct if args.threshold_pct is not None else 85.0
        w_audio = args.w_audio if args.w_audio is not None else 0.7
    else:
        pre = args.pre if args.pre is not None else 3.0
        post = args.post if args.post is not None else 4.0
        min_gap = args.min_gap if args.min_gap is not None else 12.0
        thr = args.threshold_pct if args.threshold_pct is not None else 88.0
        w_audio = args.w_audio if args.w_audio is not None else 1.0

    extra = None
    if args.extra_score:
        if not os.path.exists(args.extra_score):
            sys.exit(f"找不到外部打分文件：{args.extra_score}")
        te, se = load_extra_score(args.extra_score)
        extra = (te, se, args.w_extra)
        print(f"   外部打分：{len(te)} 个点（权重 {args.w_extra}）")

    print(f"③ 融合打分（mode={mode}, w_audio={w_audio}）…")
    score = build_score(mode, vs, ta, sa, w_audio, extra)
    grid = np.arange(0, len(score), dtype=np.float32) * GRID
    if dur <= 0:
        dur = float(grid[-1])

    clips = pick_clips(grid, score, dur, pre, post, min_gap, args.top,
                       args.max_total, thr, mode)
    raw_count = len(clips)
    # 边界精修：把切点吸附到活动量最低处，避免把动作拦腰截断
    clips = refine_clips(clips, vs, mode, args.min_clip, args.max_clip)
    if len(clips) != raw_count:
        print(f"   边界精修后合并为 {len(clips)} 段（原 {raw_count} 段）")

    csv_path = os.path.join(args.outdir, "candidates.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["index", "start", "end", "duration", "peak", "score", "mode"])
        for i, c in enumerate(clips, 1):
            w.writerow([i, f"{c.start:.2f}", f"{c.end:.2f}", f"{c.end-c.start:.2f}",
                        f"{c.peak:.2f}", f"{c.score:.3f}", c.mode])
    meta = {"version": ALGO_VERSION, "profile": prof_name,
            "mode": mode, "detected": detected, "shift_ratio": ratio,
            "audio": audio_ok, "duration": dur, "clips": len(clips),
            "total_seconds": sum(c.end - c.start for c in clips)}
    json.dump(meta, open(os.path.join(args.outdir, "run_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    total = sum(c.end - c.start for c in clips)
    print(f"\n找到 {len(clips)} 段候选，合计 {total/60:.1f} 分钟 → {csv_path}")
    for i, c in enumerate(clips[:10], 1):
        mm, ss = divmod(int(c.start), 60)
        print(f"  {i:>2}. {mm:02d}:{ss:02d}  ({c.end-c.start:.1f}s)  score={c.score:.2f}")

    if args.thumbs:
        sheet = make_contact_sheet(ffmpeg, args.input, clips, args.outdir)
        print(f"   预览拼图: {sheet}" if sheet else "   预览拼图生成失败")

    if not args.review:
        expected = render(ffmpeg, args.input, clips, os.path.join(args.outdir, args.name),
                          fps=args.fps, has_audio=audio_ok, xfade=args.xfade,
                          encoder=args.encoder)
        meta["expected_seconds"] = expected
        json.dump(meta, open(os.path.join(args.outdir, "run_meta.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
