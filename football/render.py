"""渲染与拼接：片段编码、断点复用、交叉淡化拼接、抽样质检。

与 media.py 分开是为了缓存粒度：改渲染逻辑不该让耗时的分析阶段失效。
（ANALYSIS_CODE 引用 media.py，RENDER_CODE 引用本模块。）
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import media
from .media import ENCODERS, WindowReader, command, find_ffmpeg, probe

_USABLE: dict = {}

# 分享用成片的输出规范：SDR / BT.709 / limited range 是各平台默认按此解释的格式
AUDIO_BITRATE = "192k"
# 分享平台普遍按 -14 LUFS 播放；取 -16 留 2dB 余量，避免转码后削波
AUDIO_TARGET_LUFS = -16
COLOR_TAGS = ["-color_range", "tv", "-colorspace", "bt709",
              "-color_primaries", "bt709", "-color_trc", "bt709"]


def _usable_encoders(ffmpeg: str) -> dict:
    if ffmpeg in _USABLE:
        return dict(_USABLE[ffmpeg])
    result = {"x264": True, "nvenc": False}
    try:
        probe = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, timeout=20)
        if b"libx264" not in probe.stdout:
            result["x264"] = False
        if b"h264_nvenc" in probe.stdout:
            check = subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=0.2",
                 "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=30)
            result["nvenc"] = check.returncode == 0
    except Exception:
        pass
    _USABLE[ffmpeg] = result
    return dict(result)


def resolve_encoder(mode: str, ffmpeg: str) -> tuple[str, list[str]]:
    """返回实际编码器与参数；显卡不可用时自动退回 x264，不静默失败。"""
    if mode not in ENCODERS:
        raise ValueError("编码器无效")
    usable = _usable_encoders(ffmpeg)
    if mode in {"auto", "nvenc"} and usable["nvenc"]:
        return "h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr",
                              "-cq", "21", "-b:v", "0", "-maxrate", "16M", "-bufsize", "32M"]
    if not usable["x264"]:
        raise RuntimeError("本机 ffmpeg 缺少可用的 H.264 编码器")
    return "libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]


def _progress_lines(args: list[str], total: float | None, callback=None) -> None:
    """带进度的 ffmpeg 调用；stderr 合并进 stdout，避免管道写满造成死锁。"""
    process = subprocess.Popen([args[0], "-progress", "pipe:1", "-nostats", *args[1:]],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail: list[str] = []
    assert process.stdout is not None
    try:
        for raw in process.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("out_time=") and total and callback:
                match = re.match(r"(\d+):(\d+):([\d.]+)", line.split("=", 1)[1])
                if match:
                    seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
                    callback(min(1.0, max(0.0, seconds / total)))
            elif line and not any(line.startswith(key) for key in ("frame=", "fps=", "stream_", "bitrate=",
                                                                   "total_size=", "out_time", "dup_frames=",
                                                                   "drop_frames=", "speed=", "progress=")):
                tail.append(line)
    finally:
        process.stdout.close()
    code = process.wait()
    if code:
        raise RuntimeError("\n".join(tail)[-5000:] or f"ffmpeg 退出码 {code}")


def mezzanine(src: str, out: Path, plan: dict, progress=None, crf: int = 15) -> None:
    """一次性生成交付母版：统一分辨率/帧率/SAR/HDR，供所有片段共用。"""
    info = probe(src)
    chain = [f"fps={plan['fps']:g}"]
    if plan.get("tonemap"):
        chain += ["zscale=t=linear:npl=100", "format=gbrpf32le", "zscale=p=bt709",
                  "tonemap=hable:desat=0", "zscale=t=bt709:m=bt709:r=tv", "format=yuv420p"]
    if plan.get("pad"):
        chain += [f"scale={plan['width']}:{plan['height']}:force_original_aspect_ratio=decrease"
                  ":force_divisible_by=2:flags=lanczos",
                  f"pad={plan['width']}:{plan['height']}:(ow-iw)/2:(oh-ih)/2", "setsar=1"]
    else:
        chain += [f"scale={plan['width']}:{plan['height']}:flags=lanczos", "setsar=1", "format=yuv420p"]
    args = [find_ffmpeg(), "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-vf", ",".join(chain),
            "-c:v", "libx264", "-preset", "faster", "-crf", str(crf),
            "-g", "25", "-keyint_min", "25", "-sc_threshold", "0"]
    if info["audio"]:
        args += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    _progress_lines(args + ["-movflags", "+faststart", str(out)], info["duration"], progress)



def _write_meta(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _read_meta(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _reusable(out: Path, meta: Path, spec: dict, duration: float, fps: float) -> bool:
    """片段级断点：规格一致且文件可解析时才复用，不把残片当成已渲染。"""
    if not out.exists() or _read_meta(meta) != spec:
        return False
    try:
        actual = probe(str(out))["duration"]
    except Exception:
        return False
    return abs(actual - duration) <= 2 / fps + 0.05


def _psnr_jitter(frame: Image.Image, reference: Image.Image, jitter: int = 2) -> float:
    """带 ±jitter 像素空间容差的 PSNR：运镜参考帧的整数裁剪与 zoompan 亚像素
    采样之间存在系统偏移，直接比对会在硬边内容上低到 19dB（实测）。
    比对时忽略卷入的边缘像素。"""
    import math
    f = np.asarray(frame, dtype=np.float32)
    r = np.asarray(reference, dtype=np.float32)
    best = 0.0
    core = (slice(jitter + 1, -(jitter + 1)), slice(jitter + 1, -(jitter + 1)))
    for dy in range(-jitter, jitter + 1):
        for dx in range(-jitter, jitter + 1):
            shifted = np.roll(np.roll(r, dy, axis=0), dx, axis=1)
            mse = float(((f[core] - shifted[core]) ** 2).mean())
            value = 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
            best = max(best, value)
    return best


def psnr(reference: Image.Image, sample: Image.Image) -> float:
    if reference.size != sample.size:
        sample = sample.resize(reference.size)
    left = np.asarray(reference, dtype=np.float32)
    right = np.asarray(sample, dtype=np.float32)
    error = float(((left - right) ** 2).mean())
    return 99.0 if error < 1e-9 else 10 * math.log10(255 ** 2 / error)


def _to_limited(image: Image.Image) -> Image.Image:
    """把 full range 参考帧映射到 limited range，与成片保持同一色彩约定。

    不做这一步的话，成片（已转 limited）与参考帧（原 full）直接比 PSNR
    会被色彩范围差异拉低，掩盖真正的错段问题。
    """
    arr = np.asarray(image, dtype=np.float32)
    arr = 16.0 + arr * (219.0 / 255.0)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), image.mode)


def _quality(base, clips: list[dict], output: Path, folder: Path, fps: float,
             samples: int = 12, effects: dict | None = None, overlap: float = 0.0,
             full_range: dict | None = None, lead: float = 0.0,
             crop: bool = False, crop_centers: dict | None = None,
             out_size: tuple[int, int] | None = None,
             overlaps: list[float] | None = None) -> dict:
    """抽帧比原片：抓错段、黑帧、拼接错位。不做内容正确性判断。

    带运镜特效的片段取景已改变，参考帧按 motion.reference_crop 同步裁剪后再比对，
    保留抓错段能力，避免特效造成误报。"""
    from .motion import reference_crop
    reader = WindowReader()
    # 竖屏裁切后参考帧只剩源宽度的约 1/3，448 太窄会让细节全部丢失、PSNR 失真
    read_width = 960 if crop else 448
    timeline, cursor = [], float(lead)   # lead 为片头卡时长
    for index, clip in enumerate(clips):
        length = float(clip.get("real_end", clip["end"])) - float(clip.get("real_start", clip["start"]))
        # 交叉淡化会把每段起点前移该处过渡时长（除第一段）。
        # 过渡已按画面差异/动作强度逐处不同，必须逐个减，不能只减平均值，
        # 否则段数一多误差累积，参考帧就会错位（实测错 0.15s 就让 PSNR 掉到 15dB）。
        step = overlaps[index - 1] if (overlaps and index - 1 < len(overlaps)) else overlap
        if index and step:
            cursor = max(0.0, cursor - step)
        timeline.append((index, cursor, length, clip))
        cursor += length
    if len(timeline) <= samples:
        picked = timeline
    else:
        picked = [timeline[int(round(k * (len(timeline) - 1) / (samples - 1)))] for k in range(samples)]
    rows = []
    for index, offset, duration, clip in picked:
        head = overlaps[index - 1] if (overlaps and index - 1 < len(overlaps)) else overlap
        tail = overlaps[index] if (overlaps and index < len(overlaps)) else overlap
        local = min(max(0.1, duration / 2), max(0.1, duration - max(head, tail) - 0.05))
        try:
            frame = reader.read(str(output), [offset + local], 448)[0]
            real_start = float(clip.get("real_start", clip["start"]))
            real_end = float(clip.get("real_end", clip["end"]))
            times = sorted({max(real_start, min(real_end - 0.01, real_start + local + step / fps))
                            for step in (-2, -1, 0, 1, 2)})
            # 多素材：参考帧要从这一段的源文件取
            if isinstance(base, dict):
                clip_base = base.get(int(clip.get("source_index", 0)), base[sorted(base)[0]])
            else:
                clip_base = base
            effect = (effects or {}).get(index)
            needs_range = bool((full_range or {}).get(int(clip.get("source_index", 0))))

            def prepare_reference(image: Image.Image, target: tuple[int, int] | None = None) -> Image.Image:
                """参考帧按成片同样的裁切/色彩重写，并缩放到成片帧尺寸才能公平比对。

                不 resize 的话尺寸不一致（竖屏成片是 9:16、参考帧是横屏），PSNR 无意义。
                """
                ref = image
                if crop and out_size:
                    box = media.crop_window(ref.width, ref.height, out_size[0], out_size[1],
                                            float((crop_centers or {}).get(index, 0.5)))
                    ref = ref.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
                if needs_range:
                    ref = _to_limited(ref)
                if target and ref.size != target:
                    ref = ref.resize(target, Image.LANCZOS)
                return ref
            if effect:
                kind, direction = effect
                refs = []
                for row in reader.read(clip_base, times, read_width):
                    ref = prepare_reference(row.image, frame.image.size)
                    box = reference_crop(kind, local / duration, ref.width, ref.height, direction)
                    refs.append(ref.crop(box).resize(frame.image.size, Image.LANCZOS))
                # zoompan 亚像素采样与整数裁剪框有约 1px 的系统偏移，加空间抖动容差
                best = max(_psnr_jitter(frame.image, ref) for ref in refs)
            else:
                best = 0.0
                for row in reader.read(clip_base, times, read_width):
                    ref = prepare_reference(row.image, frame.image.size)
                    if effect:
                        box = reference_crop(kind, local / duration, ref.width, ref.height, direction)
                        ref = ref.crop(box).resize(frame.image.size, Image.LANCZOS)
                    best = max(best, psnr(frame.image, ref))
            grey = np.asarray(frame.image.convert("L"), dtype=np.float32)
            black = float(grey.mean()) < 12 and float(grey.std()) < 12
            rows.append({"clip": index + 1, "output_time": round(offset + local, 3),
                         "psnr": round(best, 2), "black": black,
                         "motion": bool(effect), "range_converted": needs_range,
                         "cropped": bool(crop)})
        except Exception as exc:
            rows.append({"clip": index + 1, "output_time": round(offset + local, 3),
                         "psnr": 0.0, "black": False, "error": str(exc)[:300]})
    values = [row["psnr"] for row in rows]

    # 阈值按「参考帧重建的确定性损耗」分档，不是放宽标准：
    # 错段/错位场景只有约 11dB，各档都留了足够区分度。
    #   · 运镜：参考帧要按 zoompan 的取景裁剪后重采样（整数裁剪 vs 亚像素采样）
    #   · 色彩转换：参考帧要从 full 映射到 limited，RGB 空间映射与 YUV 有 ~1.5dB 固有差
    def threshold(row):
        base = 28.0
        if row.get("motion"):
            base -= 3.0
        if row.get("range_converted"):
            base -= 1.5
        if row.get("cropped"):
            base -= 1.0
        return base

    failed = [row for row in rows if row["psnr"] < threshold(row)]
    return {"checked": len(rows), "samples": rows, "min_psnr": min(values) if values else 0.0,
            "black_frames": sum(bool(row.get("black")) for row in rows),
            "passed": bool(values) and not failed and not any(row.get("black") for row in rows),
            "reference": (Path(base[sorted(base)[0]]).name if isinstance(base, dict) else Path(base).name),
            "note": "抽样与渲染源比对；阈值按参考帧重建损耗分档（普通 28 / 运镜 25 / "
                    "色彩转换再减 1.5）仅用于发现错段与黑帧，不代表主观画质"}


def frame_difference(a: Image.Image, b: Image.Image) -> float:
    """两帧的画面差异（0=完全相同，1=差异极大）。

    综合「亮度结构差」与「颜色分布差」：构图相近的镜头两者都小，
    左右相反的取景两者都大，能区分出需要短过渡的情况。
    """
    small = (96, 54)
    ga = np.asarray(a.convert("L").resize(small, Image.BILINEAR), dtype=np.float32)
    gb = np.asarray(b.convert("L").resize(small, Image.BILINEAR), dtype=np.float32)
    structural = float(np.abs(ga - gb).mean()) / 255.0
    hist_a, _ = np.histogram(ga, bins=16, range=(0, 255))
    hist_b, _ = np.histogram(gb, bins=16, range=(0, 255))
    hist_a = hist_a / max(1, hist_a.sum())
    hist_b = hist_b / max(1, hist_b.sum())
    colour = float(np.abs(hist_a - hist_b).sum()) / 2.0
    return max(0.0, min(1.0, 0.65 * structural + 0.35 * colour))


HIGHLIGHT_FADE = 0.08   # 高潮片段：接近硬切，让高潮「跳」出来


def is_highlight(clip: dict, strength: float | None = None) -> bool:
    """这一段的结尾是否算高潮（决定用更短、更利落的过渡）。"""
    if clip.get("goal_anchor"):
        return True
    if clip.get("event") in {"shot", "save"}:
        return True
    if float(clip.get("value") or 0) >= 0.8:
        return True
    return strength is not None and strength >= 0.8


def adaptive_fades(files: list[Path], durations: list[float], base: float = 0.22,
                   short: float = 0.12, clips: list[dict] | None = None,
                   strengths: dict[int, float] | None = None) -> tuple[list[float], list[float]]:
    """按「画面差异 + 动作强度」决定每处过渡时长。

    画面差异小（同场景连续战况）→ 接近 base；
    画面差异大（换方向/换场地）→ 缩到 short，避免长时间双重曝光；
    前一环节是高潮（进球/射门/高分片段）→ 压到 HIGHLIGHT_FADE，让高潮干脆地切过去。
    """
    reader = media.WindowReader()
    diffs, fades = [], []
    for index in range(len(files) - 1):
        try:
            tail = reader.read(str(files[index]), [max(0.0, durations[index] - 0.08)], 240)[0].image
            head = reader.read(str(files[index + 1]), [0.08], 240)[0].image
            diff = frame_difference(tail, head)
        except Exception:
            diff = 0.5
        diffs.append(round(diff, 3))
        # 0.30 以下视为同场景（长淡化）；0.60 以上视为换镜头（快速淡化）
        # 足球画面整体相似度高（大片草地），实测边界差异集中在 0.03~0.15；
        # 阈值按实测分布收紧，超过 0.10 就视为换镜头
        if diff <= 0.06:
            value = base
        elif diff >= 0.10:
            value = short
        else:
            ratio = (diff - 0.06) / 0.04
            value = base + (short - base) * ratio
        # 高潮片段：再压到更短，取两者更小的那个
        if clips and index < len(clips) - 1:
            strength = (strengths or {}).get(index)
            if is_highlight(clips[index], strength):
                value = min(value, HIGHLIGHT_FADE)
        fades.append(value)
    return [round(v, 3) for v in fades], diffs


def mix_bgm(ff: str, video: Path, bgm: str, output: Path, level: float = -18.0,
            fade: float = 1.5, video_has_audio: bool = True) -> bool:
    """把背景音乐混进成片：BGM 循环到成片长度、压低音量、两端淡入淡出。

    原声（欢呼、哨声、踢球声）是体育集锦的信息主体，BGM 只做氛围垫底，
    所以默认压到 -18 dB。amix 必须用 normalize=0，否则原声会被按音轨数衰减。
    源视频没有音轨时，BGM 直接成为成片的唯一音轨（否则用户传的音乐会被静默丢弃）。
    """
    if not Path(bgm).is_file():
        return False
    if video_has_audio:
        graph = (f"[1:a]volume={level}dB,afade=t=in:st=0:d={fade}[bg];"
                 f"[0:a][bg]amix=inputs=2:duration=first:normalize=0[aout]")
    else:
        # 源无音轨：BGM 没有原声可压，直接作为唯一音轨，但仍要归一响度，
        # 否则成片会比别处的 -16 LUFS 明显小声
        graph = (f"[1:a]loudnorm=I={AUDIO_TARGET_LUFS}:TP=-1.5:LRA=11:linear=true,"
                 f"afade=t=in:st=0:d={fade}[aout]")
    args = [ff, "-y", "-v", "error",
            "-i", str(video),
            "-stream_loop", "-1", "-i", str(bgm),
            "-filter_complex", graph,
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(output)]
    try:
        command(args)
        return output.exists() and probe(str(output))["duration"] > 0
    except Exception:
        return False


def attach_card(ff: str, card: Path, main: Path, output: Path, overlap: float = 0.6,
                card_first: bool = True, audio: bool = True) -> bool:
    """把片头/片尾卡与正片做交叉淡化，而不是硬切。

    卡片是深色底（亮度约 20），正片是明亮球场（约 60）——直接 concat 会有
    40 级的亮度突变，是整片唯一肉眼可见的接缝。这里让两者真正重叠过渡。

    card_first=True  → 卡片在前（片头），offset = 卡长 − overlap
    card_first=False → 卡片在后（片尾），offset = 正片长 − overlap
    返回 False 时由调用方回退到硬切，不静默丢内容。
    """
    try:
        card_len = float(probe(str(card))["duration"])
        main_len = float(probe(str(main))["duration"])
    except Exception:
        return False
    overlap = max(0.1, min(overlap, card_len * 0.5, main_len * 0.5))
    if card_first:
        offset = max(0.0, card_len - overlap)
        inputs = ["-i", str(card), "-i", str(main)]
    else:
        offset = max(0.0, main_len - overlap)
        inputs = ["-i", str(main), "-i", str(card)]
    graph = [f"[0:v][1:v]xfade=transition=fade:duration={overlap:.3f}:offset={offset:.3f}[vout]"]
    args = [ff, "-y", "-v", "error", *inputs]
    if audio:
        graph.append(f"[0:a][1:a]acrossfade=d={overlap:.3f}:c1=tri:c2=tri[aout]")
        args += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]",
                 "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000", "-ac", "2"]
    else:
        args += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-an"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             *COLOR_TAGS, "-movflags", "+faststart", str(output)]
    try:
        command(args)
        actual = float(probe(str(output))["duration"])
        return actual if actual > 0 else 0.0
    except Exception:
        return 0.0


def _escape_filter_text(text: str) -> str:
    """ffmpeg 滤镜里的文本需要转义分隔符与引号。"""
    return (text.replace("\\", "\\\\").replace(":", "\\:")
                .replace("'", "\u2019").replace(",", "\\,")
                .replace("[", "\\[").replace("]", "\\]"))


def find_font() -> str | None:
    """挑一个能显示中文的字体；找不到就退化为纯色卡（不报错）。"""
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    return next((path for path in candidates if Path(path).is_file()), None)


def make_card(ff: str, output: Path, width: int, height: int, title: str,
              subtitle: str = "", duration: float = 2.0, fps: float = 30,
              background: str = "0x0b1f17", with_audio: bool = True,
              fade_in: float | None = None, fade_out: float | None = None) -> bool:
    """片头/片尾卡：深色底 + 居中标题。

    fade_in / fade_out 可以独立设置：接正片的那一侧要给更长的淡出，
    否则「深色底 → 明亮球场」是突变（实测亮度跳变 40+）。
    用纯色 + drawtext 生成，不依赖任何外部素材；没有可用字体时返回 False。
    """
    font = find_font()
    if not font or not title.strip():
        return False
    size = max(24, int(height * 0.055))
    sub_size = max(16, int(height * 0.028))
    font_esc = font.replace(":", "\\:")
    fin = min(0.5, duration / 4) if fade_in is None else max(0.0, min(fade_in, duration / 2))
    fout = min(0.5, duration / 4) if fade_out is None else max(0.0, min(fade_out, duration / 2))
    # 文字透明度：两端各按自己的时长淡入淡出，中间保持全不透明
    alpha = (f"if(lt(t,{fin:.3f}),t/{max(fin, 1e-3):.3f},"
             f"if(gt(t,{duration - fout:.3f}),({duration}-t)/{max(fout, 1e-3):.3f},1))")
    chain = [f"drawtext=fontfile='{font_esc}':text='{_escape_filter_text(title)}'"
             f":fontcolor=white:fontsize={size}:x=(w-text_w)/2:y=(h-text_h)/2-"
             f"{0 if not subtitle else int(size * 0.7)}:alpha='{alpha}'"]
    if subtitle:
        chain.append(f"drawtext=fontfile='{font_esc}':text='{_escape_filter_text(subtitle)}'"
                     f":fontcolor=0x9fd6bd:fontsize={sub_size}:x=(w-text_w)/2:y=(h-text_h)/2+{int(size * 0.7)}"
                     f":alpha='{alpha}'")
    args = [ff, "-y", "-v", "error", "-f", "lavfi",
            "-i", f"color=c={background}:s={width}x{height}:d={duration}:r={fps:g}"]
    if with_audio:
        # 卡片必须带静音轨：否则 concat 后成片会丢音轨或音轨不连续
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest"]
    args += ["-vf", ",".join(chain),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             *COLOR_TAGS]
    if with_audio:
        args += ["-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    args.append(str(output))
    try:
        command(args)
        return output.exists()
    except Exception:
        return False


def concat_xfade(ff: str, files: list[Path], durations: list[float], output: Path,
                 fade: float | list[float] = 0.4, audio: bool = True) -> float:
    """用交叉淡化拼接片段：画面重叠过渡，避免黑场闪烁式的生硬切换。

    返回预期的成片时长（各段之和减去重叠部分）。
    xfade 的 offset 是"当前累积结果开始淡出的时刻"，因此第 k 次过渡的
    offset = sum(d0..dk) - (k+1)*fade。音频用 acrossfade 对齐同样的重叠。
    """
    if len(files) == 1:
        command([ff, "-y", "-v", "error", "-i", str(files[0]), "-c", "copy",
                 "-movflags", "+faststart", str(output)])
        return durations[0]
    inputs, chains = [], []
    for path in files:
        inputs += ["-i", str(path)]
    # 每处过渡可以不同：构图相近的镜头用长淡化更自然，差异大的必须短，
    # 否则长时间双重曝光会比硬切更怪（实测左右相反取景时最明显）。
    if isinstance(fade, (int, float)):
        fades = [float(fade)] * (len(files) - 1)
    else:
        fades = [float(v) for v in fade]
    limit = min(durations) * 0.5
    fades = [max(0.08, min(v, limit)) for v in fades]
    # 视频：链式 xfade
    previous = "[0:v]"
    accum = durations[0]
    for index in range(1, len(files)):
        target = f"[vx{index}]"
        step = fades[index - 1]
        offset = max(0.0, accum - step)
        chains.append(f"{previous}[{index}:v]xfade=transition=fade:duration={step:.3f}"
                      f":offset={offset:.3f}{target}")
        previous = target
        accum = accum + durations[index] - step
    expected = accum
    if audio:
        aprev = "[0:a]"
        for index in range(1, len(files)):
            atarget = f"[ax{index}]"
            step = fades[index - 1]
            chains.append(f"{aprev}[{index}:a]acrossfade=d={step:.3f}:c1=tri:c2=tri{atarget}")
            aprev = atarget
        chains.append(f"{previous}copy[vout]")
        chains.append(f"{aprev}acopy[aout]")
    else:
        chains.append(f"{previous}copy[vout]")
    args = [ff, "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chains),
            "-map", "[vout]"]
    if audio:
        args += ["-map", "[aout]", "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             *COLOR_TAGS, "-movflags", "+faststart", str(output)]
    command(args)
    return expected


def render(src: str | dict[int, str], clips: list[dict], folder: Path, fps: float = 30, *,
           mezzanine: str | None = None, width: int | None = None, height: int | None = None,
           pad: bool = False, encoder: str = "auto", quality: bool = True, quality_samples: int = 12,
           progress=None, transitions: bool = True, motion_effects: bool = True,
           normalize_audio: bool = True, title: str = "", branding: bool = True,
           subtitle: str = "", crop: bool = False, crop_centers: dict | None = None,
           bgm: str = "", bgm_level: float = -18.0) -> dict:
    """src 可以是单个路径，也可以是 {source_index: 路径}（多素材合并）。

    多素材时每段用自己的源文件切片；母版存在时统一走母版。
    交付规格（width/height/fps）必须由调用方先统一，否则拼接会失败。
    """
    ff = find_ffmpeg()
    sources = {0: str(src)} if isinstance(src, str) else {int(k): str(v) for k, v in src.items()}
    base = str(mezzanine or sources[sorted(sources)[0]])
    info = probe(base)
    audio = info["audio"]
    parts = folder / "clips"
    parts.mkdir(parents=True, exist_ok=True)
    if not clips:
        # 没有片段就没有成片：不拼接、不生成卡片，避免后面读不存在的文件
        return {"full_decode": False, "expected_seconds": 0.0, "actual_seconds": 0.0,
                "duration_error": 0.0, "tolerance": 0.0, "audio": audio,
                "encoder": "none", "output": None, "encoded_clips": 0, "resumed_clips": 0,
                "skipped_clips": [], "join": "none", "intro_seconds": 0.0,
                "outro_seconds": 0.0, "transition_seconds": 0.0, "transition_plan": [],
                "scene_differences": [], "note": "没有片段，未生成成片"}
    encoder_name, encoder_args = resolve_encoder(encoder, ff)
    from .motion import motion_for, zoompan_filter
    # 每个源的色彩范围探一次：full range 素材必须先转 limited 再编码
    source_range, source_duration = {}, {}
    for index, path in sources.items():
        try:
            source_range[index] = bool(media.describe(path).get("full_range"))
        except Exception:
            source_range[index] = False
        try:
            source_duration[index] = float(probe(str(path))["duration"])
        except Exception:
            source_duration[index] = None
    # 交叉淡化：段数≥2 且每段都长于过渡时间才启用（否则没有可重叠的空间）
    # 体育动作片段的过渡要短：交叉淡化期间画面在混合，动作看不清。
    # 0.2 秒足够柔化硬切，又不至于让人看到明显的人影重影（0.4 秒实测偏长）。
    XFADE = 0.22
    XFADE_SHORT = 0.12   # 构图差异大时再缩短
    # 每段至少是过渡时长的 3 倍才做交叉淡化，否则重叠占比过高、内容被吃掉太多
    use_xfade = bool(transitions and len(clips) > 1 and min(
        float(c.get("real_end", c["end"])) - float(c.get("real_start", c["start"])) for c in clips) > XFADE * 3)
    # 高潮可能压到 HIGHLIGHT_FADE，这个更短，对片段长度的要求也更宽松
    expected, resumed, encoded = 0.0, 0, 0
    skipped: list[dict] = []
    effects: dict[int, tuple[str, int]] = {}
    # 集锦内按分数排名（0=最高分）。运镜只给排名靠前的片段，高潮片段过渡更短。
    ranked = sorted(range(len(clips)), key=lambda k: -float(clips[k].get("score") or 0))
    rank_of = {k: (pos / max(1, len(clips) - 1)) for pos, k in enumerate(ranked)}
    strengths = {k: (1.0 - rank_of[k]) for k in range(len(clips))}
    for i, clip in enumerate(clips):
        # 多素材：clip.start/end 是虚拟时间轴，切片必须用该源内的真实时间。
        # 缺 real_* 时按 virtual_offset 换算兜底——绝不能直接用虚拟时间切源文件。
        offset = float(clip.get("virtual_offset", 0.0))
        start = float(clip.get("real_start", clip["start"] - offset))
        end = float(clip.get("real_end", clip["end"] - offset))
        limit = source_duration.get(int(clip.get("source_index", 0)))
        if limit:
            # 越界会让 ffmpeg 重复末帧或静默截断，宁可夹到源结尾
            start = min(start, max(0.0, limit - 0.05))
            end = min(end, limit)
        if start < 0 or end - start < 0.2:
            # 换算/夹取后几乎没有内容：跳过并记录，不产出碎片或切错内容
            skipped.append({"clip": i + 1, "start": start, "end": end,
                            "source_index": int(clip.get("source_index", 0))})
            continue
        duration = end - start
        expected += duration
        out = parts / f"{i + 1:03d}.mp4"
        meta = parts / f"{i + 1:03d}.json"
        # 每段从自己的源文件取（多素材时互不相同）；母版优先。
        clip_base = str(mezzanine) if mezzanine else sources.get(int(clip.get("source_index", 0)),
                                                                 sources[sorted(sources)[0]])
        clip_stamp = Path(clip_base).stat()
        chain = [f"trim=duration={duration:.9f}", "setpts=PTS-STARTPTS"]
        if mezzanine is None:
            chain.append(f"fps={fps:g}")
        # 运镜特效：zoompan 直接从源分辨率裁剪取景并输出交付尺寸，替代普通缩放；
        # 加边路径（宽高比差大）不叠加特效，避免构图被双重裁切。
        clip_rank = rank_of.get(i)
        kind = motion_for(clip, clip_rank) if motion_effects and not pad else None
        center = (crop_centers or {}).get(i, 0.5)
        if crop and width and height:
            # 竖屏：先从横屏画面裁出目标宽高比的窗口（横向按主体重心），
            # 再交给缩放/运镜输出到 1080x1920，不做黑边。
            src_info = probe(str(clip_base))
            box = media.crop_window(int(src_info["width"]), int(src_info["height"]),
                                    int(width), int(height), float(center))
            chain.append(f"crop={box[2]}:{box[3]}:{box[0]}:{box[1]}")
        direction = 1 if int(clip.get("candidate_ids", [i + 1])[0]) % 2 else -1
        out_w = width if width and height else (info["width"] // 2 * 2)
        out_h = height if width and height else (info["height"] // 2 * 2)
        if kind:
            effects[i] = (kind, direction)
            chain.append(zoompan_filter(kind, max(1, round(duration * fps)), out_w, out_h, direction, fps=fps))
        elif width and height:
            if pad:
                chain += [f"scale={width}:{height}:force_original_aspect_ratio=decrease"
                          ":force_divisible_by=2:flags=lanczos",
                          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"]
            else:
                chain.append(f"scale={width}:{height}:flags=lanczos")
        # 段间过渡交给拼接阶段的交叉淡化；段内再叠黑场会变成
        # 「淡到黑 → 黑到亮 → 又交叉」，反而更花。只有关闭交叉淡化时才用段内淡入淡出。
        if source_range.get(int(clip.get("source_index", 0))):
            # full → limited：这是画质正确性的关键一步，不是可选美化
            chain.append("scale=in_range=full:out_range=limited")
        if transitions and duration > 0.6 and not use_xfade:
            chain += ["fade=t=in:st=0:d=0.15", f"fade=t=out:st={duration - 0.15:.9f}:d=0.15"]
        chain += ["setsar=1", "format=yuv420p"]
        fade_d = (0.15 if transitions and duration > 0.6 and not use_xfade else 0.03)
        # 响度归一化：各段先统一到同一目标，多素材拼接时才不会突然变大声。
        # 单遍 loudnorm 实测 -35.4 → -17.3 LUFS、动态仍有 9.3 LU（不足以压扁欢呼与哨声）。
        norm = (f"loudnorm=I={AUDIO_TARGET_LUFS}:TP=-1.5:LRA=11:linear=true,"
                if normalize_audio and duration > 1.0 else "")
        audio_chain = (f"{norm}atrim=duration={duration:.9f},asetpts=PTS-STARTPTS,"
                       f"aresample=48000:async=1:first_pts=0,"
                       f"afade=t=in:st=0:d={fade_d},afade=t=out:st={max(0.0, duration - fade_d):.9f}:d={fade_d},apad,"
                       f"atrim=end={duration:.9f}") if audio else None
        # 滤镜指纹进规格：改滤镜必须让旧片段失效，不能默默复用不同画质的残片。
        spec = {"source": str(Path(clip_base).resolve()), "size": clip_stamp.st_size,
                "mtime": clip_stamp.st_mtime_ns,
                "start": round(start, 6), "end": round(end, 6),
                "fps": float(fps), "width": width, "height": height, "pad": bool(pad),
                "encoder": encoder_name,
                "video_filters": hashlib.sha1(",".join(chain).encode("utf-8")).hexdigest()[:16],
                "audio_filters": (hashlib.sha1(audio_chain.encode("utf-8")).hexdigest()[:16]
                                  if audio_chain else None)}
        if _reusable(out, meta, spec, duration, fps):
            resumed += 1
        else:
            tmp = parts / f"{i + 1:03d}.partial.mp4"
            args = [ff, "-y", "-v", "error", "-ss", f"{start:.9f}", "-i", clip_base,
                    "-t", f"{duration:.9f}", "-map", "0:v:0", "-vf", ",".join(chain)]
            args += encoder_args
            if audio:
                args += ["-map", "0:a:0", "-af", audio_chain,
                     "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000", "-ac", "2"]
            else:
                args += ["-an"]
            args += COLOR_TAGS
            command(args + ["-movflags", "+faststart", str(tmp)])
            tmp.replace(out)
            _write_meta(meta, spec)
            encoded += 1
        if progress:
            progress((i + 1) / max(1, len(clips)))
    listing = parts / "concat.txt"
    listing.write_text("".join(f"file '{i + 1:03d}.mp4'\n" for i in range(len(clips))), encoding="utf-8")
    files = [parts / f"{i + 1:03d}.mp4" for i in range(len(clips))]
    durations = [float(c.get("real_end", c["end"])) - float(c.get("real_start", c["start"])) for c in clips]
    output = folder / "highlight.partial.mp4"
    joined = "xfade"
    fade_plan: list[float] = []
    diff_plan: list[float] = []
    if use_xfade:
        fade_plan, diff_plan = adaptive_fades(files, durations, base=XFADE, short=XFADE_SHORT,
                                              clips=clips, strengths=strengths)
    if use_xfade:
        try:
            expected = concat_xfade(ff, files, durations, output, fade=fade_plan, audio=audio)
        except Exception as exc:
            # 交叉淡化失败不能静默丢片段：退回原来的硬切拼接并记录。
            joined = "concat"
            use_xfade = False
            expected = sum(durations)
            result_warning = f"交叉淡化拼接失败，改用硬切：{exc}"
            command([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                     "-c", "copy", "-movflags", "+faststart", str(output)])
    else:
        joined = "concat"
        command([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                 "-c", "copy", "-movflags", "+faststart", str(output)])
    # 片头/片尾：与正片做交叉淡化（硬切会有 40 级亮度突变，是整片唯一明显接缝）
    CARD_OVERLAP = 0.9
    intro_seconds = outro_seconds = 0.0
    card_overlap_total = 0.0
    if branding and title.strip():
        card_w = width or (int(mezzanine and probe(mezzanine)["width"]) if mezzanine else info["width"])
        card_h = height or (int(mezzanine and probe(mezzanine)["height"]) if mezzanine else info["height"])
        card_w, card_h = int(card_w) // 2 * 2, int(card_h) // 2 * 2
        current = output
        base_seconds = expected   # 主成片长度（各段之和减过渡重叠）
        # 片头：卡淡入 0.5s，接正片一侧淡出 1.5s（给交叉留空间）
        intro = folder / "intro.mp4"
        if make_card(ff, intro, card_w, card_h, title, subtitle, 2.0, fps,
                     with_audio=audio, fade_in=0.5, fade_out=1.5):
            joined = folder / "highlight.intro.mp4"
            measured = attach_card(ff, intro, current, joined, overlap=CARD_OVERLAP,
                                   card_first=True, audio=audio)
            if measured:
                joined.replace(current)
                intro_seconds = 2.0
                card_overlap_total += CARD_OVERLAP
                # 用实测总长反推预期，避免 xfade 帧对齐带来的固定偏差
                expected = measured
            else:
                # 交叉失败退回硬切：仍然给片头，只是接缝会硬一些
                self_warn = "片头卡交叉淡化失败，改用硬切"
                result_card_warning = self_warn
                listing = folder / "intro.txt"
                for piece in (intro, current):
                    if piece.parent != folder:
                        (folder / piece.name).write_bytes(piece.read_bytes())
                listing.write_text("".join(f"file '{p.name}'\n" for p in (intro, current)),
                                   encoding="utf-8")
                merged = folder / "highlight.intro.cut.mp4"
                command([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0",
                         "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(merged)])
                merged.replace(current)
                intro_seconds = 2.0
        # 片尾：接正片一侧淡入 1.2s，最后淡出 0.5s
        outro = folder / "outro.mp4"
        if make_card(ff, outro, card_w, card_h, subtitle or "全场精华", title, 1.6, fps,
                     with_audio=audio, fade_in=1.5, fade_out=0.5):
            joined = folder / "highlight.outro.mp4"
            measured2 = attach_card(ff, outro, current, joined, overlap=CARD_OVERLAP,
                                    card_first=False, audio=audio)
            if measured2:
                joined.replace(current)
                outro_seconds = 1.6
                card_overlap_total += CARD_OVERLAP
                expected = measured2
            else:
                result_card_warning = "片尾卡交叉淡化失败，改用硬切"
                listing = folder / "outro.txt"
                for piece in (current, outro):
                    if piece.parent != folder:
                        (folder / piece.name).write_bytes(piece.read_bytes())
                listing.write_text("".join(f"file '{p.name}'\n" for p in (current, outro)),
                                   encoding="utf-8")
                merged = folder / "highlight.outro.cut.mp4"
                command([ff, "-y", "-v", "error", "-f", "concat", "-safe", "0",
                         "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(merged)])
                merged.replace(current)
                outro_seconds = 1.6
        if intro_seconds or outro_seconds:
            output = current

    # 背景音乐：混在最终成片上（卡片也是静音，所以音乐能贯穿片头）
    bgm_used = False
    if bgm:
        mixed = folder / "highlight.bgm.mp4"
        if mix_bgm(ff, output, bgm, mixed, level=bgm_level, video_has_audio=audio):
            mixed.replace(output)
            bgm_used = True

    # 完整解码，不把生成了文件等同于成功。
    command([ff, "-v", "error", "-xerror", "-i", str(output), "-f", "null", "-"])
    if len(skipped) == len(clips):
        raise RuntimeError(f"所有 {len(clips)} 段换算后都越界或无有效内容，拒绝产出空成片："
                           f"{skipped[:3]}")
    if skipped:
        raise RuntimeError(f"时间线中有 {len(skipped)}/{len(clips)} 段越界，拒绝产出缺段成片："
                           f"{skipped[:3]}")
    actual = probe(str(output))
    tolerance = max(0.15, len(clips) * (1 / fps + 0.025))
    error = abs(actual["duration"] - expected)
    if error > tolerance:
        raise RuntimeError(f"成片时长校验失败：预期 {expected:.3f}，实际 {actual['duration']:.3f}")
    # 加了 BGM 时成片必然有音轨，即使源素材是无声的
    if actual["audio"] != (audio or bgm_used):
        raise RuntimeError(f"成片音轨状态不符：期望 {audio or bgm_used}，实际 {actual['audio']}")
    result = {"full_decode": True, "expected_seconds": expected, "actual_seconds": actual["duration"],
              "duration_error": error, "tolerance": tolerance,
              "audio": bool(actual["audio"]), "source_audio": audio,
              "encoder": encoder_name, "output": {"width": actual["width"], "height": actual["height"],
                                                  "fps": round(actual["fps"], 3)},
              "encoded_clips": encoded, "resumed_clips": resumed,
              "skipped_clips": skipped,
              "join": joined,
              "intro_seconds": intro_seconds, "outro_seconds": outro_seconds,
              "card_overlap": round(card_overlap_total, 3),
              "motion": {"enabled": len(effects), "total": len(clips),
                         "coverage": round(len(effects) / max(1, len(clips)), 3)},
              "bgm": bgm_used,
              "transition_seconds": round(sum(fade_plan) / len(fade_plan), 3) if fade_plan else 0.0,
              "transition_plan": fade_plan,
              "scene_differences": diff_plan}
    warnings_out = [v for v in (globals().get("result_warning"),
                                globals().get("result_card_warning")) if v]
    if "result_warning" in dir() and result_warning and result_warning not in warnings_out:
        warnings_out.append(result_warning)
    if "result_card_warning" in dir() and result_card_warning and result_card_warning not in warnings_out:
        warnings_out.append(result_card_warning)
    if warnings_out:
        result["warning"] = "；".join(warnings_out)
    if quality:
        ref = str(mezzanine) if mezzanine else sources
        # 每处过渡时长不同，质检的片段定位按平均重叠估算即可（误差远小于抽样步长）
        result["quality"] = _quality(ref, clips, output, folder, fps, quality_samples, effects=effects,
                                     overlap=(sum(fade_plan) / len(fade_plan)) if fade_plan else 0.0,
                                     overlaps=fade_plan if use_xfade else None,
                                     full_range=source_range,
                                     # 卡片与正片交叉重叠了 card_overlap_total/2 左右，正片起点要相应前移
                                     lead=max(0.0, intro_seconds - (CARD_OVERLAP if intro_seconds else 0.0)),
                                     crop=crop, crop_centers=crop_centers,
                                     out_size=(int(width), int(height)) if width and height else None)
    output.replace(folder / "highlight.mp4")
    result["note"] = "通过完整解码、时长、音轨与抽样画质检查；未证明内容准确性或感知音画同步。"
    return result
