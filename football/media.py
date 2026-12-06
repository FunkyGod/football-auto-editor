from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image

from prototype.auto_highlight import find_ffmpeg


def command(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[-5000:])


def probe(path: str) -> dict:
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("文件没有视频轨道")
        stream = container.streams.video[0]
        start = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        duration = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / av.time_base
        if duration <= 0:
            raise ValueError("无法读取视频时长")
        return {"duration": duration, "width": stream.width, "height": stream.height,
                "fps": float(stream.average_rate or 30), "video_start": start,
                "audio": bool(container.streams.audio), "codec": stream.codec_context.name,
                "time_base": str(stream.time_base), "frame_count": stream.frames}


HDR_TRANSFERS = {"arib-std-b67", "smpte2084", "smpte428", "bt2020-10", "bt2020-12"}
DELIVERY_MODES = {"auto", "source", "1080p", "4k", "vertical"}
ENCODERS = {"auto", "x264", "nvenc"}

# 竖屏裁切后允许的最大放大倍数：超过这个倍数画质明显下降
VERTICAL_MAX_UPSCALE = 1.5

_INSPECT: dict[tuple, dict] = {}


def describe(path: str | Path) -> dict:
    """解析 ffmpeg 元数据：旋转、像素格式、HDR、码率。每个文件版本只探测一次。"""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    if key in _INSPECT:
        return dict(_INSPECT[key])
    found = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(resolved)], capture_output=True)
    text = found.stderr.decode("utf-8", errors="replace")
    line = next((row for row in text.splitlines() if ": Video: " in row), "")
    detail = {"rotation": 0.0, "codec": "", "pix_fmt": "", "color_space": "",
              "color_primaries": "", "color_transfer": "", "bit_rate": 0,
              "hdr": False, "bit_depth": 8, "full_range": False}
    rotation = re.search(r"rotation of (-?[\d.]+) degrees", text)
    if rotation:
        detail["rotation"] = float(rotation.group(1))
    codec = re.search(r"Video: ([A-Za-z0-9_]+)", line)
    if codec:
        detail["codec"] = codec.group(1)
    pixel = re.search(r",\s*(yuv[0-9a-z]+|nv[0-9]+[a-z]*|p0[0-9]+[a-z]*|gbr[a-z0-9]*|rgb[0-9a-z]*)"
                      r"(?:\(([^)]*)\))?", line)
    if pixel:
        detail["pix_fmt"] = pixel.group(1)
        parts = [part.strip() for part in (pixel.group(2) or "").split("/") if part.strip()]
        if len(parts) >= 2:
            detail["color_space"] = parts[1]
        if len(parts) >= 3:
            detail["color_primaries"] = parts[2]
        if len(parts) >= 4:
            detail["color_transfer"] = parts[3]
        elif parts and parts[-1] in HDR_TRANSFERS:
            detail["color_transfer"] = parts[-1]
    bitrate = re.search(r"bitrate:\s*(\d+) kb/s", text)
    if bitrate:
        detail["bit_rate"] = int(bitrate.group(1)) * 1000
    # yuvj* 前缀表示 JPEG/full range（0-255）；手机素材常见。
    # 分享到平台前必须转成 limited（16-235），否则播放器按 limited 解释会发白、对比度变低。
    detail["full_range"] = str(detail.get("pix_fmt", "")).startswith("yuvj")
    detail["hdr"] = detail["color_transfer"] in HDR_TRANSFERS
    if "10" in detail["pix_fmt"] or "12" in detail["pix_fmt"]:
        detail["bit_depth"] = 10
    elif "16" in detail["pix_fmt"]:
        detail["bit_depth"] = 16
    if len(_INSPECT) > 32:
        _INSPECT.pop(next(iter(_INSPECT)))
    _INSPECT[key] = detail
    return dict(detail)


def delivery_plan(info: dict, mode: str = "auto", fps: float = 30) -> dict:
    """交付规格：只降不升；宽高比差 3% 以内直接缩放，避免全景素材出现细黑边。"""
    if mode not in DELIVERY_MODES:
        raise ValueError("交付规格无效")
    width, height = int(info["width"]), int(info["height"])
    rotation = float(info.get("rotation") or 0)
    if round(abs(rotation)) % 180 == 90:
        width, height = height, width
    portrait = height > width
    boxes = {"source": None, "1080p": (1080, 1920) if portrait else (1920, 1080),
             "4k": (2160, 3840) if portrait else (3840, 2160)}
    if mode == "vertical":
        # 竖屏分享（9:16）：从横屏素材里裁出竖版，不是加黑边。
        # 竖切宽度只有源高的 9/16（1080p 源约 608px），硬放大到 1080 会明显发糊，
        # 所以限制放大倍数：宁可输出 900x1600 这类偏小尺寸，也不糊。
        crop_w = min(width, float(height) * 1080 / 1920)
        # 吸附到标准竖屏档位，避免输出 910x1618 这类非标尺寸（平台会二次缩放）
        out_w = 540
        for step in (1080, 720, 540):
            if crop_w * VERTICAL_MAX_UPSCALE >= step:
                out_w = step
                break
        out_h = int(round(out_w * 1920 / 1080)) // 2 * 2
        return {"mode": mode, "source_width": width, "source_height": height,
                "width": out_w, "height": out_h, "fps": float(fps),
                "scale": True, "pad": False, "crop": True,
                "upscale": round(out_w / crop_w, 3) if crop_w else 1.0,
                "tonemap": bool(info.get("hdr")), "bit_depth": int(info.get("bit_depth", 8))}
    box = boxes.get(mode)
    if mode == "auto" and max(width, height) > 1920:
        box = (1080, 1920) if portrait else (1920, 1080)
    target_w, target_h, pad = width, height, False
    if box:
        factor = min(box[0] / width, box[1] / height)
        if factor < 0.999:
            if abs(width / height - box[0] / box[1]) <= 0.03:
                target_w, target_h = box
            else:
                target_w = int(round(width * factor)) // 2 * 2
                target_h = int(round(height * factor)) // 2 * 2
                pad = True
    return {"mode": mode, "source_width": width, "source_height": height,
            "width": target_w, "height": target_h, "fps": float(fps),
            "scale": (target_w, target_h) != (width, height), "pad": pad, "crop": False,
            "tonemap": bool(info.get("hdr")), "bit_depth": int(info.get("bit_depth", 8))}


def crop_window(source_w: int, source_h: int, target_w: int, target_h: int,
                center: float = 0.5) -> tuple[int, int, int, int]:
    """竖屏裁切窗口：保持目标宽高比，横向按重心定位，纵向尽量保留场地。

    center 是水平重心（0~1）。足球广角画面里这个值来自检测到的人/球位置，
    死板居中会把进攻一侧裁掉。
    """
    ratio = target_w / target_h
    if source_w / source_h > ratio:
        # 源更宽：裁两侧
        crop_w = int(round(source_h * ratio)) // 2 * 2
        crop_h = source_h
    else:
        # 源更高：裁上下（少见）
        crop_w = source_w
        crop_h = int(round(source_w / ratio)) // 2 * 2
    max_x = max(0, source_w - crop_w)
    x0 = int(round(max_x * min(1.0, max(0.0, center)))) // 2 * 2
    y0 = max(0, (source_h - crop_h) // 2) // 2 * 2
    return x0, y0, crop_w, crop_h


def check_space(folder: Path, duration: float, plan: dict, mezzanine: bool = False) -> dict:
    """预留代理、母版、片段与成片空间；宁可提前失败，也不在渲染中途炸。"""
    usage = shutil.disk_usage(folder)
    proxy_bytes = duration * 0.08e6
    mezzanine_bytes = duration * 2.6e6 if mezzanine and plan.get("scale") else 0
    clip_bytes = min(duration, 600) * 5.0e6
    required = proxy_bytes + mezzanine_bytes + clip_bytes + 1.0e9
    result = {"free_bytes": usage.free, "required_bytes": int(required),
              "tight": usage.free < required * 1.5}
    if usage.free < required:
        raise ValueError(
            f"磁盘空间不足：需要约 {required / 1e9:.1f}GB（代理+母版+片段），"
            f"可用 {usage.free / 1e9:.1f}GB。请清理或指定其他输出目录")
    return result


def proxy(src: str, out: Path) -> None:
    # FFmpeg 自动处理显示旋转；固定尺寸只限制长边，不放大小素材。
    command([find_ffmpeg(), "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-an",
             "-vf", "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(out)])


def samples(path: str, fps: float = 2.0):
    """顺序解码，返回相对于视频首时间戳的真实 PTS；不累计帧号误差。"""
    next_time = 0.0
    with av.open(path) as container:
        stream = container.streams.video[0]
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            absolute = float(frame.pts * frame.time_base)
            if origin is None:
                origin = absolute
            t = absolute - origin
            if t + 1e-6 < next_time:
                continue
            yield t, frame.to_ndarray(format="bgr24")
            next_time = t + 1 / fps


@dataclass
class TimedFrame:
    requested: float
    actual: float
    image: Image.Image


class WindowReader:
    """每个窗口一次寻址、顺序解码；按文件版本缓存，有界保存采样画面。"""
    def __init__(self, max_bytes: int = 32 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.cache = OrderedDict()
        self.bytes = 0
        self.opens = 0
        self.hits = 0
        self.rotations = OrderedDict()

    def read(self, src: str, times: list[float], width: int | None = 448) -> list[TimedFrame]:
        if not times:
            return []
        if any(not math.isfinite(t) or t < 0 for t in times):
            raise ValueError("采样时间必须为非负有限数")
        path = Path(src).resolve()
        stat = path.stat()
        prefix = (str(path), stat.st_size, stat.st_mtime_ns, width)
        keys = [(*prefix, float(t)) for t in times]
        result = {}
        for key in keys:
            if key in self.cache:
                result[key] = self.cache[key]
                self.cache.move_to_end(key)
                self.hits += 1
        missing = sorted({key[-1] for key in keys if key not in result})
        if missing:
            file_key = prefix[:3]
            if file_key not in self.rotations:
                # PyAV 19 的部分 MP4 容器不会把流级 DISPLAYMATRIX 传给 frame.rotation。
                # 每个文件版本只探测一次，不对每个采样点启动外部进程。
                meta = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True)
                match = re.search(r"rotation of (-?[\d.]+) degrees", meta.stderr.decode("utf-8", errors="replace"))
                self.rotations[file_key] = float(match.group(1)) if match else 0
                if len(self.rotations) > 16:
                    self.rotations.popitem(last=False)
            display_rotation = self.rotations[file_key]
            self.opens += 1
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0
                # Seek 到目标前关键帧，之后用真实 PTS 定位，支持可变帧率。
                total = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / av.time_base
                seek_time = max(0, missing[0] - .1)
                if total > 0:
                    seek_time = min(seek_time, max(0, total - .5))
                container.seek(int((origin + seek_time) / stream.time_base), stream=stream, backward=True)
                index = 0
                last = None

                def save(t, frame, actual):
                    image = frame.to_image().convert("RGB")
                    rotation = frame.rotation or display_rotation
                    if rotation:
                        image = image.rotate(rotation, expand=True)
                    if width and image.width != width:
                        image = image.resize((width, max(1, round(image.height * width / image.width))))
                    key = (*prefix, t)
                    item = TimedFrame(t, actual, image)
                    result[key] = item
                    size = image.width * image.height * 3
                    if size <= self.max_bytes:
                        self.cache[key] = item
                        self.bytes += size
                        while self.bytes > self.max_bytes:
                            _, old = self.cache.popitem(last=False)
                            self.bytes -= old.image.width * old.image.height * 3

                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    actual = float(frame.pts * frame.time_base) - origin
                    last = (frame, actual)
                    while index < len(missing) and actual + 1e-7 >= missing[index]:
                        save(missing[index], frame, actual)
                        index += 1
                    if index == len(missing):
                        break
                if last is None:
                    raise RuntimeError("窗口没有可解码画面")
                # 尾部目标超出最后一帧时返回末帧，并明确它的真实时间，不虚构目标时间。
                for t in missing[index:]:
                    save(t, *last)
        return [result[key] for key in keys]


def frames_at(src: str, times: list[float], width: int = 448) -> list[Image.Image]:
    """兼容旧调用；新分析代码使用 WindowReader 获取实际采样时间。"""
    return [f.image for f in WindowReader().read(src, times, width)]


def render(*args, **kwargs):
    """兼容旧导入路径；实现在 render.py（缓存粒度要求它独立成模块）。"""
    from .render import render as _render
    return _render(*args, **kwargs)


def concat_xfade(*args, **kwargs):
    from .render import concat_xfade as _concat
    return _concat(*args, **kwargs)


def psnr(reference, sample):
    from .render import psnr as _psnr
    return _psnr(reference, sample)


def mezzanine(*args, **kwargs):
    """兼容旧导入路径；实现在 render.py。"""
    from .render import mezzanine as _mezzanine
    return _mezzanine(*args, **kwargs)
