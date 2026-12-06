"""球门几何锚点：固定机位下的球门区域估计与球进门时刻检测。

思路（零额外模型、零标注）：
- 固定机位 → 球门位置整场恒定，用跨帧时间投票抑制噪声；
- 球门 = 两根白色立柱 + 横梁：在低区画面找高亮长竖线对，顶部有高亮横线连接；
- 进球锚点 = 球（检测轨迹）以明显速度从门外进入门区，随后消失或骤停。

只输出"锚点提示"，不做最终进球判决——确认仍交给语义复核（多路投票原则）。
球门检测失败只降级该环节，不影响主流程。
"""
from __future__ import annotations

import math

import numpy as np

from . import media

# 几何参数（按 640 宽分析帧的归一化比例；低照度时立柱亮度可能只有 140~160，
# 固定阈值会整体失效，所以阈值按亮度分位自适应并用几何与时间投票抑制噪声）
_ANALYSIS_WIDTH = 640
_BAND_TOP, _BAND_BOTTOM = 0.15, 0.90
_MIN_POST_RUN = 0.08                       # 立柱连续高亮长度 ≥ 画面高 8%（远球门）
_MIN_WIDTH, _MAX_WIDTH = 0.03, 0.55        # 两门柱间距占画面宽的比例
_MIN_ASPECT, _MAX_ASPECT = 0.4, 4.0        # 门宽/门高的合理范围
_MAX_HEIGHT = 0.35                         # 球门高度不超过画面 35%（排除围栏/灯杆）
_MIN_GROUND_Y = 0.45                       # 球门必须落在画面下半部（排除灯杆横梁）
_BAR_FILL = 0.55                           # 横梁高亮覆盖率
_GAP = 2                                   # 立柱抗锯齿/压缩造成的亮度缺口容忍
_MAX_INNER_WHITE = 0.35                    # 门内下部白色占比上限（真实球门内是草地/球网）
_MIN_WIDTH_RATIO = 0.05                    # 门宽至少占画面 5%（更小的“框”多为白线误判）
_QUANT = 0.05                              # 跨帧投票的位置量化步长


def _goal_candidates(gray: np.ndarray) -> list[tuple[float, float, float, float]]:
    """单帧球门候选：高亮竖线对 + 顶部横梁，返回归一化 (x0, y0, x1, y1)。"""
    h, w = gray.shape
    top, bottom = int(h * _BAND_TOP), int(h * _BAND_BOTTOM)
    band = gray[top:bottom]
    threshold = min(200.0, max(110.0, float(np.percentile(band, 96))))
    bright = band > threshold
    # 纵向闭运算桥接抗锯齿与压缩造成的 1~2px 亮度缺口
    closed = bright.copy()
    for k in range(1, _GAP + 1):
        closed[k:] |= bright[:-k]

    # 每列最长的连续高亮竖段（起始行、长度）
    posts = []
    for x in range(w):
        col = closed[:, x]
        run_start, run_len, best_start, best_len = 0, 0, 0, 0
        for y, on in enumerate(col):
            if on:
                if run_len == 0:
                    run_start = y
                run_len += 1
                if run_len > best_len:
                    best_start, best_len = run_start, run_len
            else:
                run_len = 0
        if best_len >= _MIN_POST_RUN * h:
            posts.append((x, best_start + top, best_len))
    boxes = []
    for i, (xl, yl, ll) in enumerate(posts):
        for xr, yr, lr in posts[i + 1:]:
            if not (_MIN_WIDTH * w <= xr - xl <= _MAX_WIDTH * w):
                continue
            bar_y, bar_bottom = min(yl, yr), max(yl + ll, yr + lr)
            box_w, box_h = (xr - xl) / w, min(bar_bottom, h) / h - bar_y / h
            if box_h <= 0 or box_h > _MAX_HEIGHT or not (_MIN_ASPECT <= box_w / box_h <= _MAX_ASPECT):
                continue
            if min(bar_bottom, h) / h < _MIN_GROUND_Y:
                continue
            # 横梁：两柱顶端附近存在横贯的高亮行
            for y in range(bar_y, min(bar_y + int(0.05 * h), bottom)):
                if bright[y - top, xl:xr + 1].mean() >= _BAR_FILL:
                    # 门内下部必须是空的（草地/球网）：如果框内大部分都是白色，
                    # 那这个“框”就是一根被误当边框的白线（场地弧线/中圈线）。
                    inner_top = y + int(max(1, bar_bottom - y) * 0.7)
                    inner = bright[max(0, inner_top - top):max(0, min(bar_bottom, h) - top), xl:xr + 1]
                    if inner.size and float(inner.mean()) > _MAX_INNER_WHITE:
                        break
                    if (xr - xl) / w < _MIN_WIDTH_RATIO:
                        break
                    boxes.append((xl / w, y / h, xr / w, min(bar_bottom, h) / h))
                    break
    return boxes


def estimate_goal_regions(proxy_path: str, duration: float, samples: int = 48,
                          min_support: float = 0.2) -> list[dict]:
    """跨帧时间投票估计球门区域（固定机位球门位置恒定）。

    返回按支持度排序的区域列表（最多 2 个），坐标为归一化 xyxy，
    support 为支持帧占比。没有稳定球门时返回空列表。
    """
    times = np.linspace(duration * 0.04, duration * 0.96, max(8, samples))
    votes: dict[tuple, dict] = {}
    counted = 0
    for index, t in enumerate(times):
        try:
            frame = media.frames_at(proxy_path, [float(t)], width=_ANALYSIS_WIDTH)[0]
        except Exception:
            continue
        counted += 1
        gray = np.asarray(frame.convert("L"), dtype=np.float32)
        # 同一帧内同一量化框只计一票，避免重叠候选重复计数
        for key in {tuple(round(v / _QUANT) for v in box) for box in _goal_candidates(gray)}:
            entry = votes.setdefault(key, {"box": tuple(k * _QUANT for k in key), "frames": set()})
            entry["frames"].add(index)
    if counted == 0:
        return []
    # 逐帧检测的位置抖动会让同一球门的票分散到相邻量化键，先按中心距聚类计票，
    # 否则采样越密每个键的占比越低，稳定球门反而被支持率阈值误杀。
    # 聚类按帧号并集计票，同一帧不会被同一组重复计入。
    entries = sorted(votes.values(), key=lambda e: -len(e["frames"]))
    merged: list[dict] = []
    for entry in entries:
        box = entry["box"]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for group in merged:
            g = group["box"]
            if abs(cx - (g[0] + g[2]) / 2) < _QUANT * 1.5 and abs(cy - (g[1] + g[3]) / 2) < _QUANT * 1.5:
                group["frames"] |= entry["frames"]
                break
        else:
            merged.append({"box": box, "frames": set(entry["frames"])})
    regions = []
    for group in sorted(merged, key=lambda e: -len(e["frames"])):
        support = len(group["frames"]) / counted
        if support < min_support:
            continue
        x0, y0, x1, y1 = group["box"]
        # 已选区域不重复（中心距过近视为同一球门）
        if any(abs((x0 + x1) / 2 - (r["box"][0] + r["box"][2]) / 2) < 0.15 for r in regions):
            continue
        regions.append({"box": [round(v, 4) for v in (x0, y0, x1, y1)],
                        "support": round(support, 3)})
        if len(regions) == 2:
            break
    return regions


def goal_mouth_pressure(detections: list[dict], regions: list[dict],
                        min_people: int = 3, min_seconds: float = 2.0,
                        margin: float = 0.08, dedupe: float = 20.0) -> list[dict]:
    """球门前人数持续超阈 → 门前混战锚点。

    代理分辨率下小球经常被漏检，但人的检测是可靠的；球门前持续聚集
    （抢点、混战、角球）是危险进攻的稳定代理信号。用脚底位置（框底边）
    判断“在球门前”，比框心更贴近实际站位。锚点只提示复核，不是进球判决。
    """
    anchors = []
    run_start = None
    last_t = 0.0
    for row in detections:
        count = 0
        for b in row["boxes"]:
            if b["class"] != 0:
                continue
            a, bb, c, d = b["xyxy"]
            foot_x, foot_y = (a + c) / (2 * row["width"]), d / row["height"]
            if any(_inside(foot_x, foot_y, r["box"], margin=margin) for r in regions):
                count += 1
        if count >= min_people:
            if run_start is None:
                run_start = row["t"]
            last_t = row["t"]
        else:
            if run_start is not None and last_t - run_start >= min_seconds:
                if not anchors or run_start - anchors[-1]["t"] > dedupe:
                    anchors.append({"t": round(run_start, 3), "kind": "goal_pressure",
                                    "seconds": round(last_t - run_start, 2)})
            run_start = None
    if run_start is not None and last_t - run_start >= min_seconds:
        if not anchors or run_start - anchors[-1]["t"] > dedupe:
            anchors.append({"t": round(run_start, 3), "kind": "goal_pressure",
                            "seconds": round(last_t - run_start, 2)})
    return anchors


def _inside(x: float, y: float, box, margin: float = 0.0) -> bool:
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def ball_enters_goal(detections: list[dict], regions: list[dict],
                     min_speed: float = 0.15, dedupe: float = 8.0) -> list[dict]:
    """球轨迹从门外高速进入门区（随后可消失或骤停）→ 进球锚点。

    detections 为代理上的采样检测行（含归一化前的 xyxy 与画面宽高）。
    min_speed 为归一化坐标/秒；锚点只做复核提示，不是进球判决。
    """
    anchors = []
    prev = None
    for row in detections:
        ball = next((b for b in row["boxes"] if b["class"] == 32), None)
        current = None
        if ball:
            a, b, c, d = ball["xyxy"]
            current = ((a + c) / (2 * row["width"]), (b + d) / (2 * row["height"]))
        if prev and current:
            dt = row["t"] - prev[0]
            if dt > 0:
                speed = math.hypot(current[0] - prev[1], current[1] - prev[2]) / dt
                for region in regions:
                    box = region["box"]
                    if (speed >= min_speed and _inside(*current, box, margin=0.02)
                            and not _inside(prev[1], prev[2], box, margin=0.02)):
                        if not anchors or row["t"] - anchors[-1]["t"] > dedupe:
                            anchors.append({"t": round(row["t"], 3), "kind": "ball_entry",
                                            "box": box, "speed": round(speed, 3)})
        if current:
            prev = (row["t"], *current)
    return anchors
