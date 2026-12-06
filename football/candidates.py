"""L2 决策层 · 候选生成：规则峰、周期窗口、检测变化、球轨迹与空档补齐。

输入是 L1 的契约文件（signals.json / detections.json 的内存形式），
输出是候选窗口列表；不包含任何模型调用与文件读写。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from prototype import auto_highlight as baseline
from .intervals import coverage

if TYPE_CHECKING:
    from .pipeline import Config

FOCUS_SOURCES = {"signal", "detection_change", "ball_track_change"}


def mode_is_fixed(signals: dict) -> bool:
    return signals.get("mode") == "sideline"


def _window_around(t: float, grid, strength, cfg: "Config", duration: float) -> tuple[float, float]:
    """按活动曲线自适应窗口：高活动区加前后文；不把 3 秒动作拉成 16 秒。"""
    if len(strength) == 0:
        return max(0.0, t - cfg.min_seconds / 2), min(duration, t + cfg.min_seconds / 2)
    low, high = max(0.0, t - cfg.window_seconds / 2), min(duration, t + cfg.window_seconds / 2)
    index = int(np.clip(np.searchsorted(grid, t), 0, len(strength) - 1))
    threshold = float(strength[index]) * .45
    left = right = index
    if threshold > 0:
        while left > 0 and grid[left - 1] >= low and strength[left - 1] >= threshold:
            left -= 1
        while right < len(strength) - 1 and grid[right + 1] <= high and strength[right + 1] >= threshold:
            right += 1
    span = float(grid[right]) - float(grid[left])
    length = min(cfg.window_seconds, max(cfg.min_seconds + 3.0, span + 4.0))
    start = max(0.0, t - length / 2)
    end = min(duration, start + length)
    return max(0.0, end - length), end


def candidates(signals: dict, detections: list[dict], cfg: "Config", duration: float) -> list[dict]:
    grid, score = np.asarray(signals["grid"]), np.asarray(signals["score"])
    score = np.nan_to_num(score, nan=0, posinf=0, neginf=0)
    strength = baseline.norm(score)
    centers = []
    # 规则峰与周期性语义检查并行，避免只用声音筛选。
    for index in np.argsort(strength)[::-1]:
        if strength[index] < 0.2:
            break
        t = float(grid[index])
        if all(abs(t - c[0]) >= cfg.window_seconds * .6 for c in centers):
            centers.append((t, "signal"))
    for t in np.arange(min(duration / 2, cfg.window_seconds / 2), duration, cfg.scan_stride):
        if all(abs(t - c[0]) >= cfg.window_seconds * .35 for c in centers):
            centers.append((float(t), "periodic"))
    # 目标出现/数量的明显变化仅提供候选，不等同于精彩事件。
    previous = None
    last_ball = None
    for row in detections:
        balls = sum(b["class"] == 32 for b in row["boxes"])
        people = sum(b["class"] == 0 for b in row["boxes"])
        if previous is not None and (balls > previous[0] or abs(people - previous[1]) >= 5):
            t = row["t"]
            if all(abs(t - c[0]) >= cfg.window_seconds * .5 for c in centers):
                centers.append((t, "detection_change"))
        previous = balls, people
        # 同一 track 的短时归一化位移，仅固定机位使用，绝不当作物理球速。
        ball = next((b for b in row["boxes"] if b["class"] == 32 and b.get("track_id") is not None), None)
        if ball and mode_is_fixed(signals):
            a, b, c, d = ball["xyxy"]
            current = (row["t"], ball["track_id"], (a + c) / (2 * row["width"]), (b + d) / (2 * row["height"]))
            if last_ball and current[1] == last_ball[1] and 0 < current[0] - last_ball[0] <= 1:
                displacement = math.hypot(current[2] - last_ball[2], current[3] - last_ball[3])
                if .015 <= displacement <= .25 and all(abs(row["t"] - c[0]) >= cfg.window_seconds * .5 for c in centers):
                    centers.append((row["t"], "ball_track_change"))
            last_ball = current
    result = []
    for t, source in sorted(centers):
        start, end = _window_around(t, grid, strength, cfg, duration)
        local = (grid >= start) & (grid <= end)
        activity = float(strength[local].max()) if local.any() else 0
        result.append({"id": len(result) + 1, "start": start, "end": end, "peak": t,
                       "source": source, "activity": activity,
                       "level": "focus" if source in FOCUS_SOURCES else "probe"})
    # 把已有候选的空档补成窗口；覆盖不依赖声音或目标能否被检测。
    gaps = coverage([(c["start"], c["end"]) for c in result], duration)["gaps"]
    for a, b in gaps:
        cursor = a
        while cursor < b - 1e-7:
            start = max(0, min(cursor, duration - cfg.window_seconds))
            end = min(duration, start + cfg.window_seconds)
            local = (grid >= start) & (grid <= end)
            result.append({"start": start, "end": end, "peak": (start + end) / 2, "source": "coverage_gap",
                           "activity": float(strength[local].max()) if local.any() else 0,
                           "level": "probe"})
            cursor = end
    result.sort(key=lambda c: (c["start"], c["end"], c["source"]))
    for i, event in enumerate(result, 1):
        event["id"] = i
    return result


def _pick_events(events: list[dict], budget: int, min_activity: float) -> list[dict]:
    """两级筛选：规则/检测命中优先，其余按足球证据与活动量补到预算上限。"""
    def priority(event: dict):
        ball = int(event.get("ball_evidence", {}).get("observations", 0) or 0)
        focus = 1 if event.get("level", "focus") == "focus" else 0
        # 实测：门前锚点候选的复核正例率只有 30%（2.7K）/ 0%（固定机位），
        # 低于全体平均 51%/27%。锚点不再提权——它只是提示模型看门外，
        # 不是优先占用预算的理由（否则会挤掉更有希望的候选）。
        return focus, min(1.0, ball / 3), float(event.get("activity", 0))

    picked = []
    for event in sorted(events, key=priority, reverse=True):
        if len(picked) >= budget:
            break
        evidence = int(event.get("ball_evidence", {}).get("observations", 0) or 0)
        if (event.get("level", "focus") != "focus" and float(event.get("activity", 0)) < min_activity
                and not evidence):
            continue
        picked.append(event)
    return picked


def cluster_events(events: list[dict], overlap: float = .5) -> list[list[dict]]:
    """把时间重叠超过阈值（按较短窗口计）的候选聚成簇。

    同一动作常被多个重叠候选覆盖；簇内只复核一次，结论共享，
    把复核预算省给未覆盖的时间窗口。按起始时间排序后链式合并：
    A-B 重叠、B-C 重叠时三者同簇。"""
    clusters: list[list[dict]] = []
    for event in sorted(events, key=lambda e: (e["start"], e["end"])):
        if clusters:
            last = clusters[-1]
            start = min(e["start"] for e in last)
            end = max(e["end"] for e in last)
            inter = min(end, event["end"]) - max(start, event["start"])
            shorter = min(event["end"] - event["start"], end - start)
            if inter > 0 and shorter > 0 and inter / shorter > overlap:
                last.append(event)
                continue
        clusters.append([event])
    return clusters


def review_queue(events: list[dict], budget: int, min_activity: float) -> list[tuple[dict, list[dict]]]:
    """簇合并后的复核队列：每个元素是 (代表窗口, 簇内全部窗口)。

    代表窗口取簇内活动量最高者，并把簇内最强的足球证据并入它的证据字段，
    使两级筛选看到的是整个簇的证据强度。模型调用次数 = 队列长度。"""
    reps = []
    for cluster in cluster_events(events):
        rep = max(cluster, key=lambda e: (float(e.get("activity", 0)),
                                          int(e.get("ball_evidence", {}).get("observations", 0) or 0)))
        if len(cluster) > 1:
            obs = max(int(e.get("ball_evidence", {}).get("observations", 0) or 0) for e in cluster)
            rep = {**rep, "ball_evidence": {**rep.get("ball_evidence", {}), "observations": obs}}
        reps.append((rep, cluster))
    picked = _pick_events([rep for rep, _ in reps], budget, min_activity)
    picked_ids = {id(rep) for rep in picked}
    return [(rep, cluster) for rep, cluster in reps if id(rep) in picked_ids]


def needs_dense_review(event: dict, review: dict) -> bool:
    """冲突触发复核，不能仅凭活动量把 none 改成精彩。"""
    uncertain = review["event"] == "unknown" or .25 <= review["value"] < .5
    conflict = review["event"] == "none" and (event["activity"] >= .75 or event.get("ball_evidence", {}).get("observations", 0) > 0)
    return uncertain or conflict
