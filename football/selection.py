"""L2 决策层 · 选段编排：证据融合打分、重叠合并、时间区间 NMS 与时长预算。

只依赖候选事件（含复核结论）与配置；改动本模块只会让选段与渲染阶段失效，
不影响上游的信号、检测与语义复核缓存。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .intervals import around

if TYPE_CHECKING:
    from .pipeline import Config

# 短段阈值：连续入选片段全是这个长度以下会有碎剪感。
SHORT_CLIP = 4.0

# 未复核片段最多占成片预算的比例（实测这类片段误选率高）。
UNVERIFIED_SHARE = 0.25


def _with_real(clip: dict, start: float, end: float, offset: float) -> dict:
    """把虚拟时间的片段补上该源内的真实时间。

    所有进入最终列表的路径都必须经过这里：漏掉 real_* 时渲染会拿虚拟时间
    去源文件切片，多素材场景会切到完全错误的位置（实测第二源会切到 1000s）。
    """
    return {**clip, "start": start, "end": end,
            "real_start": max(0.0, start - offset), "real_end": max(0.0, end - offset)}


def _strength_curve(signals: dict | None):
    """选段可用的活动曲线；没有信号时返回 None，退回固定上下文。"""
    if not signals:
        return None
    grid = np.asarray(signals.get("grid") or [], dtype=float)
    score = np.nan_to_num(np.asarray(signals.get("score") or [], dtype=float), nan=0, posinf=0, neginf=0)
    if len(grid) < 3 or len(grid) != len(score):
        return None
    return grid, score


def _snap_to_valley(t: float, grid, score, radius: float = 1.5) -> float:
    """在 ±radius 秒内吸附到活动量最低点：动作起止往往对应活动谷底。"""
    local = (grid >= t - radius) & (grid <= t + radius)
    if not local.any():
        return t
    candidates_idx = np.flatnonzero(local)
    return float(grid[candidates_idx[np.argmin(score[candidates_idx])]])


def pacing_filter(selected: list[dict], pool_by_score: list[dict], cfg: "Config") -> list[dict]:
    """连续 3 段以上都是碎短段时，舍弃其中最低分的一段并用备选补齐预算。"""
    def key(c):
        return (round(c["start"], 3), round(c["end"], 3))

    selected = sorted(selected, key=lambda c: c["start"])
    runs: list[list[int]] = []
    for i, clip in enumerate(selected):
        if clip["end"] - clip["start"] <= SHORT_CLIP:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
    drop_idx: set[int] = set()
    for run in runs:
        while len([i for i in run if i not in drop_idx]) >= 3:
            worst = min((i for i in run if i not in drop_idx), key=lambda i: selected[i]["score"])
            drop_idx.add(worst)
    if not drop_idx:
        return selected
    kept = [_with_real(dict(c), c["start"], c["end"], float(c.get("virtual_offset", 0.0)))
            if "real_start" not in c else dict(c)
            for i, c in enumerate(selected) if i not in drop_idx]
    used = sum(c["end"] - c["start"] for c in kept)
    taken = {key(c) for c in selected}
    for clip in pool_by_score:
        if key(clip) in taken:
            continue
        if any(clip["start"] < c["end"] and clip["end"] > c["start"] for c in kept):
            continue
        length = clip["end"] - clip["start"]
        if used + length > cfg.target_seconds:
            continue
        kept.append(_with_real(dict(clip), clip["start"], clip["end"],
                               float(clip.get("virtual_offset", 0.0))))
        taken.add(key(clip))
        used += length
    return sorted(kept, key=lambda c: c["start"])


def select(events: list[dict], cfg: "Config", duration: float, signals: dict | None = None,
           signals_by_source: dict[int, dict] | None = None) -> list[dict]:
    """events 使用统一虚拟时间轴（多素材时为偏移后的时间）。

    signals 用于单源谷底吸附；signals_by_source 用于多源，按事件的 source_index 取各自曲线。
    输出片段的 start/end 仍是虚拟时间，另附 real_start/real_end（该源内的真实时间）。
    """
    curve = _strength_curve(signals)
    curves = {int(k): _strength_curve(v) for k, v in (signals_by_source or {}).items()}
    curves = {k: v for k, v in curves.items() if v is not None}
    pool = []
    for event in events:
        review = event.get("review")
        # 规则活动量参与排序；模型与规则冲突已在上游加密复核，不强行覆盖否定结果。
        rule = min(1.0, float(event.get("activity", 0)) / 2.0)
        if review:
            if review["event"] in {"none", "unknown"} or review["value"] < .35:
                continue
            score = .75 * review["value"] + .25 * rule
            if cfg.preference == "shots" and review["event"] in {"shot", "save"}:
                score += .25
            if event.get("goal_anchor"):
                # 球门几何锚点：球高速进门，是“结果”维度的最强证据。
                score += .3
            start = max(0, event["start"] + review["relative_start"] - 1)
            end = min(duration, event["start"] + review["relative_end"] + 1)
            label = review["event"]
            value = round(float(review["value"]), 3)
        else:
            # 未复核窗口（含预算跳过）仍可按活动量入选，但分数上限低于任何已复核正例。
            if event["activity"] < cfg.unverified_min_activity:
                continue
            score = min(.30, event["activity"] / 6)
            start, end, label = event["start"], event["end"], "unverified_activity"
            value = None
        anchor = (event["start"] + (review["relative_start"] + review["relative_end"]) / 2
                  if review else event.get("peak", (start + end) / 2))
        source_index = int(event.get("source_index", 0))
        offset = float(event.get("virtual_offset", 0.0))
        own_curve = curves.get(source_index, curve)
        if review and own_curve is not None:
            # 模型边界 ±1.5 秒内吸附活动谷底，让切点落在动作的安静起止点；
            # 但不许越过模型给出的动作本体——宁可不吸附，也不能切掉动作头尾。
            grid, curve_score = own_curve
            shifted = offset
            action_start = event["start"] + review["relative_start"]
            action_end = event["start"] + review["relative_end"]
            start = min(_snap_to_valley(start - shifted, grid, curve_score) + shifted, action_start)
            end = max(_snap_to_valley(end - shifted, grid, curve_score) + shifted, action_end)
            # 约束后必须重新夹回素材范围，动作边界可能超出片长。
            start = max(0.0, min(start, duration))
            end = max(0.0, min(end, duration))
            if end - start < 1.0:
                start, end = anchor - 1.0, anchor + 1.0
        start, end = around(start, end, anchor, cfg.max_seconds)
        # 最终夹回素材范围：吸附约束与兜底扩展都可能把端点推出片长。
        start = max(0.0, min(start, duration))
        end = max(0.0, min(end, duration))
        if review and 1.0 <= end - start < cfg.min_seconds:
            # 已复核正例动作过短时以动作中心扩到最短时长，而不是整体舍弃；
            # 夹取后不足 1 秒说明动作基本不在素材范围内，直接舍弃（下面的长度检查）。
            mid = min(duration, max(0.0, anchor))
            start = max(0.0, min(mid - cfg.min_seconds / 2, duration - cfg.min_seconds))
            end = start + cfg.min_seconds
        if end - start >= cfg.min_seconds:
            pool.append({"start": start, "end": end, "score": score, "event": label,
                         "value": value, "activity": round(float(event.get("activity", 0)), 3),
                         "goal_anchor": bool(event.get("goal_anchor")),
                         "source_index": source_index, "source_name": event.get("source_name"),
                         "virtual_offset": offset,
                         "candidate_ids": [event["id"]]})
    # 合并有实质重叠的区间，避免同一动作被重复剪入；不把整场连续合并。
    merged = []
    for clip in sorted(pool, key=lambda c: c["start"]):
        if merged and clip["start"] < merged[-1]["end"] and max(clip["end"], merged[-1]["end"]) - merged[-1]["start"] <= cfg.max_seconds:
            prev = merged[-1]
            prev["end"] = max(prev["end"], clip["end"])
            prev["candidate_ids"] += clip["candidate_ids"]
            prev["goal_anchor"] = bool(prev.get("goal_anchor") or clip.get("goal_anchor"))
            prev.setdefault("source_index", clip.get("source_index", 0))
            if clip["score"] > prev["score"]:
                prev["score"], prev["event"] = clip["score"], clip["event"]
                prev["value"], prev["activity"] = clip.get("value"), clip.get("activity")
        else:
            merged.append(clip)
    selected, used = [], 0
    unverified_used = 0.0
    by_score = sorted(merged, key=lambda c: -c["score"])
    for clip in by_score:
        # 时间区间 NMS：合并后仍重叠的低分区间整体舍弃，避免任意切断动作。
        start, end = clip["start"], clip["end"]
        if any(start < chosen["end"] and end > chosen["start"] for chosen in selected):
            continue
        length = end - start
        if used + length > cfg.target_seconds:
            continue
        # 未复核片段配额：它们没有 AI 证据，实测误选率高。宁可成片短一些，
        # 也不让未经确认的内容占据大半集锦。
        if clip.get("value") is None:
            if unverified_used + length > cfg.target_seconds * UNVERIFIED_SHARE:
                continue
            unverified_used += length
        selected.append(_with_real(clip, start, end, float(clip.get("virtual_offset", 0.0))))
        used += length
    return pacing_filter(selected, by_score, cfg)
