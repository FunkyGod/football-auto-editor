"""准确率基准：用人工标注的事件时间点评估选段质量（仅验证用途，不参与训练）。

用法：
    .venv/Scripts/python.exe -m tools.benchmark --annotations benchmark/annotations.json \
        --jobs benchmark/jobs.json --out benchmark/result.json

annotations.json: [{"video": "素材路径", "events": [{"t": 秒, "type": "goal|shot|dribble|..."}]}]
jobs.json:        [{"video": "素材路径", "folder": "对应任务目录（含 timeline.json）"}]

指标口径：
    召回率       标注事件 ±recall_window 秒内有入选片段覆盖的比例
    误选（细分） 入选片段中点距任何标注事件超过 false_window 秒时：
                 · false_unverified —— 未经 AI 复核（真误选风险）
                 · false_confirmed  —— 已被 AI 确认为精彩事件，只是不在标注集里
                 后者说明标注集不完整，不能当误选证据（本项目标注仅覆盖已核实事件）。
    边界误差   每个被覆盖事件，最近片段起点的绝对偏差（秒），报告中位数
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

EVENT_TYPES = {"goal", "shot", "save", "dribble", "pass", "tackle", "attack", "celebration"}


def load_annotations(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("标注文件必须是数组")
    for item in data:
        if not isinstance(item.get("video"), str) or not isinstance(item.get("events"), list):
            raise ValueError("每项需要 video 与 events 字段")
        for event in item["events"]:
            t = event.get("t")
            if not isinstance(t, (int, float)) or isinstance(t, bool) or t < 0:
                raise ValueError(f"事件时间无效：{event}")
            if event.get("type") not in EVENT_TYPES:
                raise ValueError(f"事件类型无效：{event.get('type')}，允许 {sorted(EVENT_TYPES)}")
    return data


def evaluate(timeline: list[dict], events: list[dict], recall_window: float = 5.0,
             false_window: float = 10.0) -> dict:
    """对比选段时间线与人工标注，返回召回/误选/边界误差。"""
    covered, boundary_errors = [], []
    for event in events:
        t = float(event["t"])
        hit = None
        for clip in timeline:
            if clip["start"] - recall_window <= t <= clip["end"] + recall_window:
                if hit is None or abs(clip["start"] - t) < abs(hit["start"] - t):
                    hit = clip
        covered.append(hit is not None)
        if hit is not None:
            boundary_errors.append(abs(hit["start"] - t))
    false_clips, false_unverified = [], []
    for clip in timeline:
        mid = (clip["start"] + clip["end"]) / 2
        if not any(abs(mid - float(e["t"])) <= false_window for e in events):
            item = {"start": clip["start"], "end": clip["end"], "event": clip.get("event"),
                    "value": clip.get("value")}
            false_clips.append(item)
            if clip.get("value") is None:
                false_unverified.append(item)
    confirmed = len(false_clips) - len(false_unverified)
    return {"events": len(events), "recalled": sum(covered),
            "recall": round(sum(covered) / len(events), 4) if events else None,
            "selected": len(timeline), "false_selected": len(false_clips),
            "false_rate": round(len(false_clips) / len(timeline), 4) if timeline else None,
            "false_unverified": len(false_unverified),
            "false_confirmed": confirmed,
            "false_unverified_rate": round(len(false_unverified) / len(timeline), 4) if timeline else None,
            "false_clips": false_clips,
            "boundary_error_median": round(statistics.median(boundary_errors), 3) if boundary_errors else None,
            "boundary_errors": [round(e, 3) for e in boundary_errors]}


def main():
    parser = argparse.ArgumentParser(description="选段准确率基准")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--out")
    parser.add_argument("--recall-window", type=float, default=5.0)
    parser.add_argument("--false-window", type=float, default=10.0)
    args = parser.parse_args()

    annotations = {item["video"]: item["events"] for item in load_annotations(Path(args.annotations))}
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    results = []
    totals = {"events": 0, "recalled": 0, "selected": 0, "false_selected": 0, "false_unverified": 0,
              "false_confirmed": 0, "boundary_errors": []}
    for job in jobs:
        video, folder = job["video"], Path(job["folder"])
        if video not in annotations:
            raise ValueError(f"缺少标注：{video}")
        timeline = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
        metrics = evaluate(timeline, annotations[video], args.recall_window, args.false_window)
        metrics["video"] = video
        metrics["folder"] = str(folder)
        results.append(metrics)
        totals["events"] += metrics["events"]
        totals["recalled"] += metrics["recalled"]
        totals["selected"] += metrics["selected"]
        totals["false_selected"] += metrics["false_selected"]
        totals["false_unverified"] += metrics["false_unverified"]
        totals["false_confirmed"] += metrics["false_confirmed"]
        totals["boundary_errors"] += metrics["boundary_errors"]
        print(f"{Path(video).name}: 召回 {metrics['recalled']}/{metrics['events']}"
              f" 误选 {metrics['false_selected']}/{metrics['selected']}"
              f"（未复核误选 {metrics['false_unverified']}，已确认但未标注 {metrics['false_confirmed']}）"
              f" 边界误差中位数 {metrics['boundary_error_median']}s")
    summary = {"recall": round(totals["recalled"] / totals["events"], 4) if totals["events"] else None,
               "false_rate": round(totals["false_selected"] / totals["selected"], 4) if totals["selected"] else None,
               "false_unverified_rate": (round(totals["false_unverified"] / totals["selected"], 4)
                                         if totals["selected"] else None),
               "boundary_error_median": (round(statistics.median(totals["boundary_errors"]), 3)
                                         if totals["boundary_errors"] else None),
               **{k: v for k, v in totals.items() if k != "boundary_errors"}}
    print(f"汇总: 召回率 {summary['recall']}  误选率 {summary['false_rate']}"
          f"（其中未复核 {summary['false_unverified']}、已确认但未标注 {summary['false_confirmed']}）"
          f"  边界误差中位数 {summary['boundary_error_median']}s")
    report = {"summary": summary, "per_video": results,
              "recall_window": args.recall_window, "false_window": args.false_window}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入 {args.out}")
    # 汇总召回低于 50% 时以非零退出，便于纳入持续检查。
    if summary["recall"] is not None and summary["recall"] < 0.5:
        sys.exit(1)


if __name__ == "__main__":
    main()
