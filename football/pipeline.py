"""编排层：配置、阶段签名、断点续跑与对外 API。

阶段与缓存契约（每个阶段只读写自己的文件，签名不变即跳过）：

    prepare   → manifest.json / input.json / proxy.mp4        只认源文件指纹
    analysis  → signals.json / detections.json /              信号、检测、精查、复核
                ball_refinement.json / reviews.json / events.json
    selection → timeline.json / timeline.csv                  只依赖 events.json
    render    → clips/ / highlight.mp4 / report.json          只依赖 timeline

源文件变化仍要求新建任务目录；其余变化自动从最早失效的阶段续跑，
例如只改 --target 时检测与语义复核结果会被保留，几分钟内重新出片。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import VERSION
from . import media
from . import render as renderer
from .candidates import _pick_events, candidates, cluster_events, review_queue
from .intervals import coverage
from .selection import select

# 兼容旧导入路径（tests 与外部脚本从 football.pipeline 导入决策层函数）。
from .candidates import mode_is_fixed, needs_dense_review  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_FORMAT = 3

SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts"}


def workdir_name(index: int) -> str:
    """每个源一个工作子目录；单源也是同样的结构，保证行为一致。"""
    return f"src_{index + 1:03d}"

# 簇内共享复核的最低重叠比：动作至少 60% 落在本窗口内才正式共享。
SHARED_OVERLAP = 0.6


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # Windows 上状态文件可能正被界面/测试读取，短暂重试而不是直接失败。
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Config:
    mode: str = "auto"
    target_seconds: float = 120
    preference: str = "mixed"
    detection_fps: float = 2
    scan_stride: float = 30
    window_seconds: float = 16
    min_seconds: float = 3
    max_seconds: float = 20
    fps: float = 30
    delivery: str = "auto"
    encoder: str = "auto"
    mezzanine: str = "auto"
    review_budget: int = 60
    review_batch: int = 4
    unverified_min_activity: float = .35
    quality_check: bool = True
    transitions: bool = True
    motion_effects: bool = True
    normalize_audio: bool = True
    title: str = ""
    subtitle: str = ""
    branding: bool = True
    bgm: str = ""
    bgm_level: float = -18.0

    def validate(self):
        if self.mode not in {"auto", "sideline", "pov"}:
            raise ValueError("拍摄模式无效")
        if self.preference not in {"mixed", "shots", "personal"}:
            raise ValueError("内容偏好无效")
        if self.delivery not in {"auto", "source", "1080p", "4k"}:
            raise ValueError("交付规格无效")
        if self.encoder not in {"auto", "x264", "nvenc"}:
            raise ValueError("编码器无效")
        if self.mezzanine not in {"auto", "always", "never"}:
            raise ValueError("母版策略无效")
        for name, lo, hi in [("target_seconds", 3, 3600), ("detection_fps", .2, 15),
                             ("scan_stride", 4, 120), ("window_seconds", 4, 30),
                             ("min_seconds", 1, 10), ("max_seconds", 5, 120), ("fps", 10, 60),
                             ("unverified_min_activity", 0, 1)]:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{name} 必须在 {lo}～{hi} 之间")
        if isinstance(self.review_budget, bool) or not isinstance(self.review_budget, int) or not 0 <= self.review_budget <= 500:
            raise ValueError("review_budget 必须在 0～500 之间")
        if isinstance(self.review_batch, bool) or not isinstance(self.review_batch, int) or not 1 <= self.review_batch <= 8:
            raise ValueError("review_batch 必须在 1～8 之间（显存占用随批量线性增长）")
        if not isinstance(self.quality_check, bool):
            raise ValueError("quality_check 必须是布尔值")
        if not isinstance(self.transitions, bool):
            raise ValueError("transitions 必须是布尔值")
        if not isinstance(self.motion_effects, bool):
            raise ValueError("motion_effects 必须是布尔值")
        if not isinstance(self.normalize_audio, bool):
            raise ValueError("normalize_audio 必须是布尔值")
        for name in ("title", "subtitle"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) > 60:
                raise ValueError(f"{name} 必须是 60 字以内的文本")
        if not isinstance(self.branding, bool):
            raise ValueError("branding 必须是布尔值")
        if not isinstance(self.bgm, str) or len(self.bgm) > 400:
            raise ValueError("bgm 必须是路径字符串")
        if (isinstance(self.bgm_level, bool) or not isinstance(self.bgm_level, (int, float))
                or not math.isfinite(self.bgm_level) or not -40 <= self.bgm_level <= 0):
            raise ValueError("bgm_level 必须在 -40～0 dB 之间")
        if self.min_seconds > self.window_seconds:
            raise ValueError("最短片段不能超过窗口长度")
        if self.max_seconds < self.min_seconds:
            raise ValueError("最长片段不能短于最短片段")


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Cancelled(Exception):
    pass


def _shared_audit(events: list[dict]) -> dict:
    """共享复核的合法性审计：动作边界换算后必须实质落在本窗口内。

    回归防护：曾经的错误实现会把“动作完全不在本窗口”的候选也标成精彩，
    实测造成 13%~27% 的伪造片段。正常情况 out_of_window 应为 0。"""
    shared = [e for e in events if (e.get("review") or {}).get("shared_review")]
    outside = []
    for event in shared:
        review = event["review"]
        length = event["end"] - event["start"]
        if review["relative_end"] < 0 or review["relative_start"] > length:
            outside.append(event["id"])
    return {"total": len(shared), "out_of_window": len(outside), "outside_ids": outside[:20]}


def _pacing_stats(clips: list[dict]) -> dict | None:
    """入选片段的段长分布（节奏感指标），供基准对比。"""
    if not clips:
        return None
    lengths = sorted(c["end"] - c["start"] for c in clips)
    mid = len(lengths) // 2
    median = lengths[mid] if len(lengths) % 2 else (lengths[mid - 1] + lengths[mid]) / 2
    return {"min": round(lengths[0], 2), "median": round(median, 2), "max": round(lengths[-1], 2),
            "short_clips": sum(1 for length in lengths if length <= 4.0)}


# 配置字段按"影响哪个阶段"分组：改某组的字段只让对应阶段及下游失效。
ANALYSIS_CONFIG = ("mode", "preference", "detection_fps", "scan_stride", "window_seconds",
                   "review_budget", "review_batch", "min_seconds", "unverified_min_activity")
SELECTION_CONFIG = ("target_seconds", "max_seconds")
RENDER_CONFIG = ("fps", "delivery", "encoder", "mezzanine", "quality_check", "transitions",
                 "motion_effects", "normalize_audio", "title", "subtitle", "branding",
                 "bgm", "bgm_level")

# 代码文件按阶段分组：改某个文件只让引用它的阶段及下游失效。
ANALYSIS_CODE = ["football/media.py", "football/models.py", "football/candidates.py",
                 "football/goals.py", "football/intervals.py", "football/pipeline.py",
                 "prototype/auto_highlight.py"]
SELECTION_CODE = ["football/selection.py"]
RENDER_CODE = ["football/render.py", "football/motion.py"]
MODEL_FILES = ["models/yolo11s.pt", "models/qwen3-vl-2b/config.json"]


def _config_part(cfg: Config, names) -> dict:
    return {name: getattr(cfg, name) for name in names}


def _code_part(names) -> dict:
    return {name: fingerprint(ROOT / name) for name in names if (ROOT / name).is_file()}


def unified_plan(infos: list[dict], cfg: "Config") -> dict:
    """多素材统一交付规格：所有片段必须输出到同一尺寸，否则拼接会失败。

    各源规格不同时取最小可行尺寸并加边（不拉伸变形）；单源时直接用该源的计划。
    """
    plans = [media.delivery_plan(info, cfg.delivery, cfg.fps) for info in infos]
    first = plans[0]
    if all(p["width"] == first["width"] and p["height"] == first["height"] for p in plans):
        return {**first, "sources": len(infos)}
    width, height = min(p["width"] for p in plans), min(p["height"] for p in plans)
    target_ratio = width / height
    pad = False
    for info in infos:
        w, h = int(info["width"]), int(info["height"])
        if round(abs(float(info.get("rotation") or 0))) % 180 == 90:
            w, h = h, w
        if h and abs((w / h) / target_ratio - 1) > 0.03:
            pad = True
            break
    return {**first, "width": width, "height": height, "scale": True, "pad": pad, "sources": len(infos)}


def stage_signatures(source_digests: list[dict], plan: dict, cfg: Config) -> dict:
    """每个阶段的输入指纹：签名一致且阶段产物齐全，该阶段才可以安全跳过。"""
    models = {name: [(ROOT / name).stat().st_size, (ROOT / name).stat().st_mtime_ns]
              for name in MODEL_FILES if (ROOT / name).exists()}
    vlm_dir = ROOT / "models/qwen3-vl-2b"
    signature = {
        "format": MANIFEST_FORMAT,
        "input": {"sources": source_digests, "version": VERSION},
        "analysis": {"config": _config_part(cfg, ANALYSIS_CONFIG), "code": _code_part(ANALYSIS_CODE),
                     "models": models,
                     "vlm_weights": [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                                     for p in vlm_dir.glob("*.safetensors")] if vlm_dir.is_dir() else []},
        "selection": {"config": _config_part(cfg, SELECTION_CONFIG), "code": _code_part(SELECTION_CODE)},
        "render": {"config": _config_part(cfg, RENDER_CONFIG), "delivery": plan,
                   "code": _code_part(RENDER_CODE)},
    }
    # JSON 元组转列表后保持缓存比较一致。
    return json.loads(json.dumps(signature))


class _Job:
    """单次任务编排：每个阶段一个方法，阶段之间只用文件契约传递。"""

    def __init__(self, srcs, folder: Path, cfg: Config):
        cfg.validate()
        folder.mkdir(parents=True, exist_ok=True)
        paths = [srcs] if isinstance(srcs, (str, Path)) else list(srcs)
        if not paths:
            raise ValueError("至少需要一个输入视频")
        self.srcpaths = [Path(item).resolve(strict=True) for item in paths]
        for path in self.srcpaths:
            if path.suffix.lower() not in SUFFIXES:
                raise ValueError(f"{path.name}：暂支持平面视频 MP4/MOV/MKV/AVI/M4V/WEBM/MTS；请先导出影石原始素材")
        self.folder, self.cfg = folder, cfg
        self.started = time.monotonic()
        self.warnings: list[str] = []
        self.timings: dict[str, float] = {}
        # 当前正在处理的源（analysis 阶段逐源切换；其余阶段只看汇总）
        self.srcpath = self.srcpaths[0]
        self.work = folder / workdir_name(0)
        self.entries: list[dict] = []
        self.info = None
        self.src_info = None
        self.plan = None
        self.signals = None
        self.detections = None
        self.goal_info = {"regions": [], "anchors": []}
        self.ball_rows = None
        self.events = None
        self.clips = None
        self._cpu_warned = False
        try:
            from .models import compute_info
            self.compute = compute_info()
        except Exception as exc:
            self.compute = {"cuda": False, "device": "cpu", "dtype": "float32", "gpu": "-",
                            "error": str(exc)}

    def status(self, stage, progress, message):
        if (self.folder / "cancel.request").exists():
            raise Cancelled("任务已停止；已完成阶段保留，可恢复")
        elapsed = time.monotonic() - self.started
        eta = None
        if progress >= 3 and elapsed > 2:
            eta = round(elapsed * (100 - progress) / max(progress, 1e-6), 1)
        write_json(self.folder / "status.json", {"state": "running", "stage": stage, "progress": progress,
                                                 "message": message, "updated": time.time(),
                                                 "elapsed_seconds": round(elapsed, 1), "eta_seconds": eta})

    # ---- prepare：只认源文件指纹；决定从哪个阶段续跑 ----

    def prepare(self) -> str:
        self.status("prepare", 1, f"检查 {len(self.srcpaths)} 个素材并计算指纹")
        entries, digests = [], []
        total = 0.0
        for index, path in enumerate(self.srcpaths):
            info = media.probe(str(path))
            info.update(media.describe(str(path)))
            digest = fingerprint(path)
            entries.append({"index": index, "path": str(path), "name": path.name,
                            "workdir": workdir_name(index), "offset": total, "info": info})
            digests.append({"name": path.name, "sha256": digest, "size": path.stat().st_size})
            total += info["duration"]
        self.entries = entries
        self.info = {**entries[0]["info"], "duration": total, "sources": len(entries)}
        self.plan = unified_plan([e["info"] for e in entries], self.cfg)
        signature = stage_signatures(digests, self.plan, self.cfg)

        manifest = self.folder / "manifest.json"
        if manifest.exists():
            old = read_json(manifest)
            if (not isinstance(old, dict) or old.get("format") != MANIFEST_FORMAT
                    or old.get("input") != signature["input"]):
                raise ValueError("输入、代码、模型或配置已变化，请创建新任务，不能复用旧缓存")
            if old.get("analysis") != signature["analysis"]:
                # 分析签名变化：所有源的上游产物都按旧配置生成，不能续用。
                for entry in entries:
                    work = self.folder / entry["workdir"]
                    for name in ("signals.json", "detections.json", "ball_refinement.json",
                                 "reviews.json", "goals.json", "events.json"):
                        stale = work / name
                        if stale.exists():
                            stale.unlink()
                for name in ("events.json", "timeline.json", "timeline.csv"):
                    stale = self.folder / name
                    if stale.exists():
                        stale.unlink()
                resume = "analysis"
            elif not all((self.folder / e["workdir"] / "events.json").exists() for e in entries):
                resume = "analysis"
            elif old.get("selection") != signature["selection"] or not (self.folder / "timeline.json").exists():
                resume = "selection"
            else:
                resume = "render"
        else:
            resume = "analysis"
        write_json(manifest, signature)
        write_json(self.folder / "sources.json",
                   [{k: v for k, v in e.items() if k != "info"} | {"duration": e["info"]["duration"],
                                                                   "width": e["info"]["width"],
                                                                   "height": e["info"]["height"]}
                    for e in entries])
        write_json(self.folder / "input.json", self.info)

        space = media.check_space(self.folder, self.info["duration"], self.plan,
                                  mezzanine=self.cfg.mezzanine == "always")
        self.space = space
        if space["tight"]:
            self.warnings.append(f"磁盘空间偏紧：可用 {space['free_bytes'] / 1e9:.1f}GB，"
                                 f"预计需要 {space['required_bytes'] / 1e9:.1f}GB")
        # 每个源一个分析代理（映射到该源的虚拟时间轴，便于报告与进度换算）
        for position, entry in enumerate(entries):
            work = self.folder / entry["workdir"]
            work.mkdir(parents=True, exist_ok=True)
            proxy = work / "proxy.mp4"
            self.status("prepare", 3 + 4 * position / len(entries),
                        f"生成分析代理 {position + 1}/{len(entries)}：{entry['name']}")
            if not proxy.exists():
                temp = work / "proxy.partial.mp4"
                media.proxy(entry["path"], temp)
                media.probe(str(temp))
                temp.replace(proxy)
        return resume

    # ---- analysis：信号 → 检测 → 候选 → 原片精查 → 语义复核 → events.json ----

    def analysis(self):
        """逐源分析，结果写入各自工作目录的 events.json。"""
        count = len(self.entries)
        for position, entry in enumerate(self.entries):
            self.srcpath = Path(entry["path"])
            self.work = self.folder / entry["workdir"]
            self.src_info = entry["info"]
            lo = 8 + (75 - 8) * position / count
            hi = 8 + (75 - 8) * (position + 1) / count
            self.current_entry = entry
            self.status("analysis", lo, f"素材 {position + 1}/{count}：{entry['name']}")
            self._analysis_one(lo, hi)
        self._merge_events()

    def _merge_events(self):
        """汇总各源候选到统一虚拟时间轴（前序素材时长之和 + 本段真实时间）。"""
        merged = []
        for entry in self.entries:
            path = self.folder / entry["workdir"] / "events.json"
            if not path.exists():
                continue
            for event in read_json(path):
                event = dict(event)
                event["source_index"] = entry["index"]
                event["source_name"] = entry["name"]
                event["virtual_start"] = entry["offset"] + event["start"]
                event["virtual_end"] = entry["offset"] + event["end"]
                event["virtual_offset"] = entry["offset"]
                # 全局唯一 id，避免跨源 id 冲突
                event["id"] = len(merged) + 1
                merged.append(event)
        merged.sort(key=lambda e: e["virtual_start"])
        for i, event in enumerate(merged, 1):
            event["id"] = i
        self.events = merged
        write_json(self.folder / "events.json", merged)
        self.candidate_coverage = coverage(
            [(e["virtual_start"], e["virtual_end"]) for e in merged], self.info["duration"])

    def _analysis_one(self, lo: float, hi: float):
        from prototype import auto_highlight as baseline

        self.status("signals", lo, "分析音频、前景和相机运动")
        begin = time.monotonic()
        signals_path = self.work / "signals.json"
        if signals_path.exists():
            signals = read_json(signals_path)
        else:
            ff = baseline.find_ffmpeg()
            ta, sa, audio = baseline.audio_scores(ff, str(self.srcpath))
            vs = baseline.analyze_video(ff, str(self.work / "proxy.mp4"), None)
            guessed, shift = baseline.detect_mode(vs)
            mode = guessed if self.cfg.mode == "auto" else self.cfg.mode
            score = baseline.build_score(mode, vs, ta, sa, .7 if mode == "sideline" else 1)
            signals = {"mode": mode, "detected_mode": guessed, "shift_ratio": shift, "audio": audio,
                       "grid": (np.arange(len(score)) * baseline.GRID).tolist(), "score": score.tolist()}
            write_json(signals_path, signals)
        self.timings["signals"] = time.monotonic() - begin
        self.signals = signals
        if not signals["audio"]:
            self.warnings.append("源文件没有可用音轨，跳过音频信号")

        # 规则与 AI 始终一起工作：规则给出候选与活动量，模型补上语义判断；
        # 任一环节不可用时只降级该环节，不切换成另一套流程。
        if not self.compute.get("cuda") and not self._cpu_warned:
            self._cpu_warned = True
            self.warnings.append(
                "GPU 不可用：目标检测与语义复核会降级到 CPU，耗时显著增加"
                f"（{self.compute.get('error') or self.compute.get('torch', '?')}）")
        self.status("detection", lo + (hi - lo) * .16, "目标检测与采样跟踪")
        begin = time.monotonic()
        det_path = self.work / "detections.json"
        detections = []
        if det_path.exists():
            detections = read_json(det_path)
        else:
            try:
                from .models import detect
                detections = detect(str(self.work / "proxy.mp4"), signals["mode"], self.cfg.detection_fps,
                                    lambda t: self.status("detection", min(lo + (hi - lo) * .55, lo + (hi - lo) * .16 + (hi - lo) * .39 * t / self.src_info["duration"]),
                                                          f"已检测 {t:.1f} 秒"))
                write_json(det_path, detections)
            except Cancelled:
                raise
            except Exception as exc:
                self.warnings.append(f"目标检测不可用，候选仅由规则信号产生：{exc}")
        self.timings["detection"] = time.monotonic() - begin
        self.detections = detections

        # 球门几何锚点：固定机位下估计球门区域，球高速进门则给候选加权；失败只降级。
        self.goal_info = {"regions": [], "anchors": []}
        if mode_is_fixed(signals) and detections:
            try:
                from .goals import ball_enters_goal, estimate_goal_regions
                goals_path = self.work / "goals.json"
                if goals_path.exists():
                    self.goal_info = read_json(goals_path)
                else:
                    from .goals import goal_mouth_pressure
                    regions = estimate_goal_regions(str(self.work / "proxy.mp4"), self.src_info["duration"])
                    anchors = ball_enters_goal(detections, regions) if regions else []
                    anchors += goal_mouth_pressure(detections, regions) if regions else []
                    anchors.sort(key=lambda a: a["t"])
                    self.goal_info = {"regions": regions, "anchors": anchors}
                    write_json(goals_path, self.goal_info)
            except Cancelled:
                raise
            except Exception as exc:
                self.warnings.append(f"球门几何检测不可用，跳过进球锚点：{exc}")

        events = candidates(signals, detections, self.cfg, self.src_info["duration"])
        for anchor in self.goal_info.get("anchors", []):
            for event in events:
                if event["start"] - 2 <= anchor["t"] <= event["end"] + 2:
                    event["goal_anchor"] = True
        self.candidate_coverage = coverage([(e["start"], e["end"]) for e in events], self.src_info["duration"])

        # 两级筛选：先给精查与语义复核定预算，避免把模型算力铺满无事件的窗口。
        self.refine_targets = {e["id"] for e in _pick_events(events, min(len(events), max(40, self.cfg.review_budget * 2)), .5)}
        self.status("ball_refinement", lo + (hi - lo) * .58, f"原片足球切片精查 {len(self.refine_targets)}/{len(events)} 个候选")
        begin = time.monotonic()
        balls_path = self.work / "ball_refinement.json"
        ball_rows = []
        try:
            if balls_path.exists():
                ball_rows = read_json(balls_path)
            else:
                from .models import refine_balls
                targets = [e for e in events if e["id"] in self.refine_targets]
                ball_rows = refine_balls(str(self.srcpath), targets, detections,
                                         lambda i, n: self.status("ball_refinement", lo + (hi - lo) * .58, f"原片精查 {i + 1}/{n}"))
                write_json(balls_path, ball_rows)
        except Cancelled:
            raise
        except Exception as exc:
            self.warnings.append(f"原片小球精查不可用，保留其他证据：{exc}")
        self.ball_rows = ball_rows
        for event in events:
            rows = [r for r in ball_rows if r["candidate_id"] == event["id"]]
            event["ball_evidence"] = {"observations": sum(len(r["boxes"]) for r in rows),
                                      "sample_times": [r["t"] for r in rows],
                                      "partial_spatial_coverage": any(r["partial_spatial_coverage"] for r in rows),
                                      "refined": event["id"] in self.refine_targets}
        self.timings["ball_refinement"] = time.monotonic() - begin

        self.status("review", lo + (hi - lo) * .60, "复核候选窗口")
        begin = time.monotonic()
        self._review(events, lo + (hi - lo) * .60, hi)
        self.timings["review"] = time.monotonic() - begin
        write_json(self.work / "events.json", events)

    def _review(self, events, lo: float = 45.0, hi: float = 75.0):
        reviews_path = self.work / "reviews.json"
        reviews = read_json(reviews_path) if reviews_path.exists() else {}
        review_min_activity = max(.5, self.cfg.unverified_min_activity)
        queue = review_queue(events, self.cfg.review_budget, review_min_activity)
        self.review_targets = {rep["id"] for rep, _ in queue}
        self.review_members = {member["id"] for _, cluster in queue for member in cluster}
        self.status("review", lo, f"复核 {len(queue)}/{len(cluster_events(events))} 个候选簇")
        reviewer = None
        try:
            from .models import Reviewer
            if any(str(rep["id"]) not in reviews for rep, _ in queue):
                reviewer = Reviewer()
            # 两轮批量：先批量粗判，再批量加密复核。
            # GPU 在单样本逐 token 解码时大量空转，实测 4 个一批约 3.8 倍吞吐。
            batch_size = max(1, int(self.cfg.review_batch))
            proxy_path = str(self.work / "proxy.mp4")
            pending = [(rep, cluster) for rep, cluster in queue if str(rep["id"]) not in reviews]
            dense_targets: list[tuple[dict, list, dict]] = []
            total_units = max(1, len(queue))
            done = len(queue) - len(pending)

            def run_block(block, frame_count, label):
                """批量复核一块；失败或解析不合规的样本单独补问一次。"""
                try:
                    results = reviewer.review_batch(proxy_path, [(rep, frame_count) for rep, _ in block],
                                                    self.signals["mode"], self.cfg.preference)
                except Cancelled:
                    raise
                except Exception as exc:
                    self.warnings.append(f"{label}批量调用失败，改为逐个：{exc}")
                    results = [{"invalid": True, "error": str(exc)} for _ in block]
                fixed = []
                for (rep, _), result in zip(block, results):
                    if result.get("invalid"):
                        try:
                            result = reviewer.review(proxy_path, rep, self.signals["mode"],
                                                     self.cfg.preference, frame_count=frame_count)
                        except Cancelled:
                            raise
                        except Exception as exc:
                            self.warnings.append(f"候选 {rep['id']} {label}失败：{exc}")
                            fixed.append(None)      # 由调用方决定降级方式
                            continue
                    fixed.append(result)
                return fixed

            # 第一轮：8 帧粗判
            for offset in range(0, len(pending), batch_size):
                block = pending[offset:offset + batch_size]
                done += len(block)
                self.status("review", lo + (hi - lo) * done / total_units,
                            f"复核候选 {done}/{total_units}"
                            + (f"（批量 {len(block)}）" if len(block) > 1 else ""))
                for (rep, cluster), review in zip(block, run_block(block, 8, "粗判")):
                    if review is None:
                        continue                      # 粗判失败：保持未复核，按活动量降级
                    key = str(rep["id"])
                    if needs_dense_review(rep, review):
                        dense_targets.append((rep, cluster, review))
                    else:
                        reviews[key] = review
                write_json(reviews_path, reviews)

            # 第二轮：16 帧加密复核（同样批量，避免逐条空转）
            for offset in range(0, len(dense_targets), batch_size):
                block = dense_targets[offset:offset + batch_size]
                self.status("review", lo + (hi - lo) * min(1.0, .85 + .15 * offset / max(1, len(dense_targets))),
                            f"加密复核 {offset + len(block)}/{len(dense_targets)} 个冲突候选")
                pairs = [(rep, cluster) for rep, cluster, _ in block]
                for (rep, cluster, coarse), dense in zip(block, run_block(pairs, 16, "加密复核")):
                    if dense is None:
                        # 加密复核失败不能把否定结论转成精彩，也不能丢掉已有的粗判
                        review = dict(coarse)
                        review["dense_recheck_error"] = "加密复核失败，保留初次判断"
                    else:
                        review = dense
                        review["coarse_review"] = coarse
                        review["dense_recheck"] = True
                    reviews[str(rep["id"])] = review
                write_json(reviews_path, reviews)

            for rep, cluster in queue:
                key = str(rep["id"])
                if key in reviews:
                    # 簇内共享：只有动作边界换算后**实质落在本窗口内**才共享。
                    # 否则该成员保持未复核（宁可少一片，不能用别人的结论做假证据）。
                    review = reviews[key]
                    window = rep["end"] - rep["start"]
                    action_span = review["relative_end"] - review["relative_start"]
                    for member in cluster:
                        if member["id"] == rep["id"]:
                            member["review"] = review
                            continue
                        shift = rep["start"] - member["start"]
                        start = review["relative_start"] + shift
                        end = review["relative_end"] + shift
                        length = member["end"] - member["start"]
                        if action_span <= 0:
                            continue
                        overlap = min(end, length) - max(start, 0.0)
                        if overlap / action_span < SHARED_OVERLAP:
                            # 动作大部分不在这个窗口里（可能完全在窗口外），不共享。
                            continue
                        member["review"] = {**review, "shared_review": True, "shared_from": rep["id"],
                                            "shared_overlap": round(overlap / action_span, 3),
                                            "relative_start": start, "relative_end": end}
        except Cancelled:
            raise
        except Exception as exc:
            self.warnings.append(f"视频模型不可用，未复核候选按活动量降级：{exc}")
        finally:
            if reviewer is not None:
                reviewer.close()

    # ---- selection：events.json → timeline.json/csv ----

    def selection(self):
        self.status("selection", 78, "跨素材统一编排片段")
        events = getattr(self, "events", None) or read_json(self.folder / "events.json")
        self.events = events
        # 选段在统一虚拟时间轴上做；每源提供自己的活动曲线用于切点吸附。
        virtual = [{**event, "start": event["virtual_start"], "end": event["virtual_end"],
                    "virtual_offset": event.get("virtual_offset", 0.0)} for event in events]
        signals_by_source = {}
        single = None
        for entry in self.entries:
            path = self.folder / entry["workdir"] / "signals.json"
            if path.exists():
                signals_by_source[entry["index"]] = read_json(path)
        if len(signals_by_source) == 1:
            single = next(iter(signals_by_source.values()))
        clips = select(virtual, self.cfg, self.info["duration"],
                       signals=single, signals_by_source=signals_by_source)
        for clip in clips:
            clip["source_index"] = int(clip.get("source_index", 0))
            clip["source_name"] = clip.get("source_name") or next(
                (e["name"] for e in self.entries if e["index"] == clip["source_index"]), "")
        self.clips = clips
        write_json(self.folder / "timeline.json", clips)
        with (self.folder / "timeline.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source_index", "source_name", "real_start",
                                                        "real_end", "start", "end", "score", "value",
                                                        "activity", "event", "goal_anchor", "candidate_ids"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(clips)
        self.clips = clips

    # ---- render：timeline → clips/ → highlight.mp4 → report.json ----

    def render(self):
        clips = getattr(self, "clips", None)
        if clips is None:
            self.clips = clips = read_json(self.folder / "timeline.json")
        validation = None
        mezzanine = self.folder / "mezzanine.mp4"
        use_mezzanine = False
        sources = {entry["index"]: entry["path"] for entry in self.entries}
        if clips:
            # 母版只对重复出片有收益：它是全片成本，而一次成片只需处理选中的片段。
            # 多素材不做母版：母版只对应单个源，统一规格必须逐源渲染。
            if len(sources) > 1 and self.cfg.mezzanine == "always":
                self.warnings.append("多素材任务跳过母版：各源直接切片并按统一规格输出")
            if (len(sources) == 1 and self.plan["scale"] and self.cfg.mezzanine == "always"
                    and not mezzanine.exists()):
                try:
                    self.status("render", 80, "生成交付母版")
                    temp = self.folder / "mezzanine.partial.mp4"
                    renderer.mezzanine(str(self.srcpaths[0]), temp, self.plan,
                                    lambda fraction: self.status("render", 80 + 2 * fraction,
                                                                 f"生成交付母版 {fraction * 100:.0f}%"))
                    media.probe(str(temp))
                    temp.replace(mezzanine)
                except Exception as exc:
                    self.warnings.append(f"母版生成失败，改为直接从原片切片：{exc}")
            use_mezzanine = self.plan["scale"] and self.cfg.mezzanine != "never" and mezzanine.exists()
            if use_mezzanine:
                # 母版只对应第一个源；多素材时统一规格必须逐源渲染，避免用错画面。
                if len(sources) > 1:
                    use_mezzanine = False
                    self.warnings.append("多素材任务不使用统一母版，按各源直接切片并按统一规格输出")
            self.status("render", 82, f"精剪并拼接 {len(clips)} 段")
            begin = time.monotonic()
            scale = self.plan["scale"] and not use_mezzanine
            validation = renderer.render(
                sources if len(sources) > 1 else sources[0], clips, self.folder, self.cfg.fps,
                mezzanine=str(mezzanine) if use_mezzanine else None,
                width=self.plan["width"] if scale else None, height=self.plan["height"] if scale else None,
                pad=self.plan["pad"], encoder=self.cfg.encoder, quality=self.cfg.quality_check,
                progress=lambda fraction: self.status(
                    "render", 82 + 13 * fraction,
                    f"精剪并拼接 第 {min(len(clips), max(1, round(fraction * len(clips))))}/{len(clips)} 段"),
                transitions=self.cfg.transitions, motion_effects=self.cfg.motion_effects,
                normalize_audio=self.cfg.normalize_audio,
                title=self.cfg.title, subtitle=self._subtitle(), branding=self.cfg.branding,
                crop=bool(self.plan.get("crop")), crop_centers=self._crop_centers(clips),
                bgm=self.cfg.bgm, bgm_level=self.cfg.bgm_level)
            self.timings["render_and_validate"] = time.monotonic() - begin
            if validation.get("warning"):
                self.warnings.append(validation["warning"])
            quality = validation.get("quality")
            if quality and not quality["passed"]:
                self.warnings.append(f"抽样画质未达阈值：最低 PSNR {quality['min_psnr']}dB，"
                                     f"黑帧 {quality['black_frames']} 个，请检查成片")
        else:
            self.warnings.append("未选出满足条件和时长预算的片段，没有生成成片")
        return self._report(validation, use_mezzanine)

    def _crop_centers(self, clips: list[dict]) -> dict:
        """竖屏裁切时每段的水平重心：取该时刻检测到的人/球的平均水平位置。

        死板居中会把进攻一侧裁掉；用检测结果定位能让主体留在画面里。
        没有检测数据时退回 0.5（居中）。
        """
        if self.plan.get("mode") != "vertical":
            return {}
        rows: dict[int, list] = {}
        for entry in self.entries:
            path = self.folder / entry["workdir"] / "detections.json"
            if path.exists():
                try:
                    rows[entry["index"]] = read_json(path)
                except Exception:
                    rows[entry["index"]] = []
        centers = {}
        for index, clip in enumerate(clips):
            source = int(clip.get("source_index", 0))
            data = rows.get(source) or []
            if not data:
                continue
            mid = (float(clip.get("real_start", clip["start"]))
                   + float(clip.get("real_end", clip["end"]))) / 2
            row = min(data, key=lambda item: abs(item["t"] - mid))
            points = []
            for box in row["boxes"]:
                a, _, c, _ = box["xyxy"]
                points.append((a + c) / 2 / row["width"])
            if points:
                centers[index] = round(sum(points) / len(points), 4)
        return centers

    def _subtitle(self) -> str:
        """片尾/副标题：优先用用户填的，否则给一句素材概况。"""
        if self.cfg.subtitle.strip():
            return self.cfg.subtitle.strip()
        clips = self.clips or []
        total = sum(c["end"] - c["start"] for c in clips)
        if not clips:
            return ""
        names = {c.get("source_name") for c in clips if c.get("source_name")}
        if len(self.entries) > 1:
            return f"{len(self.entries)} 个素材 · {len(clips)} 段 · {round(total)} 秒"
        return f"{len(clips)} 段 · {round(total)} 秒"

    def _report(self, validation, use_mezzanine):
        """报告聚合：续跑时上游阶段产物从文件恢复，统计口径与全场一致。"""
        events = getattr(self, "events", None) or read_json(self.folder / "events.json")
        # 每源的检测/精查/复核/球门统计需要逐源累加
        detections, ball_rows, reviews = [], [], {}
        goal_regions = goal_anchors = 0
        modes = []
        for entry in self.entries:
            work = self.folder / entry["workdir"]
            for name, sink in (("detections.json", detections), ("ball_refinement.json", ball_rows)):
                path = work / name
                if path.exists():
                    sink.extend(read_json(path))
            path = work / "reviews.json"
            if path.exists():
                for key, value in read_json(path).items():
                    reviews[f"{entry['index']}:{key}"] = value
            path = work / "goals.json"
            if path.exists():
                info = read_json(path)
                goal_regions += len(info.get("regions", []))
                goal_anchors += len(info.get("anchors", []))
            path = work / "signals.json"
            if path.exists():
                modes.append(read_json(path).get("mode", "auto"))
        signals = {"mode": modes[0] if len(set(modes)) == 1 else "mixed"}
        refine_targets = getattr(self, "refine_targets", None)
        if refine_targets is None:
            refine_targets = {e["id"] for e in _pick_events(events, min(len(events), max(40, self.cfg.review_budget * 2)), .5)}
        review_targets = getattr(self, "review_targets", None)
        review_members = getattr(self, "review_members", None)
        if review_targets is None or review_members is None:
            queue = review_queue(events, self.cfg.review_budget, max(.5, self.cfg.unverified_min_activity))
            review_targets = {rep["id"] for rep, _ in queue}
            review_members = {member["id"] for _, cluster in queue for member in cluster}
        reviewed = sum(1 for e in events if "review" in e)
        review_skipped = sum(1 for e in events
                             if not e.get("review") and e["id"] not in review_members)
        candidate_coverage = getattr(self, "candidate_coverage", None)
        if candidate_coverage is None:
            candidate_coverage = coverage([(e.get("virtual_start", e["start"]),
                                            e.get("virtual_end", e["end"])) for e in events],
                                          self.info["duration"])
        clips = self.clips
        report = {"version": VERSION, "source": str(self.srcpaths[0]),
                  "source_count": len(self.srcpaths), "mode": signals["mode"],
                  "config": asdict(self.cfg), "duration": self.info["duration"], "candidates": len(events),
                  "reviewed": reviewed, "selected": len(clips), "detection_samples": len(detections),
                  "delivery": self.plan | {"mezzanine": use_mezzanine},
                  "budget": {"refined": len(refine_targets), "reviewed": len(review_targets),
                             "review_skipped": review_skipped,
                             "review_shared": sum(1 for e in events if (e.get("review") or {}).get("shared_review"))},
                  "shared_review_audit": _shared_audit(events),
                  "space": self.space,
                  "candidate_coverage": candidate_coverage,
                  "reviewed_coverage": coverage([(e.get("virtual_start", e["start"]),
                                                  e.get("virtual_end", e["end"]))
                                                 for e in events if "review" in e],
                                                self.info["duration"]),
                  "ball_refinement_samples": len(ball_rows),
                  "goal_regions": goal_regions,
                  "goal_anchors": goal_anchors,
                  "sources": [{"name": e["name"], "duration": e["info"]["duration"],
                               "width": e["info"]["width"], "height": e["info"]["height"]}
                              for e in self.entries],
                  "pacing": _pacing_stats(clips),
                  "compute": {**self.compute,
                              "encoder": (validation or {}).get("encoder", "none")},
                  "selected_seconds": sum(c["end"] - c["start"] for c in clips),
                  "warnings": self.warnings, "validation": validation, "timings": self.timings,
                  "elapsed_seconds": time.monotonic() - self.started,
                  "limitations": ["尚无用户真实素材准确率验证", "原片精查使用通用足球类别；每帧最多12块，可能仅部分空间覆盖",
                                  "候选覆盖全片不等于动作不漏检；语义使用8帧，冲突时16帧，快速动作仍可能遗漏", "边界为模型建议加上下文，未证明语义完整",
                                  "模式自动判断为运动启发式，允许手动指定", "不确认进球，不识别固定机位中的用户身份",
                                  "复核预算按活动量与足球证据排序，未进预算的窗口只靠活动量降级入选",
                                  "阶段级恢复；片段级断点仅对未变化规格生效，停止在阶段/片段边界生效"]}
        write_json(self.folder / "report.json", report)
        write_json(self.folder / "status.json", {"state": "completed" if clips else "empty", "stage": "done",
                                                 "progress": 100,
                                                 "message": "处理完成" if clips else "没有可靠可选片段",
                                                 "updated": time.time(),
                                                 "elapsed_seconds": report["elapsed_seconds"], "eta_seconds": 0})
        return report


def run(srcs, folder: Path, cfg: Config) -> dict:
    """srcs 可以是单个路径，也可以是路径列表（多素材合并成一个成片）。"""
    job = _Job(srcs, folder, cfg)
    resume = job.prepare()
    if resume == "analysis":
        job.analysis()
        job.selection()
    elif resume == "selection":
        job.selection()
    return job.render()
