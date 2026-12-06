from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from .media import WindowReader, samples

ROOT = Path(__file__).resolve().parent.parent
EVENTS = {"shot", "save", "dribble", "pass", "tackle", "attack", "celebration", "none", "unknown"}

# 复核输出是单个 JSON，实测 82~150 token 即结束；320 只是浪费解码时间的上限。
MAX_NEW_TOKENS = 160


def compute_info() -> dict:
    """当前可用的算力路径。渲染/检测/复核都往这里取，避免各处各写一份判断。"""
    try:
        import torch
    except Exception as exc:
        return {"cuda": False, "device": "cpu", "dtype": "float32", "gpu": "-",
                "error": str(exc)}
    cuda = bool(torch.cuda.is_available())
    info = {"cuda": cuda, "device": "cuda:0" if cuda else "cpu",
            "dtype": "bfloat16" if cuda else "float32",
            "torch": torch.__version__, "built_cuda": torch.version.cuda}
    if cuda:
        prop = torch.cuda.get_device_properties(0)
        info.update({"gpu": prop.name, "memory_gb": round(prop.total_memory / 1e9, 2),
                     "compute_capability": f"{prop.major}.{prop.minor}"})
    return info


def release():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect(path: str, mode: str, fps: float, notify=lambda *a: None) -> list[dict]:
    # 禁用自动下载，离线模型不存在时明确失败。
    os.environ["YOLO_OFFLINE"] = "true"
    weights = ROOT / "models/yolo11s.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"未找到检测模型：{weights}")
    from ultralytics import YOLO
    import torch
    model = YOLO(str(weights))
    rows = []
    try:
        for t, frame in samples(path, fps):
            # 采样跟踪仅作为短时关联，不报告物理球速或进球几何结论。
            result = model.track(frame, persist=True, tracker="bytetrack.yaml" if mode == "sideline" else "botsort.yaml",
                                 classes=[0, 32], imgsz=960, conf=0.18, verbose=False,
                                 device=0 if torch.cuda.is_available() else "cpu")[0]
            boxes = []
            if result.boxes is not None:
                for box in result.boxes:
                    boxes.append({"class": int(box.cls.item()), "confidence": float(box.conf.item()),
                                  "xyxy": box.xyxy[0].tolist(),
                                  "track_id": int(box.id.item()) if box.id is not None else None})
            rows.append({"t": t, "boxes": boxes, "width": frame.shape[1], "height": frame.shape[0]})
            if len(rows) % 50 == 0:
                notify(t)
    finally:
        del model
        release()
    return rows


def parse_event(raw: str, duration: float) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型没有返回 JSON 对象")
    obj = json.loads(raw[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("模型响应必须为 JSON 对象")
    event = obj.get("event")
    if event not in EVENTS:
        raise ValueError("未知事件类别")
    value = obj.get("value")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("value 必须为 0～1 的有限数")
    evidence = obj.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("缺少可见证据")
    a, b = obj.get("start", 0), obj.get("end", duration)
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in [a, b]):
        raise ValueError("边界必须为有限数")
    if not (0 <= a < min(b, duration) and b <= duration + 0.1):
        raise ValueError("边界超出候选窗口")
    uncertainty = obj.get("uncertainty", "")
    if not isinstance(uncertainty, str):
        raise ValueError("uncertainty 必须为字符串")
    if event in {"none", "unknown"}:
        value = 0.0          # 否定事件没有编辑价值，避免 none+1.0 这类矛盾组合进入下游
    return {"event": event, "value": float(value), "evidence": evidence[:1200],
            "uncertainty": uncertainty[:1200], "relative_start": float(a), "relative_end": min(float(b), duration)}


def tile_regions(width, height, size=640, max_tiles=12, hints=()):
    """重叠切片；优先粗检球附近，其余均匀分布。预算不足时明确部分覆盖。"""
    def starts(length):
        if length <= size:
            return [0]
        return sorted(set([*range(0, length - size + 1, max(1, size * 3 // 4)), length - size]))
    tiles = [(x, y, min(width, x + size), min(height, y + size)) for y in starts(height) for x in starts(width)]
    priority = [i for i, (a, b, c, d) in enumerate(tiles) if any(a <= x < c and b <= y < d for x, y in hints)]
    remaining = [i for i in range(len(tiles)) if i not in priority]
    indices = priority[:max_tiles]
    if len(indices) < max_tiles and remaining:
        indices += [remaining[int(i)] for i in np.linspace(0, len(remaining) - 1, min(max_tiles - len(indices), len(remaining)), dtype=int)]
    return [tiles[i] for i in indices], len(tiles)


def suppress_balls(boxes, threshold=.4):
    kept = []
    for box in sorted(boxes, key=lambda b: -b["confidence"]):
        a, b, c, d = box["xyxy"]
        for other in kept:
            x, y, z, w = other["xyxy"]
            inter = max(0, min(c, z) - max(a, x)) * max(0, min(d, w) - max(b, y))
            area = (c - a) * (d - b) + (z - x) * (w - y) - inter
            if inter / max(area, 1e-9) >= threshold:
                break
        else:
            kept.append(box)
    return kept


def refine_balls(src: str, events: list[dict], detections: list[dict], notify=lambda *a: None) -> list[dict]:
    """候选附近原片切片精查，使用现有通用权重，不推断进球或球速。"""
    os.environ["YOLO_OFFLINE"] = "true"
    weights = ROOT / "models/yolo11s.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"未找到检测模型：{weights}")
    from ultralytics import YOLO
    import torch
    model = YOLO(str(weights))
    reader = WindowReader()
    rows = []
    try:
        for i, event in enumerate(events):
            notify(i, len(events))
            anchor = min(event["end"] - .1, max(event["start"], event["peak"]))
            times = sorted(set(max(event["start"], min(event["end"] - .1, anchor + delta)) for delta in [-.3, 0, .3]))
            frames = reader.read(src, times, width=None)
            for sample in frames:
                frame = np.asarray(sample.image)[:, :, ::-1].copy()
                h, w = frame.shape[:2]
                near = min(detections, key=lambda row: abs(row["t"] - sample.actual)) if detections else None
                hints = []
                if near and abs(near["t"] - sample.actual) <= 1:
                    for box in near["boxes"]:
                        if box["class"] == 32:
                            a, b, c, d = box["xyxy"]
                            hints.append(((a + c) / 2 * w / near["width"], (b + d) / 2 * h / near["height"]))
                tiles, total = tile_regions(w, h, hints=hints)
                found = []
                if tiles:
                    # 一次前向处理整帧的所有切片：逐切片调用会让 GPU 反复空转，
                    # 实测 12 块从 12 次调用降到 1 次，整段精查快 3 倍以上。
                    crops = [frame[b:d, a:c] for a, b, c, d in tiles]
                    results = model.predict(crops, classes=[32], conf=.18, imgsz=640, verbose=False,
                                            device=0 if torch.cuda.is_available() else "cpu")
                    for (a, b, c, d), result in zip(tiles, results):
                        if result.boxes is None:
                            continue
                        for box in result.boxes:
                            x, y, z, v = box.xyxy[0].tolist()
                            found.append({"class": 32, "confidence": float(box.conf.item()),
                                          "xyxy": [x + a, y + b, z + a, v + b]})
                rows.append({"candidate_id": event["id"], "requested_t": sample.requested, "t": sample.actual,
                             "width": w, "height": h, "boxes": suppress_balls(found),
                             "tiles_processed": len(tiles), "tiles_total": total,
                             "partial_spatial_coverage": len(tiles) < total})
    finally:
        del model
        release()
    return rows


class Reviewer:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        os.environ["HF_HUB_OFFLINE"] = "1"
        folder = ROOT / "models/qwen3-vl-2b"
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="sdpa").to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.reader = WindowReader()

    def _prepare(self, src: str, candidate: dict, mode: str, preference: str, frame_count: int):
        """抽帧 + 构造提示词；批量与单条共用，保证口径一致。"""
        duration = candidate["end"] - candidate["start"]
        relative_times = np.linspace(0, max(0, duration - 0.15), frame_count)
        sampled = self.reader.read(src, [candidate["start"] + float(t) for t in relative_times])
        images = [sample.image for sample in sampled]
        actual_times = [sample.actual - candidate["start"] for sample in sampled]
        camera_instruction = ("Focus on visible personal participation; camera shake alone is not an action."
                              if mode == "pov" else "Focus on continuous play; player counts alone do not prove an attack.")
        goal_note = ("Geometry anchor: sustained pressure crowded the goal mouth around this window; "
                     "look for shots, saves or the ball ending inside the goal, confirm only with visible evidence. "
                     if candidate.get("goal_anchor") else "")
        prompt = (
            f"Analyze this ordered sequence of football frames. Camera: {mode}. Preference: {preference}. "
            f"Actual frame times in seconds relative to the window: {[round(float(t), 3) for t in actual_times]}. "
            f"{camera_instruction} Detector observations (fallible, never proof): {json.dumps(candidate.get('ball_evidence', {}), ensure_ascii=False)}. "
            f"Window duration: {duration:.3f} seconds. Describe only visible evidence. Do not infer a goal from "
            "2D goal overlap, camera shake or cheering. If nothing relevant is visible choose none. "
            f"{goal_note}"
            "Return ONLY a JSON object with keys: event, value, evidence, uncertainty, start, end.\n"
            "event MUST be one of these exact lowercase strings: "
            "shot, save, dribble, pass, tackle, attack, celebration, none, unknown. "
            "event is a STRING, never a number.\n"
            "value is editorial relevance from 0 to 1 (NOT probability) and must be a graded number, "
            "not only 0 or 1; use 0 exactly when event is none.\n"
            "evidence and uncertainty are short Chinese strings. "
            "start and end are seconds within the window; preserve buildup and outcome.\n"
            'Format example (illustrative, do not copy the values):\n'
            '{"event": "attack", "value": 0.62, "evidence": "两名球员连续传递推进到禁区前沿", '
            '"uncertainty": "看不清球的落点", "start": 1.2, "end": 5.4}'
        )
        return sampled, images, prompt

    def review_batch(self, src: str, items: list[tuple[dict, int]], mode: str, preference: str) -> list[dict]:
        """批量复核多个窗口：一次前向处理整批，实测吞吐约 3.5 倍。

        GPU 在单样本逐 token 解码时大量空转（实测 36ms/token 且与 batch 大小无关），
        批处理把这部分空转填满。items 为 [(candidate, frame_count), ...]。
        任一窗口解析失败会单独标记，不影响同批其他窗口。
        """
        import torch
        prepared = []
        for candidate, frame_count in items:
            sampled, images, prompt = self._prepare(src, candidate, mode, preference, frame_count)
            prepared.append((candidate, sampled, images, prompt))
        if not prepared:
            return []
        started = time.monotonic()
        texts = [self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": image} for image in images]
              + [{"type": "text", "text": prompt}]}], tokenize=False, add_generation_prompt=True)
            for _, _, images, prompt in prepared]
        all_images = [image for _, _, images, _ in prepared for image in images]
        tokenizer = self.processor.tokenizer
        old_side = tokenizer.padding_side
        tokenizer.padding_side = "left"          # 生成任务必须左填充，否则输出错位
        try:
            inputs = self.processor(text=texts, images=all_images, return_tensors="pt",
                                    padding=True).to(self.model.device)
        finally:
            tokenizer.padding_side = old_side
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        raws = self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        elapsed = round(time.monotonic() - started, 2)
        results = []
        for (candidate, sampled, _, _), raw in zip(prepared, raws):
            duration = candidate["end"] - candidate["start"]
            try:
                result = parse_event(raw, duration)
                result["batch_repaired"] = False
            except (ValueError, TypeError) as exc:
                # 单条修复：整批为一条格式错误重跑代价太高，交给调用方按单条复核兜底
                result = {"error": str(exc), "raw": raw, "invalid": True}
            result["raw"] = raw
            result["elapsed_seconds"] = elapsed
            result["batched"] = len(prepared)
            result["sampling"] = "ordered frames; not goal verification"
            result["sample_times"] = [s.actual for s in sampled]
            result["requested_times"] = [s.requested for s in sampled]
            results.append(result)
        return results

    def review(self, src: str, candidate: dict, mode: str, preference: str, frame_count: int = 8) -> dict:
        import torch
        duration = candidate["end"] - candidate["start"]
        sampled, images, prompt = self._prepare(src, candidate, mode, preference, frame_count)
        messages = [{"role": "user", "content": [{"type": "image", "image": image} for image in images]
                     + [{"type": "text", "text": prompt}]}]
        started = time.monotonic()
        failures = []
        for attempt in range(2):
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            raw = self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            try:
                result = parse_event(raw, duration)
                break
            except (ValueError, TypeError) as exc:
                failures.append({"error": str(exc), "raw": raw})
                if attempt == 1:
                    raise ValueError(f"结构化复核失败：{exc}；原始响应：{raw[:1600]}") from exc
                messages += [{"role": "assistant", "content": raw}, {"role": "user", "content":
                    f"Correct ONLY the JSON schema. Validation error: {exc}. Allowed event strings are "
                    "shot, save, dribble, pass, tackle, attack, celebration, none, unknown. "
                    f"For non-football or no action use event=none, value=0. Required keys: event,value,evidence,uncertainty,start,end. "
                    f"Use numeric 0 <= start < end <= {duration:.3f}; value from 0 to 1. Never invent a positive action to fix the format."}]
        result["format_repairs"] = failures
        result["raw"] = raw
        result["elapsed_seconds"] = round(time.monotonic() - started, 2)
        result["sampling"] = f"{frame_count} ordered frames; not goal verification"
        result["sample_times"] = [sample.actual for sample in sampled]
        result["requested_times"] = [sample.requested for sample in sampled]
        return result

    def close(self):
        del self.model
        del self.processor
        self.reader.cache.clear()
        release()
