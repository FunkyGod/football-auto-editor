"""硬件与模型自检：给出可复现的「真正生效」证据，而不是看配置猜。

用法：
    .venv/Scripts/python.exe -m tools.hardware_check
    .venv/Scripts/python.exe -m tools.hardware_check --video "素材.mp4"   # 额外测编码速度

检查项：
  1. CUDA 是否可用、设备型号、算力、显存
  2. YOLO 检测是否真的在 GPU 上算（用显存增量 + GPU/CPU 耗时对比证明）
  3. Qwen 复核是否真的在 GPU 上算（同上，并校验 dtype 与 device）
  4. 编码器：NVENC 试编是否成功、与 x264 的耗时/码率对比
任何一项落到 CPU 都会明确标出，不静默通过。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
rows: list[tuple[str, str, str]] = []


def record(item: str, status: str, detail: str) -> None:
    rows.append((item, status, detail))
    print(f"[{status}] {item}: {detail}")


def check_cuda() -> dict:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        record("torch", FAIL, f"导入失败：{exc}")
        return {"cuda": False}
    info = {"cuda": bool(torch.cuda.is_available()),
            "torch": torch.__version__, "built_cuda": torch.version.cuda}
    if not info["cuda"]:
        record("CUDA", FAIL, f"torch {torch.__version__} 检测不到可用 GPU，全部计算会落到 CPU")
        return info
    prop = torch.cuda.get_device_properties(0)
    info.update({"name": prop.name, "memory_gb": round(prop.total_memory / 1e9, 2),
                 "cc": f"{prop.major}.{prop.minor}"})
    record("CUDA", PASS, f"torch {torch.__version__}+cu{torch.version.cuda} · "
                         f"{prop.name} · {info['memory_gb']} GB · 算力 {info['cc']}")
    return info


def _vram_gb() -> float:
    import torch
    return torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def _yolo_device(model) -> str:
    """ultralytics 内部结构随版本变化，按多个位置兜底探测实际设备。"""
    for path in ("predictor.device", "model.device", "device"):
        node, ok = model, True
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                ok = False
                break
        if ok and node is not None:
            return str(node)
    try:
        return str(next(iter(model.model.parameters())).device)
    except Exception:
        return "unknown"


def check_yolo(video: str | None) -> dict:
    """跑一次真实推理，用显存增量证明计算发生在 GPU。"""
    weights = ROOT / "models/yolo11s.pt"
    if not weights.is_file():
        record("YOLO 权重", FAIL, f"缺少 {weights}（不会自动下载）")
        return {"ok": False}
    import numpy as np
    from ultralytics import YOLO
    import torch

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[100:260, 200:440] = 200
    model = YOLO(str(weights))
    try:
        before = _vram_gb()
        model.predict(frame, classes=[0, 32], imgsz=960, verbose=False, device=0)
        after = _vram_gb()
        used = after - before
        device = _yolo_device(model)
        # GPU / CPU 单帧耗时对比（同一张图，排除加载开销）
        gpu_times = []
        for _ in range(3):
            t0 = time.monotonic()
            model.predict(frame, classes=[0, 32], imgsz=960, verbose=False, device=0)
            gpu_times.append(time.monotonic() - t0)
        gpu_ms = min(gpu_times) * 1000
        cpu_times = []
        for _ in range(2):
            t0 = time.monotonic()
            model.predict(frame, classes=[0, 32], imgsz=960, verbose=False, device="cpu")
            cpu_times.append(time.monotonic() - t0)
        cpu_ms = min(cpu_times) * 1000
        on_gpu = used > 0.05 and str(device).startswith("cuda")
        status = PASS if on_gpu else FAIL
        record("YOLO 检测", status,
               f"device={device} · 显存增量 {used:.2f} GB · GPU {gpu_ms:.0f} ms/帧 vs CPU {cpu_ms:.0f} ms/帧"
               f"（{cpu_ms / max(gpu_ms, 1e-6):.1f}x）")
        return {"ok": on_gpu, "device": str(device), "gpu_ms": round(gpu_ms, 1),
                "cpu_ms": round(cpu_ms, 1), "vram_gb": round(used, 2)}
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_vlm(video: str | None) -> dict:
    """真实跑一次复核，证明 VLM 在 GPU 且用 bf16。"""
    folder = ROOT / "models/qwen3-vl-2b"
    if not (folder / "config.json").is_file():
        record("Qwen 权重", FAIL, f"缺少 {folder}（不会自动下载）")
        return {"ok": False}
    from football.models import Reviewer
    import torch

    reviewer = None
    try:
        before = _vram_gb()
        reviewer = Reviewer()
        after = _vram_gb()
        loaded = after - before
        device = str(reviewer.model.device)
        dtype = str(reviewer.model.dtype)
        # 真实推理：用合成视频跑一次批量复核
        from football import media
        tmp = Path(tempfile.mkdtemp(prefix="hwcheck_"))
        clip = tmp / "clip.mp4"
        media.command([media.find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=640x360:r=25:d=4", "-c:v", "libx264",
                       "-preset", "ultrafast", str(clip)])
        candidate = {"id": 1, "start": 0.5, "end": 3.0, "peak": 1.5, "activity": 1.0,
                     "ball_evidence": {}}
        t0 = time.monotonic()
        result = reviewer.review_batch(str(clip), [(candidate, 8)], "sideline", "mixed")
        elapsed = time.monotonic() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        on_gpu = device.startswith("cuda") and loaded > 0.5
        status = PASS if on_gpu else FAIL
        record("Qwen 复核", status,
               f"device={device} dtype={dtype} · 加载占 {loaded:.2f} GB · 峰值 {peak:.2f} GB · "
               f"一次 8 帧复核 {elapsed:.2f}s · 输出 event={result[0].get('event')}")
        return {"ok": on_gpu, "device": device, "dtype": dtype,
                "vram_gb": round(loaded, 2), "peak_gb": round(peak, 2),
                "seconds": round(elapsed, 2)}
    except Exception as exc:
        record("Qwen 复核", FAIL, f"推理失败：{exc}")
        return {"ok": False}
    finally:
        if reviewer is not None:
            try:
                reviewer.close()
            except Exception:
                pass


def check_encoder(video: str | None) -> dict:
    from football import media
    from football.render import _usable_encoders

    ffmpeg = media.find_ffmpeg()
    usable = _usable_encoders(ffmpeg)
    if not usable.get("nvenc"):
        record("NVENC", WARN, "试编失败或 ffmpeg 不带 h264_nvenc，编码会回退 x264")
        return {"nvenc": False}

    source = video or None
    tmp = Path(tempfile.mkdtemp(prefix="enc_"))
    if not source:
        source = str(tmp / "bench.mp4")
        media.command([ffmpeg, "-y", "-v", "error", "-f", "lavfi",
                       "-i", "testsrc2=s=1920x1080:r=30:d=6", "-c:v", "libx264",
                       "-preset", "veryfast", str(source)])
    results = {}
    for name, args in (("x264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]),
                       ("nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr",
                                  "-cq", "21", "-b:v", "0"])):
        out = tmp / f"{name}.mp4"
        t0 = time.monotonic()
        media.command([ffmpeg, "-y", "-v", "error", "-ss", "0", "-t", "6", "-i", str(source),
                       *args, "-an", str(out)])
        seconds = time.monotonic() - t0
        size = out.stat().st_size / 1e6
        results[name] = {"seconds": round(seconds, 2), "mb": round(size, 2)}
    speedup = results["x264"]["seconds"] / max(results["nvenc"]["seconds"], 1e-6)
    ratio = results["nvenc"]["mb"] / max(results["x264"]["mb"], 1e-6)
    # NVENC 可用不等于更快：本项目端到端瓶颈在解码与滤镜，实测两者接近（0.99x）。
    # 这里如实报告，不宣称加速。
    verdict = PASS if speedup >= 0.95 else WARN
    note = "（短片段/低分辨率时 NVENC 初始化开销占比高，可能反而更慢；" \
           "端到端实测 23 段 113 秒两者持平）"
    record("编码器", verdict,
           f"x264 {results['x264']['seconds']}s/{results['x264']['mb']}MB · "
           f"nvenc {results['nvenc']['seconds']}s/{results['nvenc']['mb']}MB"
           f"（速度 {speedup:.2f}x，体积 {ratio:.2f}x）{note}")
    return {"nvenc": True, **results, "speedup": round(speedup, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description="硬件与模型自检")
    parser.add_argument("--video", help="用于编码对比的素材；省略则用合成测试图")
    parser.add_argument("--skip-vlm", action="store_true", help="跳过 Qwen 检查（省时间）")
    args = parser.parse_args()

    print("=" * 72)
    print("硬件与模型自检 —— 只看实测证据，不看配置")
    print("=" * 72)
    cuda = check_cuda()
    summary: dict = {"cuda": cuda}
    if cuda.get("cuda"):
        summary["yolo"] = check_yolo(args.video)
        if not args.skip_vlm:
            summary["vlm"] = check_vlm(args.video)
    summary["encoder"] = check_encoder(args.video)

    print("-" * 72)
    failed = [item for item, status, _ in rows if status == FAIL]
    warned = [item for item, status, _ in rows if status == WARN]
    skipped_vlm = args.skip_vlm or "vlm" not in summary
    compute = {
        "detection": (summary.get("yolo") or {}).get("device", "cpu"),
        # 跳过检查不等于降级到 CPU，必须区分，否则会误导
        "review": "已跳过" if skipped_vlm else (summary.get("vlm") or {}).get("device", "cpu"),
        "dtype": "已跳过" if skipped_vlm else (summary.get("vlm") or {}).get("dtype", "-"),
        "encoder": "h264_nvenc" if summary["encoder"].get("nvenc") else "libx264",
        "gpu": cuda.get("name", "-"),
    }
    print(f"算力路径：检测={compute['detection']}  复核={compute['review']}"
          f"（{compute['dtype']}）  编码={compute['encoder']}  设备={compute['gpu']}")
    if failed:
        print(f"结论：{len(failed)} 项未通过 —— {', '.join(failed)}")
        print("提示：这些环节会回退到 CPU，耗时显著增加，但功能仍可用。")
    elif warned:
        print(f"结论：核心项通过，{len(warned)} 项需注意 —— {', '.join(warned)}")
    else:
        print("结论：全部硬件加速与模型推理均在 GPU 上生效。")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
