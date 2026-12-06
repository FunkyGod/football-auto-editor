"""技术自检：独立量测成片的切点、接缝、音画、规格，输出单文件 HTML。

与 pipeline 自报的校验不同，这里全部重新解码比对，不信任报告里的结论。
用法：
    python -m tools.technical_check --input 素材.mp4 --out tmp/techcheck/场次 --target 30
    python -m tools.technical_check --input ... --report-only tmp/techcheck/task   # 只重算已有任务
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image

from football import VERSION, media
from football.pipeline import Config, run

THRESHOLDS = {
    "cut_psnr": 35.0,        # 960 宽比对，NVENC cq21 实测 40+，crf20 更高
    "seam_psnr": 35.0,
    "duration_error": 0.05,  # 秒/段累计
    "audio_rms": -45.0,      # dBFS，低于此基本等于无声
    "click_ratio": 1.5,      # 接缝处样本跳变 / 全片 99.9 分位
    "av_drift": 0.04,        # 音视频时长差，秒
}


def best_match(target, reader, path, time_value, fps, window, width=960, source_fps=None):
    offsets = {step / fps for step in range(-window, window + 1)}
    if source_fps:
        span = int(round(source_fps / fps * window)) + 1
        offsets |= {step / source_fps for step in range(-span, span + 1)}
    times = sorted({max(0.0, time_value + offset) for offset in offsets})
    frames = reader.read(str(path), times, width)
    return max(((media.psnr(target.image, frame.image), frame.actual) for frame in frames), key=lambda row: row[0])


def audio_stats(path, seams):
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return {"audio": False}
        stream = container.streams.audio[0]
        rate = stream.rate
        chunks = [frame.to_ndarray() for frame in container.decode(stream)]
    if not chunks:
        return {"audio": False}
    data = np.concatenate(chunks, axis=1).astype(np.float32)
    mono = data.mean(axis=0) if data.ndim > 1 else data.ravel()
    peak = float(np.abs(mono).max()) or 1.0
    signal = mono / max(peak, 1e-9)
    rms = 20 * math.log10(max(float(np.sqrt((mono ** 2).mean())), 1e-9))
    first = np.abs(np.diff(signal))
    floor = float(np.percentile(first, 99.9)) or 1e-9
    clicks = []
    for seam in seams:
        index = int(seam * rate)
        window = first[max(0, index - int(rate * 0.01)): index + int(rate * 0.01)]
        clicks.append({"seam": round(seam, 3), "ratio": round(float(window.max()) / floor, 2) if window.size else 0.0})
    return {"audio": True, "sample_rate": rate, "seconds": round(len(mono) / rate, 3),
            "rms_dbfs": round(rms, 2), "click_floor": round(floor, 6), "clicks": clicks}


def mono_audio(path):
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None, 0
        stream = container.streams.audio[0]
        rate = stream.rate
        chunks = [frame.to_ndarray() for frame in container.decode(stream)]
    if not chunks:
        return None, rate
    data = np.concatenate(chunks, axis=1).astype(np.float32)
    return (data.mean(axis=0) if data.ndim > 1 else data.ravel()), rate


def envelope(signal, rate, hz=100):
    step = max(1, int(rate / hz))
    count = len(signal) // step
    if count < 8:
        return np.zeros(0, np.float32)
    return np.sqrt((signal[:count * step].reshape(count, step) ** 2).mean(1))


def audio_offset(source, anchor, output, seconds, rate_hint=100):
    """用能量包络互相关测音画偏移：成片 0 秒 vs 源片片段起点。"""
    if seconds < 1.5:
        return None
    src, src_rate = mono_audio(source)
    out, out_rate = mono_audio(output)
    if src is None or out is None or src_rate != out_rate:
        return None
    span = int(seconds * src_rate)
    begin = int(anchor * src_rate)
    if begin < 0 or begin + span > len(src):
        return None
    left = envelope(src[begin: begin + span], src_rate)
    right = envelope(out[:span], out_rate)
    if left.size < 8 or right.size < 8:
        return None
    size = min(left.size, right.size)
    left, right = left[:size] - left[:size].mean(), right[:size] - right[:size].mean()
    norm = math.sqrt(float((left ** 2).sum() * (right ** 2).sum())) or 1e-9
    lags = range(-30, 31)
    scores = [(lag, float((np.roll(right, lag) * left).sum()) / norm) for lag in lags]
    lag, score = max(scores, key=lambda row: row[1])
    return {"lag_ms": lag * 10, "correlation": round(score, 3)}


def framing(path, width=320):
    buffer = io.BytesIO()
    image = Image.open(path) if isinstance(path, (str, Path)) else path
    image = image.copy()
    image.thumbnail((width, width))
    image.save(buffer, "JPEG", quality=70)
    return base64.b64encode(buffer.getvalue()).decode()


def measure(source: Path, folder: Path, target_seconds: float, elapsed: float) -> dict:
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    clips_path = folder / "timeline.json"
    if not clips_path.exists():
        return {"source": str(source), "error": "没有 timeline.json", "report": report}
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    highlight = folder / "highlight.mp4"
    if not highlight.exists():
        return {"source": str(source), "error": "没有成片（未选出片段）", "report": report, "clips": clips}
    result = measure_core(source, highlight, clips, report, target_seconds, elapsed)
    stress = stress_test(source, folder, report, clips)
    if stress:
        result["stress"] = stress
    return result


def stress_clips(events: list[dict], count: int = 3) -> list[dict]:
    """从高活动候选里取互不重叠的片段，用于强制多段拼接的接缝压测。"""
    picked: list[dict] = []
    for event in sorted(events, key=lambda item: -float(item.get("activity", 0))):
        start = float(event["start"])
        end = min(float(event["end"]), start + 6.0)
        if end - start < 3:
            continue
        if any(start < other["end"] and end > other["start"] for other in picked):
            continue
        picked.append({"start": round(start, 3), "end": round(end, 3)})
        if len(picked) >= count:
            break
    return sorted(picked, key=lambda item: item["start"])


def stress_test(source: Path, folder: Path, report: dict, clips: list[dict]) -> dict | None:
    """成片不足 2 段时，用同一渲染通道强制拼 3 段，单独验证接缝。"""
    if len(clips) >= 2:
        return None
    events_path = folder / "events.json"
    if not events_path.exists():
        return None
    chosen = stress_clips(json.loads(events_path.read_text(encoding="utf-8")))
    if len(chosen) < 2:
        return None
    plan = report["delivery"]
    scale = plan["scale"] and not plan.get("mezzanine")
    out = folder / "seamtest"
    try:
        media.render(str(source), chosen, out, float(plan["fps"]),
                     width=plan["width"] if scale else None,
                     height=plan["height"] if scale else None,
                     pad=bool(plan["pad"]), encoder=report["validation"]["encoder"].replace("h264_nvenc", "nvenc").replace("libx264", "x264"),
                     quality=False)
    except Exception as exc:
        return {"error": str(exc), "clips": chosen}
    stress = measure_core(source, out / "highlight.mp4", chosen, report, 0, 0)
    stress["forced_clips"] = chosen
    stress["note"] = "强制 3 段拼接，只验证拼接通道，不代表选片结果"
    return stress


def measure_core(source: Path, highlight: Path, clips: list[dict], report: dict,
                 target_seconds: float, elapsed: float) -> dict:
    plan = report["delivery"]
    fps = float(plan["fps"])
    info = media.probe(str(highlight))
    source_info = media.probe(str(source))
    source_info.update(media.describe(str(source)))
    reader = media.WindowReader()

    rows, frames, cumulative = [], [], 0.0
    for index, clip in enumerate(clips):
        duration = clip["end"] - clip["start"]
        local = min(2.0, duration * 0.4)
        t_out = cumulative + local
        t_src = clip["start"] + local
        frame = reader.read(str(highlight), [t_out], 960)[0]
        value, matched = best_match(frame, reader, source, t_src, fps, 2, source_fps=source_info["fps"])
        rows.append({"index": index + 1, "start": round(clip["start"], 3), "end": round(clip["end"], 3),
                     "out_time": round(t_out, 3), "psnr": round(value, 2),
                     "offset": round(matched - t_src, 3),
                     "black": bool(np.asarray(frame.image.convert("L"), dtype=np.float32).mean() < 12)})
        frames.append({"kind": "clip", "label": f"片段 {index + 1}  源 {clip['start']:.1f}s",
                       "image": framing(frame.image)})
        cumulative += duration

    seams, seam_frames = [], []
    cursor = 0.0
    for index, clip in enumerate(clips[:-1]):
        cursor += clip["end"] - clip["start"]
        before = reader.read(str(highlight), [max(0.0, cursor - 1 / fps)], 960)[0]
        after = reader.read(str(highlight), [min(info["duration"] - 1e-3, cursor + 1 / fps)], 960)[0]
        prev_value, prev_at = best_match(before, reader, source, clip["end"] - 1 / fps, fps, 2, source_fps=source_info["fps"])
        next_value, next_at = best_match(after, reader, source, clips[index + 1]["start"] + 1 / fps, fps, 2, source_fps=source_info["fps"])
        seams.append({"index": index + 1, "at": round(cursor, 3),
                      "prev_psnr": round(prev_value, 2), "next_psnr": round(next_value, 2),
                      "prev_offset": round(prev_at - (clip["end"] - 1 / fps), 3),
                      "next_offset": round(next_at - (clips[index + 1]["start"] + 1 / fps), 3),
                      "black": bool(np.asarray(before.image.convert("L"), dtype=np.float32).mean() < 12
                                    or np.asarray(after.image.convert("L"), dtype=np.float32).mean() < 12)})
        seam_frames.append({"kind": "seam", "label": f"接缝 {index + 1}  {cursor:.2f}s",
                            "image": framing(before.image)})

    audio = audio_stats(highlight, [row["at"] for row in seams])
    audio["offset"] = audio_offset(source, clips[0]["start"], highlight,
                                   min(4.0, clips[0]["end"] - clips[0]["start"])) if clips else None
    expected = sum(clip["end"] - clip["start"] for clip in clips)
    duration_error = abs(info["duration"] - expected)
    source_bytes = source.stat().st_size
    checks = [
        {"name": "切点对齐", "value": f"{min(r['psnr'] for r in rows):.1f} dB（最低段）",
         "threshold": f"≥ {THRESHOLDS['cut_psnr']:.0f} dB", "passed": min(r["psnr"] for r in rows) >= THRESHOLDS["cut_psnr"],
         "detail": "成片抽样帧与源片同刻帧比对；翻转、错段、错位都会让它骤降"},
        {"name": "接缝连续",
         "value": ("成片仅 1 段，未检出接缝" if not seams else
                   ("无黑帧" if not any(s["black"] for s in seams) else "存在黑帧")),
         "threshold": "无黑帧且 ≥35dB",
         "passed": (None if not seams else (not any(s["black"] for s in seams)
                                            and all(min(s["prev_psnr"], s["next_psnr"]) >= THRESHOLDS["seam_psnr"] for s in seams))),
         "detail": "接缝前后各一帧都要对得上源片对应位置；单段成片时用接缝压测验证"},
        {"name": "时长误差", "value": f"{duration_error:.3f}s", "threshold": f"≤ {THRESHOLDS['duration_error']}s",
         "passed": duration_error <= THRESHOLDS["duration_error"], "detail": "成片实际时长 vs 片段时长之和"},
        {"name": "音轨状态", "value": "有音轨" if audio.get("audio") else "无音轨",
         "threshold": "与源一致", "passed": bool(audio.get("audio")) == bool(report["validation"]["audio"]),
         "detail": "源有音轨必须有，源没有不能凭空出现"},
        {"name": "响度", "value": f"{audio.get('rms_dbfs', -120)} dBFS", "threshold": f"> {THRESHOLDS['audio_rms']} dBFS",
         "passed": audio.get("audio") and audio.get("rms_dbfs", -120) > THRESHOLDS["audio_rms"],
         "detail": "整片 RMS；过低说明丢音或静音"},
        {"name": "接缝爆音", "value": f"最大 {max((c['ratio'] for c in audio.get('clicks', [])), default=0):.2f}x",
         "threshold": f"≤ {THRESHOLDS['click_ratio']}x", "passed": max((c["ratio"] for c in audio.get("clicks", [])), default=0) <= THRESHOLDS["click_ratio"],
         "detail": "接缝处样本跳变相对全片 99.9 分位；afade 30ms 生效时应接近 1x"},
        {"name": "音画偏移",
         "value": (f"{audio['offset']['lag_ms']:+d} ms（相关 {audio['offset']['correlation']}）"
                   if audio.get("offset") else "无法测定"),
         "threshold": f"≤ {THRESHOLDS['av_drift'] * 1000:.0f} ms",
         "passed": (None if not audio.get("offset") else
                    abs(audio["offset"]["lag_ms"]) <= THRESHOLDS["av_drift"] * 1000),
         "detail": "首段音频能量包络与源片互相关，直接测声音相对画面的偏移"},
        {"name": "音轨等长",
         "value": f"{abs(audio.get('seconds', 0) - info['duration']) * 1000:.0f} ms",
         "threshold": f"≤ {(THRESHOLDS['av_drift'] + 0.035 * max(1, len(clips))) * 1000:.0f} ms（AAC 按段补齐）",
         "passed": (not audio.get("audio") or
                    abs(audio.get("seconds", 0) - info["duration"]) <= THRESHOLDS["av_drift"] + 0.035 * max(1, len(clips))),
         "detail": "每段 AAC 末帧会对齐到 1024 样本，逐段累积约 21~32ms 尾部静音；不影响段内对齐"},
        {"name": "规格一致", "value": f"{info['width']}×{info['height']} @{info['fps']:.2f}",
         "threshold": f"{plan['width']}×{plan['height']} @{plan['fps']:.0f}",
         "passed": info["width"] == plan["width"] and info["height"] == plan["height"] and abs(info["fps"] - plan["fps"]) < 0.05,
         "detail": "实际输出与交付规格一致（竖屏、加边也算一致）"},
        {"name": "黑帧", "value": f"{sum(1 for r in rows if r['black'])} 个", "threshold": "0",
         "passed": not any(r["black"] for r in rows), "detail": "抽样帧亮度均值 < 12 视为黑帧"},
    ]
    passed = sum(1 for check in checks if check["passed"])
    total = sum(1 for check in checks if check["passed"] is not None)
    return {"source": str(source), "source_info": source_info, "folder": str(Path(highlight).parent),
            "target_seconds": target_seconds, "elapsed": round(elapsed, 1),
            "report": report, "info": info, "plan": plan, "clips": clips,
            "rows": rows, "seams": seams, "audio": audio, "checks": checks,
            "passed": passed, "total": total, "frames": frames + seam_frames,
            "source_bytes": source_bytes, "highlight_bytes": Path(highlight).stat().st_size}


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>技术自检报告 {version}</title>
<style>
:root{{color-scheme:light dark}}
*{{box-sizing:border-box}}
body{{margin:0;padding:20px;font:15px/1.6 -apple-system,"Segoe UI","Noto Sans SC",sans-serif;
background:#f6f7f9;color:#1c1e21}}
@media(prefers-color-scheme:dark){{body{{background:#16181c;color:#e8eaed}}
.card{{background:#1f2228!important;border-color:#2c3038!important}}
table th{{background:#242832!important}} td,th{{border-color:#2c3038!important}}
.badge.ok{{background:#14361f;color:#6ee7a0}} .badge.no{{background:#3a1717;color:#ff9b9b}}
.badge.skip{{background:#2a2e36;color:#b6bac2}}
.note{{color:#a8adb8!important}}}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:16px;margin:26px 0 10px}}
.sub{{color:#6b7280;font-size:13px;margin-bottom:18px}}
.card{{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:14px 16px;margin:12px 0}}
.row{{display:flex;gap:18px;flex-wrap:wrap}}
.metric{{min-width:110px}} .metric b{{display:block;font-size:19px}}
.metric span{{color:#6b7280;font-size:12px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{border-bottom:1px solid #e6e9ed;padding:8px 6px;text-align:left;vertical-align:top}}
th{{background:#f2f4f7;font-weight:600;font-size:12px;color:#4b5563}}
.badge{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}}
.badge.ok{{background:#e7f8ee;color:#0f7a3d}} .badge.no{{background:#fdeaea;color:#b42318}}
.badge.skip{{background:#eef0f3;color:#5b6472}}
.note{{color:#6b7280;font-size:12px}}
.thumbs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:8px}}
figure{{margin:0}} figure img{{width:100%;border-radius:8px;display:block}}
figcaption{{font-size:11px;color:#6b7280;margin-top:4px;line-height:1.4}}
ul{{margin:6px 0 0 18px;padding:0}} li{{margin:3px 0}}
</style></head><body>
<h1>技术自检报告</h1>
<div class="sub">版本 {version} · 生成 {stamp} · 本报告全部由独立重新解码量测得出，不采信流水线自报结论</div>
{body}
<div class="card"><h2 style="margin-top:0">已知未覆盖</h2>
<ul>
<li><b>HDR / 10bit 素材</b>：本轮素材均为 8bit，tonemap 链路只有单元测试，未在真实 HLG/PQ 上验证。</li>
<li><b>感知音画同步</b>：只能证明音轨存在、等长、接缝无爆音，不能证明口型/击球声对齐。</li>
<li><b>内容质量</b>：本报告不判断“片段值不值得看”，那是人工标注基准集的工作。</li>
<li><b>快动作顿挫</b>：50→30fps 抽取的观感未量化，需慢放人工确认。</li>
</ul></div>
<div class="sub" style="margin-top:24px">阈值来源：960 宽抽样比对下，单次 NVENC cq21 / x264 crf20 重编码实测 40~49dB；错段或翻转会掉到 12~20dB。28dB 以下基本可以确定内容错位。</div>
</body></html>"""


def check_table(checks: list[dict]) -> str:
    rows = ""
    for check in checks:
        state = check.get("passed")
        badge, label = ("skip", "未验证") if state is None else (("ok", "通过") if state else ("no", "未通过"))
        rows += (f"<tr><td>{html.escape(check['name'])}</td>"
                 f"<td>{html.escape(str(check['value']))}</td>"
                 f"<td class='note'>{html.escape(str(check['threshold']))}</td>"
                 f"<td><span class='badge {badge}'>{label}</span></td>"
                 f"<td class='note'>{html.escape(check['detail'])}</td></tr>")
    return ("<table><thead><tr><th>检查项</th><th>实测</th><th>阈值</th><th>结果</th><th>说明</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def seam_table(seams: list[dict]) -> str:
    rows = ""
    for seam in seams:
        rows += (f"<tr><td>{seam['index']}</td><td>{seam['at']:.2f}s</td>"
                 f"<td>{seam['prev_psnr']:.1f} dB</td><td>{seam['next_psnr']:.1f} dB</td>"
                 f"<td>{seam['prev_offset']:+.3f}s / {seam['next_offset']:+.3f}s</td>"
                 f"<td>{'是' if seam['black'] else '否'}</td></tr>")
    return ("<table><thead><tr><th>#</th><th>位置</th><th>接缝前一帧</th><th>接缝后一帧</th>"
            f"<th>两侧时间偏差</th><th>黑帧</th></tr></thead><tbody>{rows}</tbody></table>")


def clip_table(rows: list[dict]) -> str:
    body = ""
    for row in rows:
        body += (f"<tr><td>{row['index']}</td><td>{row['start']:.2f}–{row['end']:.2f}s</td>"
                 f"<td>{row['out_time']:.2f}s</td><td>{row['psnr']:.1f} dB</td>"
                 f"<td>{row['offset']:+.3f}s</td><td>{'是' if row['black'] else '否'}</td></tr>")
    return ("<table><thead><tr><th>段</th><th>源区间</th><th>成片内取样点</th><th>与源比对</th>"
            f"<th>时间偏差</th><th>黑帧</th></tr></thead><tbody>{body}</tbody></table>")


def render_html(runs: list[dict], path: Path, version: str) -> None:
    blocks = []
    for item in runs:
        name = Path(item["source"]).name
        if item.get("error"):
            blocks.append(f'<div class="card"><h2 style="margin-top:0">{html.escape(name)}</h2>'
                          f'<p class="badge no">{html.escape(item["error"])}</p></div>')
            continue
        report, plan, info = item["report"], item["plan"], item["info"]
        total, passed = item["total"], item["passed"]
        ok = passed == total
        head = "全部通过" if ok else f"{total - passed} 项未通过"
        blocks.append(f"""<div class="card">
<h2 style="margin-top:0">{html.escape(name)} <span class="badge {'ok' if ok else 'no'}">{head}</span></h2>
<div class="row">
<div class="metric"><b>{item['elapsed']:.0f}s</b><span>端到端耗时</span></div>
<div class="metric"><b>{report['duration']:.0f}s → {report['selected_seconds']:.0f}s</b><span>素材 → 成片</span></div>
<div class="metric"><b>{len(item['clips'])} 段</b><span>入选片段</span></div>
<div class="metric"><b>{plan['width']}×{plan['height']}@{plan['fps']:.0f}</b><span>交付规格</span></div>
<div class="metric"><b>{report['budget']['reviewed']}/{report['candidates']}</b><span>复核/候选</span></div>
<div class="metric"><b>{item['highlight_bytes'] / 1e6:.1f} MB</b><span>成片体积</span></div>
</div>
<div class="note">模式 {report['mode']} · 编码器 {report['validation']['encoder']} · 源 {item['source_info']['width']}×{item['source_info']['height']}@{item['source_info']['fps']:.0f} · 旋转 {item['source_info'].get('rotation', 0):.0f}° · 像素格式 {item['source_info'].get('pix_fmt', '?')}</div>
</div>""")
        blocks.append(f'<div class="card">{check_table(item["checks"])}</div>')
        blocks.append(f'<div class="card"><h2 style="margin-top:0">逐段切点</h2>{clip_table(item["rows"])}</div>')
        if item["seams"]:
            blocks.append(f'<div class="card"><h2 style="margin-top:0">接缝</h2>{seam_table(item["seams"])}</div>')
        cards = "".join(
            f"<figure><img alt='{html.escape(frame['label'])}' src='data:image/jpeg;base64,{frame['image']}'>"
            f"<figcaption>{html.escape(frame['label'])}</figcaption></figure>" for frame in item["frames"])
        blocks.append(f'<div class="card"><h2 style="margin-top:0">抽帧（成片实际画面）</h2><div class="thumbs">{cards}</div></div>')
        stress = item.get("stress")
        if stress and stress.get("checks"):
            blocks.append(f"""<div class="card">
<h2 style="margin-top:0">接缝压测 <span class="badge {'ok' if stress['passed'] == stress['total'] else 'no'}">{stress['passed']}/{stress['total']}</span></h2>
<div class="note">{html.escape(stress['note'])} · 强制片段：{html.escape(str(stress['forced_clips']))}</div>
<div style="margin-top:10px">{check_table(stress['checks'])}</div>
<div style="margin-top:12px">{seam_table(stress['seams'])}</div>
</div>""")
        elif stress and stress.get("error"):
            blocks.append(f'<div class="card"><h2 style="margin-top:0">接缝压测</h2>'
                          f'<p class="badge no">压测渲染失败：{html.escape(stress["error"])}</p></div>')
        warnings = report.get("warnings") or []
        if warnings:
            items = "".join(f"<li>{html.escape(str(entry))}</li>" for entry in warnings)
            blocks.append(f'<div class="card"><h2 style="margin-top:0">流水线警告</h2><ul>{items}</ul></div>')
    body = "".join(blocks)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.format(version=version, stamp=stamp, body=body), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="技术自检（独立量测）")
    parser.add_argument("--input", action="append", required=True, help="素材路径，可重复")
    parser.add_argument("--out", required=True, help="工作目录")
    parser.add_argument("--target", type=float, default=30)
    parser.add_argument("--review-budget", type=int, default=60)
    parser.add_argument("--delivery", default="auto")
    parser.add_argument("--report-only", help="跳过流水线，只重算已有任务目录")
    parser.add_argument("--reuse", action="store_true", help="复用同目录下已跑完的任务，只重新量测")
    parser.add_argument("--html", default="report.html")
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    runs = []
    if args.report_only:
        folder = Path(args.report_only)
        source = Path(json.loads((folder / "request.json").read_text(encoding="utf-8"))["source"]) \
            if (folder / "request.json").exists() else Path(args.input[0])
        started = time.monotonic()
        runs.append(measure(source, folder, args.target, time.monotonic() - started))
    else:
        for item in args.input:
            source = Path(item).resolve()
            existing = None
            if args.reuse:
                found = sorted(root.glob(source.stem[:40] + "_*"), key=lambda path: path.stat().st_mtime)
                existing = found[-1] if found else None
            folder = existing or root / (source.stem[:40] + "_" + str(int(time.time())))
            print(f"=== {source.name} -> {folder}", flush=True)
            if existing:
                elapsed = float(json.loads((folder / "report.json").read_text(encoding="utf-8"))["elapsed_seconds"])
            else:
                cfg = Config(target_seconds=args.target, delivery=args.delivery, review_budget=args.review_budget)
                started = time.monotonic()
                run(str(source), folder, cfg)
                elapsed = time.monotonic() - started
            print(f"=== 量测 {source.name}", flush=True)
            runs.append(measure(source, folder, args.target, elapsed))

    render_html(runs, root / args.html, VERSION)
    summary = []
    for item in runs:
        summary.append({"source": item["source"], "error": item.get("error"),
                        "passed": item.get("passed"), "total": item.get("total"),
                        "elapsed": item.get("elapsed")})
    (root / "technical.json").write_text(json.dumps({"runs": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告：{root / args.html}")


if __name__ == "__main__":
    main()