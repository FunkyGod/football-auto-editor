#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selftest.py —— 自动生成两种拍法的合成素材，验证「模式识别 + 精彩点定位」是否仍然正常。

改完参数/算法后跑一遍，30 秒内知道有没有把东西改坏：
    .venv/Scripts/python prototype/selftest.py

判定标准：
  1. 场边素材被判为 sideline，POV 素材被判为 pov
  2. 每个埋入的"精彩时刻"都被找到，误差 ≤ 2.5 秒
"""
from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import auto_highlight as ah

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "..", "tmp", "selftest")
FF = ah.find_ffmpeg()

SIDELINE_EVENTS = [11.0, 26.0, 41.0, 52.5]
POV_EVENTS = [8.5, 22.5, 35.5, 49.0]


def gen_sideline(path: str) -> None:
    """固定机位的绿色球场：只在精彩时刻出现两个"球员"方块。"""
    enable = "+".join(f"between(t\\,{t-1.5}\\,{t+1.5})" for t in SIDELINE_EVENTS)
    audio = "+".join(f"between(t\\,{t-1.5}\\,{t+1.5})" for t in SIDELINE_EVENTS)
    vf = (f"drawbox=x='180+20*sin(2*PI*t*1.3)':y=140:w=28:h=55:color=white:t=fill:enable='{enable}',"
          f"drawbox=x='430':y=170:w=26:h=50:color=0x88ddff:t=fill:enable='{enable}'")
    cmd = [FF, "-y", "-v", "error",
           "-f", "lavfi", "-i", "color=c=0x14532d:s=640x360:r=25:d=60",
           "-f", "lavfi", "-i",
           f"aevalsrc=0.55*sin(2*PI*500*t)*({audio})+0.008*sin(2*PI*200*t):s=16000:d=60",
           "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", path]
    subprocess.run(cmd, check=True)


def gen_pov(path: str) -> None:
    """第一视角：画面一直在平移抖动，只有精彩时刻有声音/更强抖动。"""
    audio = "+".join(f"between(t\\,{t-1}\\,{t+1})" for t in POV_EVENTS)
    vf = "crop=640:360:x='mod(180+170*t,360)':y='(ih-oh)/2+18*sin(2*PI*t*2)'"
    cmd = [FF, "-y", "-v", "error",
           "-f", "lavfi", "-i", "testsrc2=s=1000x600:r=25:d=60",
           "-f", "lavfi", "-i",
           f"aevalsrc=0.5*sin(2*PI*700*t)*({audio})+0.01*sin(2*PI*300*t):s=16000:d=60",
           "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", path]
    subprocess.run(cmd, check=True)


def run(path: str, mode: str, roi=None):
    ta, sa, _ = ah.audio_scores(FF, path)
    vs = ah.analyze_video(FF, path, roi)
    w_audio = 0.7 if mode == "sideline" else 1.0
    score = ah.build_score(mode, vs, ta, sa, w_audio)
    grid = np.arange(0, len(score), dtype=np.float32) * ah.GRID
    pre = 4.5 if mode == "sideline" else 3.0
    post = 5.0 if mode == "sideline" else 4.0
    thr = 85.0 if mode == "sideline" else 88.0
    cls = ah.pick_clips(grid, score, 60.0, pre, post, 10.0, 10, 600.0, thr, mode)
    return vs, [c.peak for c in cls]


def check(name: str, got: list[float], expected: list[float], tol: float = 2.5) -> bool:
    ok = True
    used = set()
    for e in expected:
        hit = [g for g in got if abs(g - e) <= tol and g not in used]
        if hit:
            used.add(hit[0])
        else:
            ok = False
            print(f"    ✗ 漏掉 {e:.1f}s（最近的候选 {min(got, key=lambda g: abs(g-e)):.1f}s）" if got else "    ✗ 没有任何候选")
    extra = [g for g in got if g not in used]
    if extra:
        ok = False
        print(f"    ✗ 多出 {len(extra)} 段误检: {[round(x,1) for x in extra]}")
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: peaks={[round(g,1) for g in got]} 期望={expected}")
    return ok


def main() -> int:
    os.makedirs(WORK, exist_ok=True)
    s_path = os.path.join(WORK, "sideline.mp4")
    p_path = os.path.join(WORK, "pov.mp4")

    if not os.path.exists(s_path):
        print("生成场边测试素材…")
        gen_sideline(s_path)
    if not os.path.exists(p_path):
        print("生成 POV 测试素材…")
        gen_pov(p_path)

    results = []

    print("\n[1/3] 场边广角 + 球门 ROI")
    vs, peaks = run(s_path, "sideline", roi=(0.55, 0.15, 0.45, 0.7))
    det, ratio = ah.detect_mode(vs)
    print(f"  模式判断: {det}（位移 {ratio*100:.2f}% 画面宽）")
    results.append(det == "sideline")
    results.append(check("精彩点定位", peaks, SIDELINE_EVENTS))

    print("\n[2/3] 第一视角")
    vs, peaks = run(p_path, "pov")
    det, ratio = ah.detect_mode(vs)
    print(f"  模式判断: {det}（位移 {ratio*100:.2f}% 画面宽）")
    results.append(det == "pov")
    results.append(check("精彩点定位", peaks, POV_EVENTS))

    print("\n[3/3] 无音轨降级")
    mute = os.path.join(WORK, "pov_mute.mp4")
    if not os.path.exists(mute):
        subprocess.run([FF, "-y", "-v", "error", "-i", p_path, "-an", "-c:v", "copy", mute], check=True)
    ok_audio = ah.audio_scores(FF, mute)[2]
    vs2 = ah.analyze_video(FF, mute, None)
    results.append((not ok_audio) and ah.detect_mode(vs2)[0] == "pov")
    print(f"  {'PASS' if results[-1] else 'FAIL'}  无音轨时正常降级、不崩溃")

    print("\n" + ("全部通过 ✅" if all(results) else "有失败项 ❌"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
