"""运镜特效：按片段类型给渲染滤镜链添加推/拉/摇（明显风格 1.15~1.25x）。

设计约束：
- zoom_at / center_at 是唯一的数学定义——ffmpeg zoompan 表达式与画质抽检的
  参考帧裁剪都从这里取，两处不允许各写一份近似；
- zoompan 表达式的斜率预计算成字面量，表达式里不放逗号，规避滤镜转义；
- d=1 保证输出帧数与输入一致，时长与帧率账目不变；
- 明显风格会裁掉画面边缘 15~20%，参数集中在 EFFECTS 里便于整体回调。
"""
from __future__ import annotations

# kind: (起始 zoom, 结束 zoom, 横向摇动幅度, 说明)
# zoom 以 1.0 为原取景；摇动幅度为取景中心在 ±range 内移动（相对画面宽的比例）。
EFFECTS: dict[str, tuple[float, float, float, str]] = {
    "push":      (1.00, 1.15, 0.00, "缓推"),      # attack：向动作推进，聚气（裁边 13%）
    "punch":     (1.08, 1.25, 0.00, "冲击推"),    # shot/save/进球锚点：快速推近
    "pan":       (1.15, 1.15, 0.12, "横摇"),      # dribble：横向跟摇（摇幅收敛）
    "pull":      (1.20, 1.05, 0.00, "缓拉"),      # pass：拉开交代全局
    "reveal":    (1.25, 1.00, 0.00, "拉远"),      # celebration：拉远释放
    "push_soft": (1.00, 1.12, 0.00, "轻推"),      # tackle：弱推进（裁边 11%）
}

_EVENT_EFFECT = {
    "attack": "push",
    "shot": "punch",
    "save": "punch",
    "dribble": "pan",
    "pass": "pull",
    "celebration": "reveal",
    "tackle": "push_soft",
}


# 普通片段加运镜的门槛：集锦内按分数排名的前 40%
MOTION_RANK_LIMIT = 0.4
# 即使事件类型适合，以下内容也不加运镜（未确认的内容不该被修饰）
_NO_MOTION_EVENTS = {"unverified_activity"}


def motion_for(clip: dict, rank: float | None = None) -> str | None:
    """片段 → 运镜种类。按强度筛选，不是每个片段都动。

    实测 17 段全给运镜时观感疲劳、也没有节奏对比（专业集锦多数镜头是静的）。
    规则：
      · 进球锚点 / 射门 / 扑救 → 必给冲击推（高潮必须强调）
      · 庆祝 → 拉远
      · 其余进攻类 → 只有 rank ≤ MOTION_RANK_LIMIT（集锦内分数前 40%）才给轻运镜
      · 未复核内容 → 一律不动
    rank 为 None 时视为“允许”（保持旧调用方兼容），渲染时会显式传入。
    """
    event = clip.get("event")
    if event in _NO_MOTION_EVENTS:
        return None
    if clip.get("goal_anchor"):
        return "punch"
    kind = _EVENT_EFFECT.get(event)
    if kind is None:
        return None
    if kind in {"punch", "reveal"}:
        return kind          # 射门/扑救/庆祝：高潮事件，必给
    if rank is None or rank <= MOTION_RANK_LIMIT:
        return kind
    return None


def motion_label(kind: str | None) -> str:
    return EFFECTS[kind][3] if kind else "—"


def zoom_at(kind: str, frac: float) -> float:
    """片段内时间比例（0~1）→ 缩放倍率。punch 在前 40% 完成推近后保持。"""
    z0, z1, _, _ = EFFECTS[kind]
    frac = min(1.0, max(0.0, frac))
    if kind == "punch":
        frac = min(1.0, frac / 0.4)
    return z0 + (z1 - z0) * frac


def center_at(kind: str, frac: float, direction: int = 1) -> tuple[float, float]:
    """片段内时间比例 → 取景中心（归一化）。只有横摇类横向移动。"""
    _, _, swing, _ = EFFECTS[kind]
    frac = min(1.0, max(0.0, frac))
    cx = 0.5 + direction * swing * (frac - 0.5)
    return cx, 0.5


def zoompan_filter(kind: str, frames: int, width: int, height: int,
                   direction: int = 1, fps: float = 30) -> str:
    """生成 zoompan 滤镜表达式（字面量斜率，表达式内零逗号）。

    frames 为片段总帧数；width/height 为输出尺寸（须偶数）。
    zoompan 变量：zoom 当前倍率、on 输出帧序号、iw/ih 输入尺寸。
    注意：zoompan 不看输入时间戳，只按自带 fps（默认 25）输出，
    必须显式传入目标帧率，否则片段时长会按比例漂移（实测 30fps→1.2 倍）。
    """
    z0, z1, swing, _ = EFFECTS[kind]
    frames = max(1, int(frames))
    if kind == "punch":
        # 前 40% 帧完成推近，之后保持；min 的逗号必须转义，否则被滤镜链当作分隔符
        slope_frames = max(1, int(frames * 0.4))
        z_expr = "min({}+{:.6f}*on/{}\\,{})".format(z0, z1 - z0, slope_frames, z1)
    elif z0 != z1:
        z_expr = f"{z0}+{z1 - z0:.6f}*on/{frames}"
    else:
        z_expr = f"{z0}"
    if swing:
        # 取景中心从 0.5-direction*swing/2 线性移到 0.5+direction*swing/2
        start = 0.5 - direction * swing / 2
        slope = direction * swing
        x_expr = f"(iw-iw/zoom)*({start:.6f}{slope:+.6f}*on/{frames})"
    else:
        x_expr = "(iw-iw/zoom)/2"
    return (f"zoompan=z='{z_expr}':x='{x_expr}':y='(ih-ih/zoom)/2'"
            f":d=1:s={width}x{height}:fps={fps:g}")


def reference_crop(kind: str, frac: float, img_w: int, img_h: int,
                   direction: int = 1) -> tuple[int, int, int, int]:
    """画质抽检用：相同时刻的取景窗口在原帧上的像素框（与滤镜同一数学）。"""
    zoom = max(1.0, zoom_at(kind, frac))
    cx, cy = center_at(kind, frac, direction)
    w, h = img_w / zoom, img_h / zoom
    x0 = min(max(0.0, cx * img_w - w / 2), img_w - w)
    y0 = min(max(0.0, cy * img_h - h / 2), img_h - h)
    return round(x0), round(y0), round(x0 + w), round(y0 + h)
