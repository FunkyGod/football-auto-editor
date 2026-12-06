# auto_highlight —— 足球视频自动集锦（v2）

把 1~2 小时的踢球录像压成「候选精彩片段」，人工勾选后自动拼成集锦。
**只用 ffmpeg + numpy**，不需要 GPU、不需要模型权重、不需要联网。

支持两种拍法，用的是两套不同的信号：

| | 场边广角（固定机位） | 第一视角 POV |
|---|---|---|
| 主信号 | 前景占比、球门区活动、音频瞬态 | 抖动高频分量、音频瞬态 |
| 运动帧差 | 不用（恒定偏高，无区分度） | 不用（镜头一直在动）|
| 可选增强 | `--roi` 标出球门区域 | — |

完整使用流程见项目根目录的 **`足球集锦制作流程.md`**。

## 这不是什么

- 不是全自动完美集锦。它是**启发式粗筛**：靠"画面里活动量突变"和"声音突变"找片段，不懂足球规则。
- 第一版一定会误剪（大脚解围、捡球、镜头晃动）。正确用法是**半自动**：先出候选表 + 缩略图，人工勾掉不要的，再渲染。

## 安装

已经建好 `.venv`（含 numpy 和一个自带的 ffmpeg 二进制）。如果 PATH 里已有 ffmpeg，脚本会优先用它。

```bash
python -m venv .venv
.venv/Scripts/pip install numpy imageio-ffmpeg
```

## 快速开始

```bash
# 场边广角（先截一帧量出球门位置，再填 --roi）
.venv/Scripts/python prototype/auto_highlight.py --input game.mp4 --outdir out \
    --mode sideline --roi 0.55,0.15,0.45,0.70 --review --thumbs

# 第一视角
.venv/Scripts/python prototype/auto_highlight.py --input pov.mp4 --outdir out --mode pov --review --thumbs

# 看着 candidates_sheet.jpg 删掉 candidates.csv 里不要的行，另存 selected.csv
.venv/Scripts/python prototype/auto_highlight.py --input game.mp4 --from-csv out/selected.csv --outdir out

# 不确定是哪种拍法就让脚本自己判断
.venv/Scripts/python prototype/auto_highlight.py --input x.mp4 --mode auto
```

Windows 也可以直接双击 `run.bat`（参数同命令行）。

## 输出

```
out/
  candidates.csv        候选：index,start,end,duration,peak,score,mode
  candidates_sheet.jpg  缩略图拼图（--thumbs），顺序对应 CSV 行号
  run_meta.json         模式判断、音轨状态、候选数、总时长
  thumbs/               单张缩略图
  highlight.mp4         拼接好的集锦
```

### 预设（一个机位一份配置）

```bash
python prototype/auto_highlight.py --input game.mp4 --outdir out --profile sideline-1080
python prototype/auto_highlight.py --input pov.mp4  --outdir out --profile pov
```

预设放在项目根目录的 `profiles/`，命令行参数会覆盖预设值，预设覆盖内置默认。
每次运行都会把 `version` 和 `profile` 写进 `run_meta.json`。

## 参数

| 参数 | 默认（场边 / POV） | 说明 |
|---|---|---|
| `--mode` | auto | `auto` 按全局位移自动判断，也可强制 `sideline` / `pov` |
| `--roi` | 空 | 场边专用：球门区域 `x,y,w,h`（0~1 归一化）|
| `--top` | 30 | 最多取多少段 |
| `--pre/--post` | 4.5/5.0 · 3.0/4.0 | 峰值前后保留秒数 |
| `--min-gap` | 20 · 12 | 两个峰的最小间隔 |
| `--max-total` | 300 | 集锦总时长上限（秒），0=不限 |
| `--threshold-pct` | 85 · 88 | 峰值阈值分位数，调高=更挑剔 |
| `--w-audio` | 0.7 · 1.0 | 音频权重。安静场地调低，风噪大也调低 |
| `--review` | 关 | 只出候选不渲染 |
| `--thumbs` | 关 | 生成候选预览拼图 |
| `--from-csv` | — | 跳过分析，按人工筛过的 CSV 渲染 |
| `--extra-score` | — | 外部模型打分 CSV（列 `t,score`），如球检测算出的危险度 |
| `--w-extra` | 1.0 | 外部打分的权重 |
| `--min-clip/--max-clip` | 3 / 20 | 片段时长上下限（秒） |
| `--xfade` | 0 | 片段间交叉淡入时长，0=硬切 |
| `--fps` | 30 | 输出帧率，所有片段会统一到该帧率 |
| `--encoder` | x264 | `nvenc` 用显卡硬件编码（快约 15%，但体积接近翻倍） |

### 接自己的模型

任何模型算出的"精彩度/危险度"曲线，只要写成两列 CSV（`t` 秒、`score` 分数），就能直接融合进评分：

```bash
.venv/Scripts/python prototype/auto_highlight.py --input game.mp4 --outdir out \
    --extra-score danger.csv --w-extra 1.5
```

这样你在 `模型选型与接入.md` 里接的球检测、VLM 打分，都不需要改脚本。

## 剪辑与拼接精度

渲染完成后会自动做时长校验：

```
▶ 渲染 4 段 → out/highlight.mp4
  时长校验: 预期 38.10s / 实际 38.13s / 误差 +0.03s  [PASS]
```

- 切点用 `trim` 滤镜，帧级精确（不是按关键帧跳切）
- 所有片段统一 fps / 分辨率 / SAR / 像素格式 / 采样率后再拼接
- 音频每段加 30ms 淡入淡出，消除切点爆音
- 片段超过 ~50 段自动分批编码 + 无损拼接（Windows 命令行长度限制）
- 无音轨视频自动降级为纯画面拼接

详细原理和实测数据见 **`精确剪辑与拼接方案.md`**。

## 原理

1. **音频**：16kHz 单声道，10ms 一帧算 RMS 与正向差分（瞬态）→ 抓踢球声、哨声、喊声、欢呼。
2. **画面**：5fps 抽样，缩到 160×90 灰度，同时算三样东西
   - 帧差：相邻帧平均绝对差
   - 前景占比：相对 EMA 背景的变化面积（固定机位下这才是"有多少人在动"）
   - 全局位移：相位相关，用来判断机位是固定还是手持
3. **抖动**：帧差里去掉 1 秒级缓慢变化后剩下的高频部分（POV 的"冲刺/急停/对抗"）。
4. **融合**：各通道用中位数/95 分位归一化后加权，1 秒平滑，找峰，扩成片段，去重叠，取 Top-N。
5. **渲染**：一次 `trim + concat`，不重复编码。

## 自检

```bash
.venv/Scripts/python prototype/selftest.py
```

自动生成场边 + POV 两段合成素材（各埋 4 个精彩时刻），验证模式识别与定位精度，30 秒内出结果。

最近一次结果：

```
[1/3] 场边广角 + 球门 ROI
  模式判断: sideline（位移 0.00% 画面宽）
  PASS  精彩点定位: peaks=[10.3, 25.3, 40.3, 51.7] 期望=[11.0, 26.0, 41.0, 52.5]

[2/3] 第一视角
  模式判断: pov（位移 10.00% 画面宽）
  PASS  精彩点定位: peaks=[8.0, 22.3, 35.0, 49.7] 期望=[8.5, 22.5, 35.5, 49.0]

[3/3] 无音轨降级
  PASS  无音轨时正常降级、不崩溃
```

## 已知限制

- 无声视频 → 只剩画面信号，命中率明显下降（场边素材基本废掉一半）。**拍摄时务必开麦**。
- 广角远景里球只有十几个像素，本方案**不做球的识别**，"精彩"是靠活动量和声音间接推断的。
- 大脚解围、捡球这类"响但不好看"的动作会误检——这正是需要人工确认那一步的原因。
- 转场、慢动作、配乐、竖屏裁切在流程文档里给了命令，但脚本本身不做。
- 多机位切换、自动跟随取景（360）还没实现。

## 下一步升级

1. **球检测**：接 `roboflow/sports`，算球速/距球门距离，替代前景占比 → 误检率通常能砍一半。
2. **音频事件分类**：YAMNet / PANNs 区分哨声、欢呼、普通喊叫。
3. **VLM 二筛**：候选片段交给视觉语言模型打分。
4. **360 自动取景**：`v360` + 动态 yaw。
