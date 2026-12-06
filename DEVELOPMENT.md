# 本地足球集锦工具 · 第一版

## 使用

双击项目根目录的 `启动足球集锦.bat`，保持命令窗口运行，然后在**运行工具的电脑**打开：

http://127.0.0.1:8765

选择平面视频、拍摄模式、期望时长，点击“上传并生成”。任务会排队，单个重型任务运行，结果可在页面播放。素材将复制到 `data/<任务编号>/`，请为源文件副本、代理和成片预留空间。

当前服务仅监听本机回环地址。在其他电脑或手机上，`127.0.0.1` 指向那台设备，不指向本机。暂不开放远程服务；远程使用可通过 Cindy 操作本机，或把素材传到这台电脑后运行命令行。不要直接把服务暴露到公网。

## 已实现

- 固定机位、第一视角及运动启发式自动模式。
- **规则与 AI 始终结合（唯一处理方式）**：规则信号产生候选并给出活动量，检测与语义复核补充判断；入选分数 = 0.75×模型价值 + 0.25×规则活动量。模型不可用时只降级该环节并写入报告，不切换到另一套流程。
- 实际接入本机 YOLO11s + ByteTrack/BoT-SORT，保存带时间戳的检测和采样跟踪结果。
- 实际接入 Qwen3-VL-2B，初次8帧；活动量/足球证据与否定结果冲突或模型不确定时，最多再用16帧复核一次。加密失败保留初次判断，不强行变为精彩。
- 原片候选附近三时刻小球切片精查，640像素重叠切片，每帧最多12块，坐标映射回原片并去重；部分覆盖明确记录。
- 规则峰值、检测变化、固定机位短时球轨迹变化、周期性窗口并集；补齐时间空档，分别报告候选与成功复核覆盖率。
- 抽帧按窗口一次寻址连续解码，返回真实PTS，32MiB有界帧缓存；手机旋转元数据每个文件版本探测一次。
- 偏好排序、重叠合并、时间区间NMS、时长预算；仍重叠的低分片段整体舍弃，不随意裁断动作。
- 从原片重新编码精剪、独立片段、拼接、完整解码和时长校验。
- **交付规格**：`--delivery auto|source|1080p|4k` 先定成片规格再裁剪；默认超过 1080p 的源降到 1080p 交付。宽高比差 3% 以内才等比直缩，否则加黑边，竖屏源按短边匹配。
- **编码器**：`--encoder auto|x264|nvenc`。auto 先真实试编一帧确认 NVENC 可用，不可用回退 x264，不静默失败。
- **抽样画质校验**：成片按段抽样与渲染源比对 PSNR 并检出黑帧；无特效片段低于 28dB、运镜片段低于 25dB，或有黑帧写入报告警告（运镜参考帧经裁剪+重采样合成，确定性损耗上限约 27dB；错段场景仅 ~11dB，区分度仍充足）。
- **片段级断点**：每段编码规格（源文件、区间、帧率、编码器）写入 `clips/00N.json`，规格一致且时长匹配才复用，重跑只补未渲染的段。
- **磁盘预检与 ETA**：开跑前按源时长预留代理/母版/片段空间，不足直接失败；状态文件带 `elapsed_seconds` 与 `eta_seconds`。
- **两级筛选**：候选标记 `focus`（规则峰/检测变化/球轨迹）与 `probe`（周期窗口/补窗）；只有 `focus` 与有足球证据的窗口进入原片精查和语义复核，其余按预算补位，未复核窗口入选分上限 0.30。
- **自适应窗口**：按活动曲线确定窗口长度（3 秒动作不会被拉成 16 秒），仍受 `window_seconds` 上限约束。
- **可选母版**：`--mezzanine auto|always|never`。母版是全片成本，只有重复出片或需要固定规格时才值得；默认只复用已存在的母版，不主动生成。
- **运镜特效**：`--no-motion` 关闭。固定机位推/拉/摇按片段类型自动匹配（`football/motion.py` 的 EFFECTS 表），`zoompan` 直接从源分辨率裁剪取景到交付尺寸，不加边；裁掉画面边缘 15~20%，渲染耗时约 +20%；未复核片段不做修饰。
- 上传、队列、进度、阶段级缓存恢复、停止请求、报告与预览。
- 模型失败时保留明确降级报告；静态零信号或模型判断无事件时不强行凑片。

## 使用边界

- 尚未用用户实际足球素材验证准确率。合成测试只能验证工程链路。
- 输入为 MP4/MOV/MKV/AVI/M4V/WEBM/MTS 平面视频；影石 INSV 等原始格式和360全景自动取景未实现。
- 全片检测在最长边960像素的代理上执行，候选精查回到原片，但仍使用通用YOLO权重；4K等素材可能只覆盖部分切片，远端小球仍可能遗漏。
- 语义分析为8/16帧有序多图，不是密集原始视频动作模型。窗口默认16秒，周期默认30秒，时间空档会另补窗口；候选时间覆盖100%不代表事件召回100%。
- 无自动球门标定、球速估计、进球确认、个人身份识别、多人身份长期追踪。
- 边界为模型建议加1秒上下文，模型不可用时保留活动窗口；超长片段以动作中心/规则关键时刻为锚点限长，尚未实现独立的逐帧动作边界模型。
- `personal` 偏好传给视频模型，不代表身份识别；固定机位仍处理全场。
- 目标时长为上限；完整窗口超过预算时可能没有可选片段。建议初次使用60秒以上目标。
- 可恢复已完成阶段及已成功复核候选；目标检测中断后该阶段重跑，渲染中断后重新渲染。
- 停止请求在阶段/候选窗口边界生效；代理生成、规则扫描和单次渲染期间可能需要等待。
- 不要同时启动多个服务实例或对同一结果目录运行多个 CLI 进程；异常关机后确认旧处理进程结束再恢复。
- 验证报告中的通过项为完整解码、时长、音轨与抽样画质，不等同于已检测感知音画同步或主观画质评分。
- 语义复核受 `review_budget` 限制（默认 60 个窗口）。未进预算的窗口只靠规则活动量降级入选，报告 `budget.review_skipped` 写明数量。
- 母版不会为“一次性出片”自动生成：28 分钟素材剪 2 分钟时，直接从原片切成片更快，因为母版要处理全片。一边是 28 分钟解码+缩放+编码，一边是 2 分钟；上一版自动建母版属于设计错误，已改为可选。

## 命令行

在项目根目录执行，路径包含空格时加双引号：

```powershell
.\.venv\Scripts\python.exe -m football.cli --input "D:\录像\比赛.mp4" --out "data\我的比赛" --mode sideline --target 120
.\.venv\Scripts\python.exe -m football.cli --input "D:\录像\第一视角.mp4" --out "data\第一视角" --mode pov --target 120
# 4K 素材：降到 1080p 交付，可用显卡时走 NVENC
.\.venv\Scripts\python.exe -m football.cli --input "D:\录像K.mp4" --out "dataK集锦" --delivery 1080p --encoder auto
```

重复同一命令可复用缓存。0.4 起缓存按阶段失效：只改 `--target` 等选段参数时检测与语义复核结果保留，从选段阶段自动续跑；改分析参数（模式、检测帧率、窗口、复核预算等）只重跑分析及其下游；只有**换源文件**才必须新建输出目录。阶段分组见 `football/pipeline.py` 的 `ANALYSIS_CONFIG / SELECTION_CONFIG / RENDER_CONFIG`。直接 CLI 运行若有 `cancel.request`，应先确认旧进程结束，再删除该请求文件。

高级参数：使用 `--config settings.json`，字段为 `mode, target_seconds, preference, detection_fps, scan_stride, window_seconds, min_seconds, max_seconds, fps, delivery, encoder, mezzanine, review_budget, review_batch, unverified_min_activity, quality_check, transitions, motion_effects, normalize_audio, title, subtitle, branding, bgm, bgm_level`。命令行等价参数：`--delivery`、`--encoder`、`--mezzanine`、`--review-budget`、`--no-quality`、`--no-transitions`、`--no-motion`。配置文件优先于其他CLI配置参数，数值范围由程序校验。可参考 `football/pipeline.py` 的 Config。`max_seconds` 默认 20 秒，用于限制单个入选片段长度；相邻窗口合并时也不会超过这个上限。

## 输出

```text
data/<任务编号>/
  source_001.mp4      上传的素材副本（多素材时 source_002…，最多 8 个）
  request.json        原始文件名与输入路径（sources 为源列表）
  config.json         界面任务配置
  status.json         状态与进度（含 elapsed_seconds / eta_seconds）
  sources.json        每个源的文件名、时长、尺寸与虚拟时间轴偏移
  manifest.json       按阶段分组的签名：input/analysis/selection/render
  input.json          汇总媒体元数据（duration 为全部素材之和）
  src_001/            每个源一个工作目录（单素材也是同样结构）
    proxy.mp4           该源的分析代理
    signals.json        规则信号
    detections.json     目标检测
    ball_refinement.json 原片切片精查
    reviews.json        语义复核
    goals.json          球门区域与进球锚点（可选）
    events.json         该源候选（真实时间）
  events.json         汇总候选（带 source_index 与 virtual_start/virtual_end）
  timeline.json/csv   跨素材统一选段：start/end 为虚拟时间，real_start/real_end 为该源真实时间
  mezzanine.mp4       交付母版（仅单素材 + --mezzanine always）
  clips/001.mp4       独立片段（按时间线顺序，可能来自不同源）
  clips/001.json      片段编码规格（断点复用依据）
  highlight.mp4       校验后的成片（无片段时不存在）
  report.json        结果、耗时、降级与当前限制（含 sources 与 shared_review_audit）
  run.log            界面任务的进程日志
```

## 分享级输出规范

成片必须符合各平台默认解释方式，否则会发白、偏色：

| 项 | 取值 | 原因 |
|---|---|---|
| 色彩范围 | `limited`（tv） | 手机源多为 `yuvj420p`（full）；平台按 limited 播，full 会发白 |
| 色彩空间 | BT.709 显式标记 | 否则 VUI 缺失，播放器各自猜 |
| 音频 | AAC 192 kbps / 48 kHz / 立体声 | 128k 在运动场景（欢呼、撞击）明显不足 |
| 分辨率/帧率 | ≤1080p / 30fps | 分享平台友好，体积可控 |
| 容器 | MP4 + faststart | 边下边播 |

`media.describe` 用 `pix_fmt` 是否以 `yuvj` 开头判断 full range；渲染时追加 `scale=in_range=full:out_range=limited`。质检的参考帧同步做 `_to_limited()`，避免色彩约定差异压低压 PSNR。

## 竖屏 9:16 取景

`--delivery vertical`（界面选「竖屏 9:16」）：从横屏素材**裁切**而非加黑边，输出尺寸按源能力吸附到 1080×1920 / 720×1280 / 540×960，放大不超过 1.5 倍（竖切宽度只有源高的 9/16，硬放大会糊）。

- 裁窗（`media.crop_window`）保持 9:16，宽度约源画面的 1/3，纵向保留全部场地
- 横向位置按该段**主体的平均水平位置**决定（来自检测到的人/球框中心，`_crop_centers`），不是死板居中——足球广角居中会把进攻一侧裁掉
- 同一段内取景固定（不逐帧跟随），画面不晃；代价是快速横移时主体可能短暂出画
- 质检的参考帧同步裁切，否则会误判；该档阈值再减 1.0 dB

## 背景音乐

`bgm` 指定音频文件、`bgm_level`（默认 -18 dB）控制音量。渲染末尾混入成片：

- `-stream_loop -1` 循环铺满全片 + `-shortest`，4 秒的 BGM 也能覆盖 2 分钟
- `amix=inputs=2:duration=first:normalize=0` —— **`normalize=0` 必须加**，否则原声被按音轨数衰减 6 dB
- 混音放在片头尾卡拼接**之后**，音乐才能贯穿片头
- 两端 1.5 秒淡入淡出

现场声是体育集锦的信息主体，BGM 只做垫底，所以默认压得较低。各段已做 loudnorm，BGM 不会显著改变整体响度（实测 -30dB 与 -6dB 只差 0.2 LU）。

## 片头片尾卡

`title` 非空且 `branding=True` 时，成片前加 2.0 秒标题卡、后加 1.6 秒结尾卡：
纯 ffmpeg `lavfi color` + `drawtext` 生成，不依赖外部素材；字体自动探测（找不到则跳过卡片）。
副标题留空时自动生成素材概况。

要点：
- Windows 字体路径的盘符冒号要转义成 `C\:/Windows/...`，标题里的逗号/冒号/方括号也要转义
- 卡片必须带 `anullsrc` 静音轨，否则拼接后成片会丢音轨
- 卡片用硬切接到正片（卡片自带淡入淡出），不走 xfade，避免动时长账目
- 卡片拼接必须在完整解码校验**之前**，否则校验的是拼接前的文件

## 响度与时间轴契约

**响度**：每段音频先 `loudnorm=I=-16:TP=-1.5:LRA=11` 再拼接。不同素材源的录音电平可能相差十几 dB，逐段归一化后拼接才不会忽大忽小；-16 LUFS 也符合分享平台（普遍按 -14 播放）并留 2 dB 余量。`normalize_audio` 默认开。

**时间轴**：`timeline.json` 里 `start/end` 是虚拟时间（多素材时累加偏移），`real_start/real_end` 是该源文件内的真实时间。**所有产出片段的路径都必须带 `real_*`**（`selection._with_real` 统一处理），渲染侧还有兜底换算与越界拒绝——漏掉会让多素材切到完全错误的位置。

## 性能与硬件利用

复核是主瓶颈（占 47~70%），做了两件事：

1. **prompt 加格式示例 + 强枚举**：实测首次输出格式正确率 0% → 100%，省掉代码里"格式修复"的第二次模型调用
2. **两轮批量复核**：8 帧粗判与 16 帧加密复核都按 `review_batch`（默认 4）成批推理。GPU 在单样本逐 token 解码时大量空转（36ms/token 且与批量无关），batch=4 实测 3.8 倍吞吐、显存 5.4GB

实测同一段 23.8 分钟素材：总耗时 33.6 → 10.8 分钟，复核 18.4 → 2.9 秒/窗口。
原片精查也改为「一帧所有切片一次前向」，不再逐切片调用。

`review_batch` 显存占用随批量线性增长：12GB 卡建议 ≤4，8GB 卡建议 2。

## 拼接与过渡

段与段之间用 **xfade 交叉淡化**（自适应 0.12~0.22 秒）：前一段淡出的同时后一段淡入，没有黑场闪烁。
过渡时长按相邻片段的画面差异自动选择：同场景 0.22 秒，换镜头 0.12 秒。
- 成片时长 = 各段之和 − 各处过渡之和；`validation.transition_plan` 记录每处时长，`join` 记录 `xfade` 或 `concat`
- 音频用 `acrossfade` 对齐同一重叠
- 每段短于过渡时长的 3 倍时自动退回硬切；交叉淡化失败也会回退硬切并写警告
- `--no-transitions` 关闭过渡，退回硬切（时长等于各段之和）

## 多素材合并

`--input` 接受多个路径，按给定顺序合并成一个成片：

```powershell
# 上下半场分别录制，合成一个 3 分钟集锦
.\.venv\Scripts\python.exe -m football.cli --input "上半场.mp4" "下半场.mp4" --out "data\整场" --target 180
```

处理方式：
1. 每个源独立跑完整分析（信号 → 检测 → 精查 → 语义复核），产物写在各自的 `src_NNN/`
2. 候选汇总到统一虚拟时间轴（第 N 个源的虚拟时间 = 前序素材时长之和 + 该源真实时间）
3. 跨源统一排序、去重、按时长预算挑选；切点吸附用**该源自己的**活动曲线
4. 渲染时每段从自己的源文件按 `real_start/real_end` 切片，统一输出到同一规格

规格统一规则（`pipeline.unified_plan`）：取各源交付计划中**最小**的宽高，任何源都不放大；宽高比与目标相差 >3% 时加黑边，不拉伸。多素材任务不使用母版（母版只对应单源）。


## 环境与安装

本机已有 Python 3.13、CUDA版PyTorch、模型权重；本轮已安装应用依赖。模型仅从 `models/yolo11s.pt`、`models/qwen3-vl-2b/` 加载，语义模型禁止在线下载。

新环境先安装与驱动匹配的PyTorch，再安装应用和模型依赖。`requirements-lock.txt` 是本机验证环境快照，含CUDA版包，不是跨机器通用安装保证。模型与第三方组件对外分发前需要核对各自许可，安装包不默认包含模型。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip install -r prototype/requirements-models.txt
```

## 验证

```powershell
# 技术自检：独立重新解码量测，出单文件 HTML 报告
.\.venv\Scripts\python.exe -m tools.technical_check --input 素材.mp4 --out tmp/techcheck --target 30
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_app.py -v
# 不启动HTTP服务的离线回归（跳过上传工作器测试）
.\.venv\Scripts\python.exe -m tests.run_offline
.\.venv\Scripts\python.exe prototype/selftest.py
.\.venv\Scripts\python.exe -m tests.smoke_models
.\.venv\Scripts\python.exe -m pip check
```

自动化测试覆盖参数和模型响应校验、静态无事件、选段预算/去重、原片切点、音轨保留、无音轨、可变帧率、取消恢复、缓存与失效、上传队列、损坏文件恢复、跨站请求拦截、文件访问白名单和视频Range请求；另覆盖交付规格、磁盘预检、母版生成与复用、片段级断点、抽样画质、两级筛选预算与自适应窗口（`tests/test_delivery.py`）。

## 接下来验证真实素材

先分别验证固定机位和第一视角的短片，查看 report.json 的降级、覆盖率，events.json 的初次/加密复核证据，以及成片完整性；再处理整场。原片精查与时间补窗会增加耗时，实际准确率与整场速度仍需真实素材测量。尚未接入T-DEED/ActionFormer等额外权重。

## 代码结构

```
football/
  pipeline.py    编排层：Config、阶段签名、断点续跑（run 的入口）
  candidates.py  L2 决策层·候选生成（规则峰/周期窗口/检测变化/球轨迹/空档补齐、簇合并复核）
  selection.py   L2 决策层·选段编排（证据融合打分、谷底切点吸附、重叠合并、NMS、时长预算、碎段节奏）
  goals.py       L1 几何：固定机位球门区域估计（时间投票）、球进门锚点
  models.py      L1 模型：YOLO 检测、原片切片精查、Qwen 语义复核
  media.py       L1 媒体工具：探测、交付规格、代理、窗口解码、帧读取（分析阶段使用）
  render.py      L3 渲染：片段编码、断点复用、交叉淡化拼接、母版、抽样质检
  motion.py      L3 运镜特效：片段类型 → 推/拉/摇映射，滤镜生成与质检参考帧共用同一数学
  intervals.py   时间区间运算
  cli.py / server.py / ui.html   命令行与 Web 入口
tools/benchmark.py  准确率基准：标注事件时间点 vs 选段时间线（召回/误选/边界误差）
benchmark/          标注与基准结果（仅验证用途，不参与训练）
```

## 已知问题与设计决策

这些是被实测推翻或纠正过的判断，改动相关代码前请先读。

### 画质与音频

- **全范围色彩必须转 limited**。手机素材常是 `yuvj420p`（full range 0-255），
  平台按 limited 解释会播成发白、低对比。`format=yuv420p` 只改像素分类，**不转取值范围**，
  必须用 `scale=in_range=full:out_range=limited` 并显式标记 `-color_range tv -colorspace bt709`。
- **`amix` 必须加 `normalize=0`**，否则原声被按音轨数衰减 6 dB。
- **响度归一用 `loudnorm` 单遍**到 -16 LUFS：实测 -35 → -17.3 LUFS，动态仍有 9.3 LU，
  不会压扁欢呼与哨声。`dynaudnorm` 压得太狠（LRA 6.6），不用。
- **源无声时 BGM 要作为唯一音轨**：条件不能写成 `if source_has_audio and bgm`，
  否则静音录像的用户音乐被静默丢弃。

### 剪辑与拼接

- **`zoompan` 默认按 25fps 输出、不看输入时间戳**，必须显式传 `fps=`，
  否则片段时长会漂移（实测 30fps 素材被拉长 1.2 倍）。
- **交叉淡化 0.4 秒对动作片段太长**：混合期间动作看不清，构图差异大的切换会看到人影重影。
  实测收敛到 0.12~0.22 秒（按画面差异自适应）。
- **段内不要再叠黑场 fade**：与交叉淡化叠加会变成「淡到黑 → 黑到亮 → 又交叉」，比硬切更花。
- **片段过短（< 过渡时长 × 3）时退回硬切**，否则重叠占比过高会吃掉太多内容。
- **时间轴要双写**：`start/end` 是虚拟时间，`real_start/real_end` 是该源真实时间。
  回填/合并等所有路径都必须带 `real_*`，否则多素材会切到完全错误的位置。

### 复核与预算

- **prompt 必须给格式示例 + 强枚举**：实测未加时首次输出格式正确率 0%，每次都靠「格式修复」
  再问一遍，等于双倍调用；加上后 0% → 100%。
- **批量复核有 3.8x 吞吐**：GPU 在单样本逐 token 解码时大量空转（36 ms/token 且与 batch 无关）。
  粗判与加密复核都要批量。
- **簇内共享复核结论要校验边界**：动作换算到成员窗口后必须与原窗口有 60% 以上重叠才共享，
  否则会制造「画面里没有那个动作」的伪片段（实测曾占成片 27%）。
- **锚点候选不该提权**：门前锚点的复核正例率实测低于平均，优先占预算反而挤掉更有希望的候选。

### 工程与缓存

- **`media.py` 与 `render.py` 必须分开**：阶段签名按文件分组，混在一起会导致
  「改一行渲染代码 → 整个分析阶段重跑」（实测白等 33 分钟）。
- **ffmpeg 对越界时间轴不报错**：它会重复末帧或静默截断，必须自己按时长夹取并校验。
- **模型只从本地路径加载，禁止在线下载**；缺失时降级并把原因写进报告。
- **GPU 不可用要告警**，不能静默走 CPU——`report.json` 的 `compute` 段记录每阶段实际设备。
