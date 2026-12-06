# 贡献指南

## 开发环境

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-app.txt
# 模型不入库，按 README「模型」一节自行放到 models/ 下
python -m tools.hardware_check   # 确认检测/复核/编码走的是哪个设备
```

## 跑测试

```powershell
python -m tests.run_offline            # 离线回归，约 90 秒，不启动 HTTP 服务
python -m unittest discover -s tests   # 全量，含上传工作器与 HTTP 接口
python prototype/selftest.py           # 旧规则原型的自检（合成素材）
```

新增行为请同时补测试。测试放在 `tests/`，按主题分类：`test_app.py`（决策与集成）、
`test_delivery.py`（交付/渲染/过渡/竖屏/BGM）、`test_optimization.py`（区间/解码/解析）、
`test_delivery.py::ComputeReporting`（算力路径）。

## 代码约定

- **分层不越界**：`media.py` 只放分析侧媒体工具，`render.py` 只放渲染，`motion.py` 只放运镜。
  这样「改渲染」不会让耗时的分析缓存失效（阶段签名按文件分组）。
- **阶段之间只用文件契约**：`signals.json → detections.json → events.json → timeline.json`，
  不要在内存里跨阶段传对象。
- **不信任自报**：需要判断「是否做对了」时，独立重新解码/比对，不要读自己刚写的标志位。
- **降级要留痕**：任何环节失败都不许静默，写进 `warnings` 并在报告里可见。
- **时间轴双写**：`timeline.json` 里 `start/end` 是虚拟时间（多素材累加），
  `real_start/real_end` 是该源内真实时间，所有出片路径都必须带 `real_*`。
- 中文注释与提示可以；标识符用英文。文件统一 LF（见 `.gitattributes`）。

## 提交 PR

1. 从 `main` 开分支，命名 `feat/…`、`fix/…`、`docs/…`
2. 提交信息写清「改了什么 + 为什么 + 怎么验证」
3. 确保 `python -m tests.run_offline` 全绿
4. 涉及画质/精度变化时，附上实测数据（PSNR、时长误差、响度、耗时）

## 不要提交

`sample video/`、`data/`、`models/`、`tmp/` 都在 `.gitignore` 中。请勿用 `-f` 强推素材或权重——
它们含真实比赛画面或大体积二进制。
