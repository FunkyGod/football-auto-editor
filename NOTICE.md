# 依赖许可与合规提示

本项目**自身代码**以 MIT 许可发布（见 `LICENSE`）。但默认依赖链里有几个组件有更强的许可要求，
对外分发或商用前请核对：

| 组件 | 许可 | 影响 |
|---|---|---|
| **Ultralytics YOLO**（`ultralytics` 包、`yolo11s.pt` 权重） | **AGPL-3.0** | 通过网络提供服务或分发含该组件的软件，可能需要按 AGPL 开源你的整套代码 |
| Qwen3-VL-2B 权重 | 遵循其模型卡（通义千问系列许可） | 商用前查阅官方条款 |
| FFmpeg | LGPL/GPL（取决于编译选项） | 以独立进程调用通常不触发传染；静态链接需注意 |
| PyTorch / Transformers | BSD-3 / Apache-2.0 | 宽松 |
| FastAPI / Starlette | MIT / BSD-3 | 宽松 |

## 如果 AGPL 不适合你的场景

**核心流程不依赖 AGPL 组件**：不装 `ultralytics`、不放 `models/yolo11s.pt` 时，
程序会自动降级为「只用规则信号」，仍然能出片（选片质量下降，见 `DEVELOPMENT.md`
的降级说明）。

想保留模型能力又要避开 AGPL，可以把检测器换成：

- **YOLOX**（Apache-2.0）
- **RT-DETR**（Apache-2.0）
- 自训练的 YOLOv8/YOLO11 检测头（Ultralytics 的商业许可可购买）

替换点在 `football/models.py` 的 `detect()` 与 `refine_balls()`，接口是
「输入帧/切片 → 输出 `{class, confidence, xyxy, track_id}`」，换实现不影响下游。

## 素材与隐私

仓库**不包含**任何比赛录像、模型权重或用户数据。`sample video/`、`data/`、`models/`
都在 `.gitignore` 中。基准标注只存时间戳与事件类型，不含画面或人物信息。
