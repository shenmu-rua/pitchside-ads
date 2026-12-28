# D7 模型导出与加速后端：任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D7 |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 优先级 | P1：模型能离开训练环境运行，换后端只改配置 |
| 依赖 | D6（标签 `d6`） |
| 基线标签 | `d7` |
| 设计决策 | ADR 0027～0028 |
| 对应 SRS | FR-MODEL-06～08；UC-12 |

## 1. 背景

训练出的模型只能在装了 PyTorch 和 Ultralytics 的电脑上运行，现场的工控机装不下几个 GB 的环境；推理慢，想换成 ONNX Runtime 或 TensorRT，
又担心导出之后结果变了；导出的文件随手放在桌面上，过两周不知道它是哪个模型、用什么参数导出的；TensorRT 引擎换了一块显卡就不能用，报错还看不懂。

本期只做“导出”：把模型导出成 ONNX、编译成 TensorRT 引擎，作为预测器的新后端，并且核对结果、比较速度。
推理本身（朴素的推理循环、帧源、结果绘制、多线程流水线）在 D8。

## 2. 目标

1. 一条命令导出 ONNX；有 NVIDIA 显卡时编译 TensorRT 引擎。导出结果和它的来历放在一起，记进模型说明。
2. 导出的模型作为预测器的新后端：评估、测速时换个名字就行；ONNX 后端只需要 onnxruntime，不需要 PyTorch。
3. 每次导出之后核对：和原来的模型比，预测结果差多少；必要时重新评估精度。
4. 引擎和显卡、TensorRT 版本绑定，换了环境明确提示重新编译。
5. 用 D0 的 benchmark 比较各个后端的速度。

## 3. 范围

**包含**：模型说明的导出记录与训练运行的 `exports/` 目录；导出器约定与注册表（`onnx`、`tensorrt`）；ONNX 的前处理与后处理；
`onnx`、`tensorrt` 两个预测器；导出后的一致性核对；`pitchside model export`、`pitchside model bench`；可选依赖组 `export`、`onnx`、`tensorrt`。

**不包含**：推理循环、帧源、结果绘制、多线程流水线（D8，SRS FR-INFER）；INT8 量化（需要校准数据）；
OpenVINO、CoreML 等其他格式（同样的约定，加一个导出器和一个预测器即可）。

## 4. 用户故事

- 作为部署工程师，我把模型导出成 ONNX，拷到只装了 onnxruntime 的电脑上照样能用，评估结果和原来几乎一样。
- 作为算法工程师，我想知道 ONNX 到底比 PyTorch 快多少，用一条命令比较几个后端的耗时分布。
- 作为部署工程师，我在研发环境编译的 TensorRT 引擎拷到现场的另一块显卡上，平台明确告诉我要重新编译，而不是报一串看不懂的错误。

## 5. 功能需求

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-1 | 必须 | 导出结果放进训练运行的 `exports/`；模型说明的 `exports` 记录格式、文件、md5、参数、工具版本、运行环境、核对结果 | FR-MODEL-07 |
| FR-2 | 必须 | 导出器以注册表项提供，声明可选依赖与能导出哪种预测器的模型；导出先写进临时目录，成功后再移入 | FR-MODEL-07 |
| FR-3 | 必须 | `onnx` 导出器：输入尺寸默认取模型训练时的，可指定 opset、动态尺寸；不修改训练运行里原来的权重 | FR-MODEL-07 |
| FR-4 | 必须 | `onnx` 预测器：用 onnxruntime 运行，前处理（等比缩放并填充）与后处理（解码、非极大值抑制、坐标还原）由平台实现，不依赖 PyTorch 和 Ultralytics；加载前核对文件 md5 与类别表 | FR-MODEL-06 |
| FR-5 | 必须 | 导出后核对：在测试集的若干张图上、用同样的输入比较原模型与导出模型的预测（配上的框数、框的偏移、置信度差），结果写进导出记录 | FR-MODEL-07 |
| FR-6 | 应当 | `tensorrt` 导出器与预测器（需要 NVIDIA 显卡）：记录显卡型号与 TensorRT 版本；加载时环境不一致，提示重新编译 | FR-MODEL-07 |
| FR-7 | 应当 | `pitchside model bench <模型> --backends …`：用 D0 的 benchmark 比较各后端单张图的耗时分布（平均、中位数、P95），记录为一次运行 | FR-MODEL-08 |
| FR-8 | 必须 | 架构测试：ONNX 后端不导入 PyTorch 和 Ultralytics | — |

## 6. 接口约定

```bash
uv run pitchside model export <模型> --format onnx [--imgsz 640] [--opset 17] [--dynamic]
uv run pitchside model export <模型> --format tensorrt [--half]          # 需要 NVIDIA 显卡
uv run pitchside eval run <模型> --predictor onnx                         # 用导出的模型重新评估
uv run pitchside model bench <模型> --backends ultralytics,onnx
```

训练运行目录新增 `exports/`：例如 `exports/yolo11n-320.onnx`、`exports/yolo11n-320-fp16.engine`。

## 7. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 正确 | 同样的输入（导出的固定尺寸，正方形）下，ONNX 后端与原模型在测试集上配上的框不低于 95%；评估时两者的输入形状可能不同，mAP 的差异要能说清来源 |
| 可移植 | 只装 onnxruntime 的环境能运行 ONNX 后端；没装任何框架时测试全部通过 |
| 可追溯 | 每个导出文件都能查到：哪个模型、什么参数、什么工具版本、在什么环境下导出 |

## 8. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 一个 Ultralytics 模型 | `uv run pitchside model export <模型> --format onnx` | `exports/` 下有 ONNX 文件；模型说明有导出记录与核对结果 |
| AC-2 | 已导出 ONNX | `uv run pitchside eval run <模型> --predictor onnx` | 能评估；与原模型的评估可比较指纹相同，在同一张表里 |
| AC-3 | ONNX 文件被替换 | 用 onnx 后端预测 | 报告 md5 不一致 |
| AC-4 | 已导出 ONNX | `uv run pitchside model bench <模型> --backends ultralytics,onnx` | 输出各后端的耗时分布 |
| AC-5 | 引擎记录的显卡与当前不同 | 用 tensorrt 后端预测 | 提示需要重新编译 |
| AC-6 | 全部完成 | `ruff format --check`、`ruff check`、`pytest`；`git log --oneline d6..d7` | 全部通过；每条提交符合格式，最新提交有标签 `d7` |

## 9. 完成定义

- [ ] AC-1 至 AC-6 全部通过（AC-5 用测试覆盖；有显卡时实际验证）
- [ ] 格式检查、静态检查与测试全部通过（`ruff format --check`、`ruff check`、`pytest`）
- [ ] AGENTS.md 已包含本阶段的全部规则
- [ ] ADR 0027～0028，CHANGELOG、README、架构说明已更新
- [ ] 已打标签 `d7`
