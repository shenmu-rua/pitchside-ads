# G34 栏面分割抗干扰验证

这项诊断衡量同一帧画质变化引起的像素并集 IoU 变化。输入限定为一份成功的 SoccerNet 单类栏面分割验证归档。输出只描述该模型在该验证版本上的表现。合成测试仅用于核对实现，本文不提供真实模型测量值。

## 入口与运行边界

在仓库工作区运行。无参数只打印两套固定方案，帮助和预览使用核心依赖，不读取模型、数据、运行记录或配置，也不创建运行。正式执行需使用已有的分割推理环境和本机归档，依赖沿用项目 `train` 可选组。

```powershell
uv run --no-sync python scripts/evaluate_board_robustness.py
uv run --no-sync python scripts/evaluate_board_robustness.py --help
```

将占位值换成已有 **val** 验证运行的完整引用。两种执行方式独立，任选其一。

```powershell
$ref = 'football-board-sn/mask-eval/<YYYYMMDD-HHMMSS-xxxx>'
uv run --no-sync python scripts/evaluate_board_robustness.py --quick $ref
uv run --no-sync python scripts/evaluate_board_robustness.py --full $ref
```

- `--quick` 强制 CPU。按样本身份升序排列，超过 4 帧时取零基序号 `floor(i × (N−1) / 3)`，其中 i 为 0、1、2、3。每帧 6 次推理，最多 24 次。用于检查流程，`validation_replayed` 固定为 false。
- `--full` 使用全部验证帧，每帧 17 次推理，沿用验证设备、输入尺寸、镜像、阈值及实例模型的预筛和 NMS 参数。实测设备不符即失败。
- 两种模式都先核对完整验证归档。快速模式只缩小推理量。平台的 `check_gate` 和 `board_masks._source` 需要核对整个发布目录和原始目录的文件指纹，涉及不同划分的文件哈希。只有验证分区的图像、标注和预测掩膜会被解码，预测器只接收验证画面。
- 引用必须是完整的 `数据集/mask-eval/运行编号`。不接受测试运行、模型别名、跨数据版本、模拟记录、缺失原始预测摘要的旧归档或阈值覆盖。不会申请、复用或计次测试票据。不会修改模型卡、原始验证文件或训练配置。
- 专项核验器以 `mask_part="val"` 核对逐帧预测、PNG 掩膜、选中阈值及汇总。推理前后都核验归档和权重，并比较训练记录、验证配置与模型卡摘要。来源核验失败时不发布当次指标。只有 `run.json` 中 `status=succeeded` 的输出可以使用。

## 固定扰动

每个档位直接从同一张原始 RGB 帧生成，宽高不变。抽样、选档和遮挡区域都不依赖真值、模型输出或场景标签。

| 条件 | 快速档 | 完整档 | 变换 |
| --- | --- | --- | --- |
| 原图 | 原图 | 原图 | 沿用验证解码器，重新推理作为配对基线 |
| 亮度 | 0.75 | 0.50、0.75、1.25、1.50 | Pillow Brightness 倍数 |
| 噪声 | 12 | 4、12、24 | RGB 各通道的零均值高斯噪声标准差，像素范围 0–255 |
| 模糊 | 2 | 1、2、4 | 原图像素为单位的 Pillow GaussianBlur 半径 |
| JPEG | 50 | 75、50、25 | 内存中以 4:2:0 编码一次，再解码回 RGB |
| 遮挡 | 25% | 10%、25%、50% | 全高居中竖条，颜色 RGB(128,128,128) |

噪声场由 UTF-8 字符串 `3401:<样本身份>` 的 SHA-256 大端整数初始化 NumPy PCG64。按 H×W×3 生成 float32 标准正态场，同帧各档复用相同随机序列，乘标准差后叠加，截断到 0–255、取最近整数。遮挡宽度为 `ceil(原图宽度 × 比例)`，左边界为 `floor((原图宽度−遮挡宽度)/2)`。图像库和 JPEG 编码器版本记录在 `dependencies` 中。

## 读数和比较条件

原始栏面真值 T 只取索引图中的 1。索引 2、3 只给原始整帧标记场景。每次预测 C 或 P 都按冻结的 `>=` 阈值还原到原图布尔掩膜，实例重叠只算一次。清洁预测 C 与验证归档逐像素异或。同设备有任何差异就中止。快速模式跨设备时记录 `archive_xor_pixels` 和 `same_device`，扰动仅对照本次 CPU 的 C。

每档全局 IoU 为所有帧交集像素总数除以并集像素总数，空帧误报计入并集。空对空没有 IoU，分母为零时用 JSON null。另列正帧平均 IoU、漏检、空帧误报率及像素级误报和漏报。各档的 `scenes` 按原始场景分组。

- **画质**使用固定 T 和完整原图。下降百分点 `drop_pp = 100 × [IoU(T,C) − IoU(T,P)]`。负值表示提高。静态曲线横轴是离散档位，虚线是零，断点不插值。
- **遮挡**单独统计。以 O 表示合成竖条，可见真值 V 为 T 去掉 O。`observed` 比较 V 与全画面 P，条内预测全部计入误报。`paired_clean` 和 `paired_perturbed` 分别比较 V 与去掉 O 后的 C 和 P。只有后两项给出同一可见区域内的下降百分点。另列遮挡面积、遮住的真值像素、条内误报像素、碰到栏面的帧数和完全遮住栏面的帧数。
- 汇总或场景缺少正帧时标记 `no_positive`。竖条未碰到任何栏面为 `no_target_hit`，所有栏面均被遮住为 `no_visible_target`，该档没有改变任何输入像素为 `unchanged_input`。这些情况的 `drop_pp` 为 null，仍保留可观测计数。解读时同时检查 `changed_images` 和 `hit_images`。

## 输出与复核

运行引用指向 `runs/<数据集>/mask-robustness/<运行编号>/`。

| 文件 | 用途 |
| --- | --- |
| `run.json`、`config.yaml` | 上游引用、输入摘要、协议、执行环境、实际参数与完成状态 |
| `metrics.json` | 样本身份、验证来源、阈值、设备、库版本、分档及分场景统计、产物摘要 |
| `frames.jsonl` | 每帧每档的尺寸、RGB 与预测摘要、变化像素和交并计数，遮挡另含同域配对计数 |
| `curves.svg` | 固定真值的亮度、噪声、模糊和 JPEG 四组验证曲线 |

先比对 `run.json` 的 `summary.metrics_sha256`，再按 `metrics.json` 内 `frames_sha256` 和 `curves_sha256` 复核明细和曲线。跨次比较前核对版本与划分指纹、样本指纹、协议指纹、设备和校准参数。快速检查不能替代完整验证。人为竖条只测这一种固定几何扰动，不能推断真实球员遮挡、连续视频鲁棒性或测试集表现。

```powershell
uv run --no-sync pytest -q tests/eval/test_board_robustness.py
```

测试仅用临时工作区、合成图、确定性返回值及随机布尔集合对照，覆盖两类预测器、校准复现、可见区域、失败条件、来源篡改和设备漂移。
