# 可见栏面分割实验记录

[固定配方与数据来源](soccernet-training.md) · 单类 board · YOLO11s-seg · 960 像素 · RTX 4060 Laptop GPU · BF16 训练 80 轮，FP32 评估。推理保持原图比例，将所有可见栏面掩膜取并集。

## 验证集

每个模型都在相同的 100 帧上从 19 个阈值中选择全局 IoU 最大者。逐帧 IoU 取有栏帧算术平均。掩膜 AP 来自框架对最佳权重的实例级复验，不能替代像素 IoU。三种子汇总使用样本标准差。

| 降采样倍率 / 种子 | 训练编号 | 校准编号 | 阈值 | 全局 IoU | 逐帧 IoU | 掩膜 AP50 | 掩膜 AP50–95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 / 42 | 20261226-135834-8b71 | 20261226-142534-f015 | 0.20 | 0.7446 | 0.7317 | 0.5587 | 0.3673 |
| 4 / 137 | 20261226-142603-2e0c | 20261226-151003-47d7 | 0.20 | 0.7529 | 0.7363 | 0.5763 | 0.3711 |

### 验证集中的球网与遮挡

按整帧原始掩膜是否包含球网索引分组。两组均有遮挡标注，不能据此断定球网导致了全部差距。示例列给出该组逐帧 IoU 最低的编号，可回查原始掩膜和本次预测。

| 倍率 / 种子 | 含球网 56 帧 IoU | 示例 | 不含球网 44 帧 IoU | 示例 |
| --- | ---: | --- | ---: | --- |
| 4 / 42 | 0.6666 | valid/048.png | 0.8194 | valid/056.png |
| 4 / 137 | 0.6867 | valid/047.png | 0.8132 | valid/042.png |

## 追溯

从 `runs/football-board-sn/train/<训练编号>/` 读取模型卡与 `framework/weights/best.pt`，从 `runs/football-board-sn/mask-eval/<校准或测试编号>/` 读取 `metrics.json`、`predictions.jsonl` 和 `masks/`。下列训练已回读 MLflow 的终态、配置、逐轮记录和训练归档，训练引用和模型卡一致。

- 4 / 42，训练提交 `4acefe5`，评估提交 `8b69a1b`，MLflow `9116e38f20864a2abb701556bcf17eac`，权重 SHA-256 `ac2fadecfce33665f0cb4f1df793c5f06098d8e20ee098a3774409dedb14cf91`。
- 4 / 137，训练提交 `8b69a1b`，评估提交 `f16d7d8`，MLflow `37f8426cf26f4455951719a775cbc4a4`，权重 SHA-256 `4a4b0bdb149171f4511cd81396b88ef16f1c02897438dc0c56251d87dc4827fe`。

验证可比性指纹 `fp1:sha256:2712b5fa41cae416153a5e90b6071f5c8a21c2ef70c2eb8400ac64df71e602fa`。按下列方式复查，校准仅使用验证集。

```powershell
$model = 'football-board-sn/train/20261226-135834-8b71'
uv run --no-sync python scripts/verify_training.py $model
uv run --no-sync python scripts/evaluate_board_masks.py $model --part val --device 0 --nms-iou 0.70 --max-det 300
```
