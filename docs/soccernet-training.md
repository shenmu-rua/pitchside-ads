# SoccerNet 可见广告栏分割实验

> 已追加[优化实验与最终选模规则](football-ablation.md)。以下保留原始基线约定。测试推迟到所有对照组的验证结果和权重冻结之后。

## 数据与适用范围

本次只训练转播画面中可见栏面这一类。使用 [SoccerNet-Banner](https://github.com/SoccerNet/sn-banner) 的[公开数据版本](https://huggingface.co/datasets/SoccerNet/BannerReplacement/tree/9a427d4fd1c8f31ac62468326bd8318eafcf3811)，仅作本地学术实验，原图、标签和模型不纳入 Git。按 [Gaspar 等，CVPR Workshops 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Gaspar_An_End-to-End_Pipeline_for_Virtual_Banner_Replacement_in_Football_Broadcasts_CVPRW_2025_paper.pdf) 沿用官方按比赛划分的三个分区。可出现同一球场。压缩包内没有每帧的比赛或播出版本编号，不能独立逐场复核。保留分区前缀，避免同名图片混淆。

导入脚本固定三份压缩包的 SHA-256。读取调色板索引 1，排除背景、球网和遮挡。每个可表示的连通域形成一条轮廓，保留反向内环，逐像素回填检查，整图只有退化像素时拒绝作为负样本。碎片数不代表实体广告牌数。所有图片均为 1920×1080。

| 分区 | 帧数 | 无栏帧 | 轮廓数 | 无法写入多边形的零面积像素 |
| --- | ---: | ---: | ---: | ---: |
| train | 100 | 0 | 438 | 23 |
| valid → val | 100 | 0 | 376 | 32 |
| test | 100 | 1 | 315 | 39 |

原始掩膜共有 20,552,506 个可见栏面像素，轮廓转换在 25 帧中共损失 94 个零面积像素，没有添加背景像素。专项评估直接使用原始 PNG。质检发现 59 处小于两像素的外接框边长，全部保留，未删除图片或目标。全套仅 1/300 无栏，无法估计普遍的无栏误检率，切镜、特写和不同联赛仍需独立验证。

- 质检运行 `football-board-sn/data/20261226-134827-14ca`，发布运行 `football-board-sn/data/20261226-134848-1e48`，两份报告在 `runs/football-board-sn/report/20261226-134940-ed76/`。
- 数据版本 `football-board-sn@f0ada83eb26d`。数据指纹 `fp1:sha256:b4d7620c46f3d95d4d1d10241a92e2853d272a5d050750006828f52e5001b242`。
- 划分指纹 `fp1:sha256:19f9c0109eeb819319daa93c75508759eb915cc625ee93439679b5dcc7c0e63c`。

[逐次训练与验证记录](soccernet-results.md)

## 训练前约定

假设更细的监督掩膜能改善狭长栏面和遮挡边界。基线使用 [YOLO11s-seg 预训练权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-seg.pt)，SHA-256 为 `1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3`。输入 960，batch 4，80 轮，BF16，单卡。固定其余参数，只比较训练掩膜降采样倍率 4 和 2。两组均用种子 42、137、2026。比较每个种子的结果和组均值、样本标准差。保留每次训练的框架最佳权重，不按测试集挑选轮次。

主要指标是原图上单帧所有栏面预测的并集与可见栏面真值的交集像素总和，除以并集像素总和。附报有栏帧的平均 IoU、无栏帧误检计数和验证集实例掩膜 AP。只在验证集从 0.05 至 0.95 每隔 0.05 选置信度阈值，取全局 IoU 最高者，并列时取较高阈值。NMS IoU 固定为 0.70，最多保留 300 个预测。以三次验证集全局 IoU 均值决定方案，平手保留基线。该方案中取验证全局 IoU 最高的种子，并列取较小种子。冻结权重、阈值和推理参数后只评估一次测试集。没有普遍误检率保证，不设置生产别名。

### 框架指标和原图指标

本机 Ultralytics 8.4.255 的 `v8SegmentationLoss` 会将分割原型插值到监督掩膜的尺寸。960 方形输入下，两组的监督网格分别为 240×240 和 480×480，分割头原生输出尺寸相同。两组都使用重叠实例索引图。框架按框和掩膜的 mAP50–95 之和选择 `best.pt`。框架验证时真值掩膜的重采样路径随倍率不同，实例 AP 仅作诊断。主比较统一使用原始 PNG 上的可见栏面并集 IoU，按实际生效的 batch 和输入尺寸检查可比性。

### 无栏补充检查

从[标志数据来源](exposure-training.md)中预先固定 12243、15542 两场的 8 张无栏整帧。包含球衣标志、草坪、倒地或庆祝特写和转播图层。[帧清单](../configs/sources/football-board-negatives.yaml)记录场景、尺寸和 SHA-256。只用最终选中分割模型和其验证集参数评估一次，阈值以上非空掩膜的并集计为一张误报帧。保留误报像素数、掩膜和分场计数。样本由逐帧筛查选出，包含同一镜头的相邻帧，以独立的 `mask-negatives` 运行保存，不合并到官方测试，也不用于调整阈值。归档后可[用 CPU 回读误报计数](verify-board-negatives.md)，对照清单和测试凭据。

## 复现入口

在仓库根目录使用 Python 3.12、uv、train 和 infer 依赖组，确保激活支持 BF16 的 CUDA 版 PyTorch。此次本机从独立的 `cache/cu126` 加载 torch 2.14.1+cu126 和 torchvision 0.29.1+cu126，使用 Ultralytics 8.4.255 和 MLflow 3.19.0。缓存不随仓库分发。将三份 ZIP 放入 `cache/sources`，将核对过摘要的权重放入 `models/pretrained`。原始数据首次导入才执行不带 `--verify` 的命令。

```powershell
uv run --no-sync python scripts/import_soccernet.py cache/sources
uv run --no-sync python scripts/import_soccernet.py cache/sources --verify
uv run --no-sync pitchside data check football-board-sn
uv run --no-sync pitchside data prepare football-board-sn
uv run --no-sync pitchside data verify football-board-sn f0ada83eb26d --deep
uv run --no-sync pitchside data report football-board-sn f0ada83eb26d
uv run --no-sync pitchside train check football-board-sn
uv run --no-sync pitchside train run football-board-sn
# 其余组合用 --set framework.seed=137 等覆盖种子，对照组再加 --set framework.mask_ratio=2
$model = 'football-board-sn/train/<运行编号>'
uv run --no-sync python scripts/verify_training.py $model
uv run --no-sync python scripts/evaluate_board_masks.py $model --part val --device 0 --nms-iou 0.70 --max-det 300
# 仅对冻结的获选模型执行
$calibration = 'football-board-sn/mask-eval/<验证编号>'
uv run --no-sync python scripts/evaluate_board_masks.py $model --part test --calibration $calibration
uv run --no-sync python scripts/evaluate_board_negatives.py $model --calibration $calibration
```

每次训练自动复制独立数据目录，并在结束后深度核对发布版本。模型卡记录相对权重路径，核验脚本回读对应 MLflow 运行、逐轮指标及归档文件。追踪未完成或核对失败时，该次运行不进入对照表。

从第二次校准起，`metrics.json` 同时记录逐帧预测的 SHA-256 和入选阈值下掩膜目录的内容指纹。加载校准时同步核验。首轮校准 `20261226-142534-f015` 的原始归档保持不变，事后对 100 张掩膜核得目录指纹 `fp1:sha256:53c36d1f5ed44db080fe0be17d6a5264dc1dcdcaf1317a396bfc6d70f3044a3d`，逐帧 JSONL 的 SHA-256 为 `b68902e87726888e647b861eb56131f59111f9e452159e1f01bae65168c57261`。没有保存每个候选阈值的完整预测掩膜，候选曲线仅留聚合值。

核验默认不加载权重。对本机训练且来源可信的模型，追加 `--trusted-checkpoint` 可检查权重中记录的类别、种子、批大小、精度、尺寸和任务参数，同时输出框架自动选择的优化器与学习率。不要对来源不明的 PT 文件启用此选项。
