# 栏内标志旋转框先导实验

> 已追加[优化实验与最终选模规则](football-ablation.md)。另增加[小样本优化步数对照](exposure-updates.md)。随后增加[完整目标取景](exposure-window.md)与[分类投影初始化](exposure-prototype.md)。以下保留原始基线约定。测试推迟到所有对照组的验证结果和权重冻结之后。

## 问题与边界

在人工选定的场边广告栏区域内，YOLO11s-OBB 能否定位倾斜的标志？本实验只输出单类 `logo` 的四角点。输入已经裁好，不包含自动找栏的误差。没有品牌分类、拒识、曝光计时或部署验收。三次训练均需在指定数据、追踪与四角点评估核对通过后才能汇总。若验证阶段不存在可校准的预测，或没有任何 IoU ≥ 0.50 的正确定位，记录失败并停止该模型的测试。没有设定业务合格线。

## 样本来源与隔离

仅在本地作学术试验，使用 [ExposureEngine 固定版本](https://huggingface.co/datasets/SimulaMet-HOST/ExposureEngine/tree/a652cd0df28c889535adb0dfdd4aad30652cca6b)。按文件名前缀合并图片和标签索引，上游 train 有 32 个比赛编号，test 有 24 个，全部 24 个也出现在 train。排除这 24 场，只从剩余 8 场的 train 中筛选。没有用上游 val、test 的画面训练，也不与上游分数比较。

逐图查看剩余 157 帧，从含球衣、看台、场边栏面和错标的混合标注中选取 34 帧。保留可辨认的栏内区域。剔除边缘不完整的标志、含义存疑的文字和重复镜头，仍可能有漏标与局部遮挡。复核为本次建集过程的一部分，未经独立人工验收。先按比赛分组，裁剪继承源帧的分区。同一帧的多个区域互不重叠。分布如下。

| 分区 | 比赛编号 | 源帧 | 裁剪 | 四角框 | 偏离水平或垂直超过 0.1° |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练 | 12069、12271、12274、12375 | 15 | 19 | 69 | 43 |
| 验证 | 12094、156661 | 12 | 13 | 33 | 26 |
| 测试 | 12243、15542 | 7 | 7 | 35 | 22 |

39 张裁剪均含目标。训练集有 13 张裁剪来自同一场，样本高度相关且偏向清晰正例。只允许解读为这些裁剪上的定位结果，不能推断完整转播中的误报率。保留测试两场的另外 8 张无栏整帧，用于最终分割权重的独立误报检查，不作为标志训练或阈值选择数据。

跨来源复核使用 34 张标志源帧和 8 张无栏帧，对照 300 张 SoccerNet 原图。灰度缩放到 32×32，取二维 DCT 左上 8×8 系数与其中位数比较形成 64 位哈希。跨来源最小汉明距离 12，标志源帧跨分区最小距离 18。未发现相同哈希。此检查只能筛查近似画面，SoccerNet 包缺逐帧比赛编号，尚不能证明两来源之间比赛完全互斥，两个模型分开报告。

## 导入与质检

[清单](../configs/sources/football-logo-ee.yaml) 固定源文件摘要、分区、原图像素窗口与框数。原始 `source.json` 保存输入 SHA-256、原图尺寸、偏移、比例、原始品牌编号和角点。所有裁剪均不缩放，坐标回映时加左上偏移。137 个框全部回映并比对源标签，发布清单保留两位小数，单坐标最大绝对偏差小于 0.005 像素。

- 质检 `football-logo-ee/data/20261226-144152-8807`，0 错误、0 警告，未跳项、未丢样本。发布 `football-logo-ee/data/20261226-144154-ed2f`，报告 `football-logo-ee/report/20261226-144252-f47c`。
- 发布版本 `football-logo-ee@2f4c5d36ca44`，数据指纹 `fp1:sha256:ca07ffcf567c8d5fbe45eefe3437f7836ac4d4861013cd469fab2709e3b6f696`。
- 划分指纹 `fp1:sha256:232c9c59002ae02295b19554a7327704a0abd6eb5ed091c1864dfbd064611553`。

## 训练副本

所有开启更新记录的标志对照都只复制发布目录的训练与验证分区及原始配置。运行记录保存复制前的分区指纹和配置摘要。临时目录与原始发布隔离，框架写入的缓存不会传播回源文件。训练退出时释放本次副本，核验脚本另从发布目录复算摘要。发布版本深度检查仍核对所有文件的字节摘要。

## 训练前约定

使用 [YOLO11s-OBB 初始权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-obb.pt)，SHA-256 为 `43fa63102922e0701501241b307420d24fc55e080816888b18bf8c6f96b1a45a`。与[分割实验](soccernet-training.md)使用同一环境。输入 960，batch 4，80 轮，BF16，种子 42、137、2026。每次保留框架最佳权重，回读本地归档和 MLflow，分别在 13 张验证裁剪上评估。汇总三种子均值和样本标准差。

在裁剪原像素坐标上对真实凸四边形求交并比。单图 FP32 推理，候选置信度下限 0.001，NMS IoU 0.70，最多 100 个预测。按完整分数排序，逐图一对一匹配，以 101 点插值计算 AP50 和从 0.50 至 0.95、每隔 0.05 的平均 AP。置信度只在验证集上按 F1@0.50 最大化选取，并列取更高阈值，分数等于阈值也保留。以验证集四边形 AP50–95 选取一个种子，并列取较小种子。写入冻结记录后仅对该权重测试一次。报告 AP 时不按 F1 阈值截断。通用水平外接框结果和框架训练日志中的指标均不得替代四边形专项结果。

## 复现入口

先准备对应版本的源图、标注与预训练权重。仅首次导入才执行不带 `--verify` 的导入命令。缓存、原始样本、权重和 MLflow 数据库均不纳入 Git。

```powershell
uv run --no-sync python scripts/import_exposure.py cache/sources/exposure
uv run --no-sync python scripts/import_exposure.py cache/sources/exposure --verify
uv run --no-sync pitchside data check football-logo-ee
uv run --no-sync pitchside data prepare football-logo-ee
uv run --no-sync pitchside data verify football-logo-ee 2f4c5d36ca44 --deep
uv run --no-sync pitchside data report football-logo-ee 2f4c5d36ca44
uv run --no-sync pitchside train check football-logo-ee
uv run --no-sync pitchside train run football-logo-ee
# 另两次预检和训练分别加 --set framework.seed=137 与 --set framework.seed=2026
$model = 'football-logo-ee/train/<训练编号>'
uv run --no-sync python scripts/verify_training.py $model
uv run --no-sync python scripts/evaluate_logo_obb.py $model --part val --device 0
# 仅对选定模型执行，使用已归档的验证结果
uv run --no-sync python scripts/evaluate_logo_obb.py $model --part test --calibration 'football-logo-ee/obb-eval/<验证编号>'
```

核验默认不加载权重。对本机训练且来源可信的模型，追加 `--trusted-checkpoint` 可检查权重中记录的类别、种子、批大小、精度、尺寸和任务参数，同时输出框架自动选择的优化器与学习率。不要对来源不明的 PT 文件启用此选项。
