# D2 数据转换：任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D2 |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 优先级 | P0：划分、质检、训练都只认统一表示 |
| 依赖 | D1（标签 `d1`） |
| 基线标签 | `d2` |
| 设计决策 | ADR 0013、0014 |
| 对应 SRS | FR-CONV-01～09；第 6.1 节工作区区域；第 6.2 节支持的标注格式；IF-PLG-01 |

## 1. 背景

客户给的标注是 Pascal VOC 的 XML，开源数据是 COCO 的 JSON，同事用 LabelMe 标了一批，训练框架只认 YOLO 的 txt。
如果每遇到一对格式就写一个转换脚本，N 种格式要 N×(N−1) 个转换器，同一个坐标换算的坑要在每个脚本里各踩一次。
本阶段建立数据模块：所有格式先读成平台自己定义的统一表示，再从统一表示写出；格式差异只出现在读取器和写出器里。
网上下载的数据集，文件夹的摆法也各不相同。规定一种摆法、摆错了提示用户改，等于让用户去搬几万个文件；
平台应当自己找到图片和标注，分不清时才停下来问。

## 2. 目标

1. 工作区里有固定的位置放人写的配置、原始数据和处理结果，原始数据和配置受保护。
2. 同一份数据不管用哪种格式、哪种摆法读进来，得到的统一表示完全相同。
3. 加一种格式只新增一个文件，不改动已有的代码。
4. 每种格式都有往返测试证明读写正确。
5. 分不清就报错：一张图片都没找到、标注全都对不上、两份标注争一张图，都不能当成“成功”。

## 3. 范围

**包含**：区域登记；通用注册表第一版；统一表示（框、轮廓、关键点）与任务类型；图片尺寸与 EXIF 方向；
样本清单；数据集配置；自动扫描（找图片、算样本身份、配标注）；VOC、COCO、YOLO、LabelMe 读取器；YOLO、COCO、VOC 写出器；往返测试；`pitchside data convert`、`pitchside data new`；
数据模块的子包结构与对应的架构规则。

**不包含**：划分、数据集版本与指纹（D3）；数据质检与清洗（D4）；读取器的可配置参数（D3 的注册表第二版）；
分割、旋转框、关键点的训练与评估（本阶段只保证读得进、写得出，后面各阶段先做检测）。

## 4. 用户故事

- 作为算法工程师，我拿到一份 VOC 格式的安全帽数据，想一条命令转成 YOLO 格式。
- 作为算法工程师，我从网上下载了一份 YOLO 数据，解压放进 `data/raw/` 就想用，不想先改一遍文件夹名字。
- 作为数据标注负责人，同一批图片有人用 LabelMe 标、有人用 VOC 标，我想确认两边读进来是同一份数据。
- 作为开发者，我要支持一种新格式，希望只写一个文件，不碰已有的代码。

## 5. 功能需求

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-1 | 必须 | 区域表登记 `configs/`（人写，进 git，受保护）、`data/raw/`（原始数据，受保护）、`data/processed/`（生成区，可清理）；`pitchside init` 按区域表建齐；`pitchside reset --dataset` 自动包含 `data/processed/<数据集>` | 6.1、FR-RST-07 |
| FR-2 | 必须 | 通用注册表：名字检查；同一个名字被两处代码登记时报错并指出两处位置；查不到时列出全部可选项并提示最相近的名字 | FR-CONV-05 |
| FR-3 | 必须 | 统一表示 `Box`、`Obj`、`Sample`：绝对像素、左上与右下两个角点、从 0 起算，坐标规范到 0.01 像素；`Obj` 带 `difficult`、`crowd` 两个标记，另有可选的轮廓 `polygons` 与关键点 `keypoints`；创建后不可修改 | FR-CONV-01、09 |
| FR-4 | 必须 | 图片尺寸按 EXIF 方向校正；标注声明的尺寸是未校正的方向时，框、轮廓、关键点一起按 EXIF 方向变换；声明的尺寸与图片对不上时报错 | FR-CONV-01 |
| FR-5 | 必须 | 样本身份是图片的相对路径去掉只说明用途的目录名（`images`、`labels`、`JPEGImages`、`Annotations` 等），正斜杠分隔；它只由文件自己的路径算出，新增数据时老样本的身份不变；标注状态分已标注、无目标、未标注；样本清单按身份排序 | FR-CONV-02、03 |
| FR-6 | 必须 | 数据集配置 `configs/datasets/<名称>.yaml`：人写、程序只读；可选的 `task`（detect、segment、obb、pose，不写就是 detect）；未知字段提示相近的写法；错误信息带“文件 › 字段”位置 | FR-CONV-06 |
| FR-7 | 必须 | 读取器 VOC、COCO、YOLO、LabelMe，一种格式一个文件，按名字登记；不要求固定的目录结构，见第 6 节 | FR-CONV-04 |
| FR-8 | 必须 | 写出器 YOLO、COCO、VOC；YOLO 按 `task` 写四种任务的行格式；写出时把目标格式装不下而丢弃的信息告诉用户；图片优先用硬链接 | FR-CONV-04 |
| FR-9 | 必须 | 每种可写出的格式都有往返测试：写出、读回，统一表示完全一致 | FR-CONV-08 |
| FR-10 | 必须 | `pitchside data convert <名称> --to <格式>` 记录为一次运行；写出样本清单与目标格式到 `data/processed/<名称>/` | FR-CONV-07 |
| FR-11 | 必须 | `pitchside data new <名称> --format <格式>` 生成配置初稿；原始数据已就位时从数据里统计类别，并从标注内容猜任务类型；已有文件不覆盖；数据还没放时说清放哪里 | FR-CONV-06 |
| FR-12 | 必须 | 数据模块分子包：`data/core` 放统一表示、配置、样本清单，`data/convert` 放转换；功能子包只依赖 core，core 不依赖任何功能子包，由架构测试检查 | 2.5 约束 |
| FR-13 | 必须 | 自动扫描：在 `data/raw/<来源目录>/` 里找出图片和标注，用算身份的同一条规则配对；一张图片都没有、标注全都对不上、两份标注对应同一张图、两张图算出同一个身份、同一个文件夹里两张类别表不一致，都报错并说明怎么改 | FR-CONV-04 |
| FR-14 | 必须 | 图片散在各处时，转换服务按身份整理进 `data/processed/<名称>/source/`（硬链接），后面的步骤统一用“图片目录 / 样本身份”找图片 | FR-CONV-07 |

## 6. 数据接口约定：各格式的内容与标准位置

写出时一律用下面的标准位置；读取时不要求，第 6.1 节的摆法都要能直接读。

| 格式 | 图片 | 标注 | 说明 |
| --- | --- | --- | --- |
| VOC | `JPEGImages/` | `Annotations/`，每张图一个 XML | 像素坐标从 1 起算；`size` 给出图片尺寸；`difficult` 标记 |
| YOLO | `images/` | `labels/`，每张图一个 txt；类别名在 `classes.txt` | 都是相对图片宽高的比例，按显示方向理解；类别名也认 `data.yaml` 的 `names`、`*.names`；关键点数据要有 `kpt_shape` |
| COCO | `images/` | `annotations.json`，一个 JSON 管很多张图 | `bbox` 为左上角加宽高；类别按 `categories` 的编号对应；`iscrowd` 标记；`segmentation`、`keypoints` |
| LabelMe | 与标注同目录 | 每张图一个同名的 JSON | 只读；矩形读成框，多边形读成轮廓，其他形状跳过并提示 |

### 6.1 必须能直接读的摆法

| 格式 | 摆法 | 常见来源 |
| --- | --- | --- |
| VOC | `JPEGImages/a.jpg`、`Annotations/a.xml` | 标准 |
| VOC | `train/a.jpg`、`train/a.xml` | Roboflow |
| VOC | `images/a.jpg`、`annotations/a.xml` | Kaggle |
| VOC | `VOC2007/JPEGImages/…`，另有分割掩码、`ImageSets/` | 官方 |
| YOLO | `images/a.jpg`、`labels/a.txt`、`classes.txt` | 标准 |
| YOLO | `images/train/a.jpg`、`labels/train/a.txt`、`data.yaml` | Ultralytics |
| YOLO | `train/images/a.jpg`、`train/labels/a.txt`、`data.yaml` | Roboflow |
| YOLO | 图片和 txt 混放，类别表是 `obj.names` | darknet |
| COCO | `train/a.jpg`、`train/_annotations.coco.json` | Roboflow |
| COCO | `train2017/a.jpg`、`annotations/instances_train2017.json` | 官方 |

以上任何一种外面再多套一层文件夹，或者是 macOS 打的压缩包（多出 `__MACOSX/`、`._a.jpg`），也要能读。

## 7. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 可扩展 | 新增一种格式只新增读取器（及写出器）文件，修改已有文件数为 0（SRS NFR-EXT-01） |
| 可复现 | 同样的原始数据与配置，样本清单逐字节相同 |
| 安全 | 程序不修改原始数据和人写的配置 |
| 可测试 | 测试在临时目录里现场生成图片和标注，不依赖外部数据 |

## 8. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 新的工作区 | `uv run pitchside init` | 建出 `configs/`、`data/raw/`、`data/processed/` |
| AC-2 | 演示数据放在 `data/raw/helmet/`（VOC） | `uv run pitchside data new helmet --format voc` | 生成 `configs/datasets/helmet.yaml`，类别为 helmet、head；再执行一次不覆盖 |
| AC-3 | 已完成 AC-2 | `uv run pitchside data convert helmet --to yolo` | 输出样本数、各状态与各类别的数量；生成样本清单与 YOLO 目录；记录一次运行 |
| AC-4 | 同一份演示数据的 VOC、COCO、YOLO、LabelMe 四个版本 | 分别读成统一表示 | 四份样本清单逐字节相同 |
| AC-5 | 配置里把格式写成 `vocc` | `uv run pitchside data convert helmet --to yolo` | 显示错误与提示“是不是想写 voc”，退出码 1 |
| AC-6 | 已完成 AC-3 | `uv run pitchside reset --dataset helmet` | dry-run 列出 `runs/helmet` 与 `data/processed/helmet`，不涉及原始数据和配置 |
| AC-7 | 同一批图片，一份是图片和 XML 混放的 VOC，一份是 train、valid、test 分开放的 YOLO | 各自 `pitchside data new`、`pitchside data convert` | 不改任何文件夹名字就能读；两份样本清单逐字节相同 |
| AC-8 | 一份 YOLO 数据 | `uv run pitchside data new x --format voc --source <它的目录>` | 报错，说出目录里有多少个 .txt，退出码 1 |
| AC-9 | 一份旋转框的 YOLO 数据 | `pitchside data new`、`pitchside data convert --to yolo` | 配置里写着 `task: obb`；写出的每行是编号加四个角 |
| AC-10 | 全部完成 | `ruff format --check`、`ruff check`、`pytest`；`git log --oneline d1..d2` | 全部通过；每条提交符合格式，最新提交有标签 `d2` |

## 9. 完成定义

- [ ] AC-1 至 AC-10 全部通过
- [ ] 格式检查、静态检查与测试全部通过（`ruff format --check`、`ruff check`、`pytest`）
- [ ] AGENTS.md 已包含本阶段的全部规则
- [ ] ADR 0013、0014，CHANGELOG、README、架构说明已更新
- [ ] 已打标签 `d2`
