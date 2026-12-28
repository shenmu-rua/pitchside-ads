# 广告栏品牌参考图检索预登记

后续进度见[文字模板与真实短片联调](football-brand-run.md)。新增的 `edge_review` 状态由分析流程在检索后设置。它保留近邻证据，禁止自动确认切片边缘候选。

2026-12-26，方案 `dino-s14-l12-area-v1`。本页登记待验证的实现和实验口径。尚未获得授权参考图库、比赛级验证结果或测试集结论。

## 首次启用

输入按顺序排列的 PIL RGB 裁正图。每张图对应一个待判定的标志区域。多标志广告栏须先拆分区域，整块广告栏直接输入时只返回一个候选。上游负责足球场边广告栏定位和区域裁正，下游负责时间轴、去重和报告。

把独立来源的图片放在工作区 `models/brands/`，在同目录创建 UTF-8 的 `gallery.json`。以下编号和摘要为示意，须用授权记录编号和每个原文件的实际 SHA-256 替换。

```json
{
  "schema": "football-brand-gallery-v1",
  "references": [
    {"brand_id":"acme","image":"acme/dark.png","sha256":"<原图一的64位小写十六进制摘要>","source":"licensed","origin":"asset-007","split":"reference"},
    {"brand_id":"acme","image":"acme/light.png","sha256":"<原图二的摘要>","source":"licensed","origin":"asset-008","split":"reference"},
    {"brand_id":"nova","image":"nova/wordmark.png","sha256":"<原图三的摘要>","source":"original","origin":"art-009","split":"reference"}
  ]
}
```

`brand_id` 是稳定标识，同一品牌多变体共用一个标识。标识仅有大小写或全半角差异时拒绝建库。请用字母、数字、下划线、点和短横线，第一个字符用字母或数字。来源 `source` 限官方素材 `official`、授权素材 `licensed`、自制素材 `original`。每项都要提供相同字符规范的可追溯 `origin` 编号和 `split="reference"`。图像路径相对清单目录，使用正斜杠。只接收单帧 PNG、JPEG、WebP、BMP、TIFF。透明部分合成到灰色背景，按 EXIF 纠正朝向。

```python
from pitchside_ads.common import paths
from pitchside_ads.football.registry import STAGES

factory = STAGES.get("brand-dino")
stage = factory(gallery=str(paths.get_workspace() / "models/brands/gallery.json"))
rows = [hit.to_dict() for hit in stage.match(crops)]
evidence = stage.evidence()
```

`stage(crops)` 与 `stage.match(crops)` 相同。首次省略两个阈值可采集候选分数。验证集完成校准后，重建时同时传入 `threshold` 和 `margin`。默认 `weights=""` 使用工作区 `models/pretrained/dinov2-small.bin`，也可指定本地文件。插件不下载模型。相对配置路径从当前工作目录解析。设备默认 `device="cpu"`，也接受 `"0"`、`"cuda:0"` 等显式编号，指定的 GPU 不可用时报错。默认 `batch=8`，参考图和查询图均分批编码，实例按任务复用。

清单所在目录应由操作者控制。显式拒绝网络地址、UNC 路径、目录回退、符号链接、目录联接、重复素材、已标明训练或评估用途的参考图、来源不全和文件摘要不符。配置时可传独立保管的清单原始字节摘要 `gallery_sha256`，锁定来源及全部字段，还可传 `excluded_sha256` 元组，排除已登记的测试及其他禁用素材。用于正式报告前须核实授权记录和比赛归属，提供冻结的清单摘要与排除表。字段校验无法证明实际授权，也无法独立识别伪造来源或重新编码的截图。

## 固定的求分与拒识规则

1. 参考图与查询图等比缩放到 256×256 画布，居中，以 RGB (114,114,114) 补边。沿用项目冻结的 DINOv2 ViT-S/14、发布摘要校验及预处理，步幅 16，内部实际输入 224×224。取第 12 层的 16×16 特征网格，按各格与有效图像矩形的重叠面积加权平均。细长图至少保留一个像素。向量 L2 归一化，零范数或非有限值终止处理。
2. 每个品牌取全部变体中的最大余弦。品牌内相同分数按原图摘要升序决定证据。跨品牌按分数降序、标识升序排列。只在不同品牌间计算分差。相似度和 `threshold` 范围为 [-1,1]，分差和 `margin` 范围为 [0,2]。分数不代表概率。
3. 每个输入返回 `brand_id`、`score`、`margin`、`best_id`、`second_id`、`second_score`、`reason`、`reference_sha256`。缺失值为 JSON null。仅 `matched` 填写 `brand_id`。未知保留可用的候选和证据，不延用前一帧，不计入品牌确认曝光。下表自上而下判定。

| reason | 条件 |
| --- | --- |
| no_gallery | 未配置图库或清单为空，全部候选和分数缺失，不加载模型 |
| single_brand | 只有一个品牌，缺失次名和分差 |
| uncalibrated | 两个阈值均未提供 |
| low_score | 最高分小于相似度阈值 |
| tie | 不同品牌最高分相等，即使分差阈值为零也拒识 |
| low_margin | 前两名分差小于分差阈值 |
| matched | 至少两个品牌，最高分和正分差分别达到对应阈值 |

清单损坏、文件缺失、模型异常和配置错误显式报错。任务归档保存 `evidence()` 返回的清单摘要、模型摘要和修订、特征版本、品牌及参考图数量、设备、批大小和阈值，并关联本次验证集版本及阈值选择记录。

## 实验与验收计划

- 工程检查使用离线合成 RGB 图、可控向量及临时随机权重，检查注册发现、无库、未知、极端宽高比、同品牌多变体、平局、阈值边界、批次顺序、损坏和泄漏拒绝。工程检查不产生识别率结论。
- 真实实验按整场比赛隔离，不同播出版本、集锦、相邻帧、裁剪和增强图共同分组。测试截图不能进入参考图库、阈值选择或调试。独立授权图库先冻结，分别按人工区域和模型区域评测。显式标注库外品牌，遮挡、切换及多品牌场景单列。
- 仅在验证集选择阈值。预先约定可接受的库外误认率上限，在满足上限的候选中选品牌宏平均 F1 最高者，平分依次选库外误认率更低、分差阈值更高、相似度阈值更高者。缺少库外样本、可用组合或目标上限时保持未校准。记录搜索范围、分组、图库、检测器和模型版本。变更图库或预处理后重新校准。
- 冻结方案后在留出比赛上报告各品牌精确率、召回率和库外误认率（库外图被接受数除以库外图总数），同时给出计数和无法计算项。单独核算模型漏检。未经标注验证的连续视频输出仅作候选复核，不能据此宣称计时准确率。
