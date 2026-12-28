# 独立文字图库扩充

基线为[首轮文字图库](football-brand-run.md)的 15 个品牌、30 张本机排版图。本次只检查能否扩大检索候选范围，并保留旧参考图的原始摘要。扩充版增加 10 个品牌，每种配色增加一个低分辨率窄版。验收要求为 25 个品牌、100 个唯一文件摘要、所有图可解码、原有 30 个摘要保留，且不配置自动确认阈值。重复图、损坏权重或目标目录已存在时拒绝发布。

品牌名和配色均由脚本给定，使用本机字体排版。没有读取比赛、数据集或查询图。新增品牌只供演示，没有核实任何赞助关系。变体不构成独立验证样本。图库变动会改变最近邻和分差，不能沿用其他图库的校准结论。

## 本机复现

在已准备 DINOv2 Small 权重的工作区，选用不存在的输出目录执行以下命令。

```powershell
uv run --no-sync python scripts/build_demo_gallery.py cache/brand-next/gallery --expanded
```

省略 `--expanded` 保留原版行为。字体默认 Arial Bold，可用 `--font` 指定本机 TrueType 文件。窄版将高度缩到 16 像素，宽度按同比例缩放后再乘 0.7，采用 Lanczos 重采样。每个品牌保留浅底和深底各两张。额外的开发实验可通过 Python 的 `build(..., additional=...)` 传入独立品牌名和配色，另存新目录。该参数未用于本次扩充版。

本机从 `6f256c9` 基础版本加本轮脚本生成 `cache/brand-next/gallery/config.json`，相对路径指向同目录的 `gallery.json`。脚本校验全部参考图并逐张解码。通过 `FootballModels` 回读 `gallery:sponsors`，核对到 25 个品牌、100 张不同参考图，和前版有 30 个相同图像摘要。清单 SHA-256 为 `9eabc3d933ef94d8d3eb06437739d93690727a49bd3b484e1877ca87127b5a76`。权重摘要为 `1051e25b2ed69ddad24f3c41e7b6eed6e7f7d012103ea227e47eb82e87dc2050`。

配置仅包含图库，接入模型时需依照[本机联调说明](football-brand-run.md)合并受信模型配置并核对路径。回读的阈值与分差均为空，`calibrated=false`。这里只验收文件和配置，尚无品牌召回率、库外误认率改善证据。

## 固定查询图对照

目标是区分品牌数量和窄版模板对近邻排序的影响。复用[首轮两段录像](football-brand-run.md)的 R03 任务及四角点，逐帧解码原片，核对帧号和实测毫秒。对无拒绝原因的 31 个候选以原始 RGB 和 `board_logos._rectify` 裁正，按相同顺序送入 `brand-dino`。固定 RTX 4060 Laptop GPU、DINOv2 Small、256 像素输入、批量 8，不重跑定位，不修改任何分数线。基线重新检索的 31 个首选全部与存档一致。

| 构建选项 | 品牌数 | 参考图 | 首选与旧版一致 | 首选与已复核 Crypto.com 一致 | 首选与已复核 Hisense 一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 15 | 30 | 31/31 | 22/26 | 2/2 |
| `--extra-brands` | 25 | 50 | 30/31 | 22/26 | 2/2 |
| `--narrow` | 15 | 60 | 5/31 | 1/26 | 0/2 |
| `--expanded` | 25 | 100 | 3/31 | 1/26 | 0/2 |

本机逐候选结果保存在 `cache/brand-next/comparison.json`，两个单因素配置分别位于 `cache/brand-next/extra/gallery` 和 `cache/brand-next/narrow/gallery`。3 个未定品牌不参与后两列。窗口内 10 个候选加入窄版后，8 个首选变成 QatarEnergy，2 个变成 Wanda。部分候选来自同帧或相邻帧，且视觉复核已看过候选，不能作为独立品牌准确率。仅用于诊断，不据此选模、校准或改动业务配置。默认继续使用原版，窄版仅用于实验。另见[验证集校准](football-brand-calibration.md)。
