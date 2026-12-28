# 足球分析的本地模型来源

队列必须固定所用验证记录。栏面模型为必选，标志四角点模型及独立品牌图库可选。省略标志模型时仍可统计栏面可见时间、导出草稿。没有品牌检索结果时应显示未执行或未知，不能把栏面时长计为某品牌曝光。

## 调用顺序

```python
from pitchside_api.football_models import FootballModels

sources = FootballModels()
choices = sources.catalog()
# 传入用户选定的完整 id，不按列表顺序选默认模型。
models = sources.snapshot(board=board_id, logo=logo_id, brand=gallery_id, device="cpu")
# 队列只保存服务端生成的 models。恢复任务时从 job.config 读取。
loaded = sources.load(models)
analysis = run_analysis(
    media_root=media_root,
    video_id=video_id,
    source=source,
    rules=rules,
    board=loaded.board,
    logo=loaded.logo,
    gallery=loaded.brand,
)
loaded.verify()
# 仅在上述复核通过后发布分析结果。
```

| 调用 | 核验范围 |
| --- | --- |
| `catalog()` | 返回 `board`、`logo`、`brand` 三组，按完整编号排列。读取运行记录、模型卡及校准元数据，检查引用、验证划分和摘要。每项标为 `verification=metadata`。此时不读取权重内容、不加载预测器、不查测试指标 |
| `snapshot(*, board, logo=None, brand=None, device="cpu")` | 复核所选权重、预测明细以及归档中已有的掩膜指纹，记录验证参数及本次设备。仅在此处接受设备选择，默认 CPU，也可显式给出一个显卡编号字符串 |
| `load(snapshot)` | 仅在工作线程调用。对本机运行复用 `validation_source` 的训练与数据版本核验，明确指定验证划分。离线包通过 `open_bundle` 完整校验。逐字段比对快照之后才构造 `CalibratedPredictor` |
| `loaded.verify()` | 分析完成、发布之前重新核对所选来源、阈值、预测器参数和可选图库。任何变化抛出 `ConfigError`，作废本次分析，避免把不一致的材料写进报告 |

`board` 和 `logo` 的本机编号为完整的 `数据集/mask-eval/运行号` 或 `数据集/obb-eval/运行号`。不接受别名、前缀、训练编号、路径和请求方提供的阈值。只允许成功的真实验证记录，`part` 必须为 `val`，`thresholds_from` 必须指向验证记录自身。分割核对验证阈值扫描，四角点核对验证选择规则与有效命中。测试集不参与排序、校准或选型。不改写运行、模型卡和生产别名。

快照包含 `id`、`label`、训练及校准引用、类别、几何方式、架构、实际请求参数、原验证参数、阈值及比较符、数据和划分指纹，以及权重、校准结果、模型卡和来源记录的 SHA-256。调用层只把服务端计算的快照写入业务库。调用层须限制模型配置和任务记录的写入权限，避免让客户端直接提交快照。模型参数已校准不代表端到端曝光流程已校准。

## 离线包与独立图库

可用服务端环境变量 `PITCHSIDE_FOOTBALL_MODEL_CONFIG` 或构造参数 `config_path` 指定受信本机 JSON 文件。未设置时，仅列出可用的本机验证记录。以下展示配置结构，摘要占位符需替换为独立核验的 64 位小写十六进制值。相对路径从配置文件所在目录解析。更换配置后重新创建服务对象。

```json
{
  "schema": "football-model-sources-v1",
  "bundles": {
    "board-main": {
      "path": "archives/board",
      "manifest_sha256": "<manifest.json 的 SHA-256>"
    },
    "logo-main": {
      "path": "archives/logo",
      "manifest_sha256": "<manifest.json 的 SHA-256>",
      "choice": "proofs/logo-choice.json",
      "choice_sha256": "<独立选模记录的 SHA-256>"
    }
  },
  "galleries": {
    "sponsors": {
      "gallery": "references/gallery.json",
      "gallery_sha256": "<图库清单的 SHA-256>",
      "weights": "encoders/dinov2-small.bin",
      "batch": 8,
      "excluded_sha256": []
    }
  }
}
```

离线包编号取 `bundle:board-main`、`bundle:logo-main`，按模型任务归类。选模记录与其摘要须一起提供或一起省略。包中清单、校准结果、模型卡和权重必须一致。只应登记来源可信、已在本机独立核验的包。摘要可以发现登记之后的变化，无法证明第三方文件可信。服务端配置文件本身属于信任边界。不要把模型目录和上传目录混用。

图库编号为 `gallery:sponsors`，须同时选中标志模型。没有配置图库时 `brand.status=not_configured`，已有图库但未选时为 `not_selected`。两种情况均返回 `loaded.brand=None`，不构造 DINO 编码器。仅显式选中后才读取所选权重内容，加载时使用项目内置的固定版本与摘要，再核对参考图、独立来源和排除清单。图库须符合 `football-brand-gallery-v1`，只可使用官方、授权或自制独立参考图。

可在图库配置中同时给出 `threshold` 和 `margin`，分别为余弦相似度阈值与分差门槛。省略时插件保留未知结果。显式设置这两个数仍不足以证明经过独立品牌校准，快照中保留 `calibrated=false`。品牌识别未执行、目标品牌无有效证据或自动分析不完整时不能据此判定履约达标。

## 隔离验证

`apps/api/tests/test_football_models.py` 使用已有的 4×2 和 6×6 合成工作区夹具，覆盖单栏面、双模型、受信离线包、显式图库、权重或摘要变化、非验证划分、重复配置键和目录轻量扫描。品牌编码器使用替身，不需要下载、不涉及正式权重或显卡。
