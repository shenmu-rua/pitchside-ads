# 标志定位验证对照与论文用图

## 范围与验收

栏面掩膜已有 `plot_board_validation.py`。这里补充单类标志四角定位，回答三种子 AP 的差异有多大、哪些比赛或目标分组容易丢失、各自验证阈值下哪些原因导致误报与漏检。只读取明确指定并经 [现有核验入口](../scripts/verify_football_eval.py) 逐图复算的验证运行。原始广告标志来自人工裁剪，不能推断整帧自动定位、品牌识别、曝光和估值表现。

- 各组须使用相同的验证图片、真值及顺序、尺寸、数据和划分指纹、评估参数、设备与四角几何。逐组核对训练配方和去除种子后的配置摘要。模型、权重和评估归档不允许重复。每组完整覆盖预登记种子 42、137 和 2026。允许输入单个基线组。
- 单类 AP50 与 AP50–95 必须与原报告一致。平台按分数稳定降序，计算 101 个召回点的右侧最大精确率。导出的 PR 图和表保留同一口径，图线为三个种子在每个点的平均值，未达到的召回区间为零。各组自身的阈值只用于匹配计数。相同分数一起保留。
- 每个种子独立按验证 F1 选择分数阈值，IoU ≥ 0.50 做一对一匹配。按[现有错误诊断规则](logo-errors.md)给出目标短边、长边、角度和逐场分组。尺寸及角度按真值分组，不能将无对应真值的误报归给这些组。各维度分母不同，不能相加。没有真值的组不参与最低召回统计。
- 每项均值使用三次单独结果，样本标准差分母为 2。对照按相同训练种子作差。场次与种子共享同一批验证图，不能把它们堆成独立样本。最弱组只做描述，读数须同时检查支持数。三次配对差不能单独证明改进有效。阈值不同的组不能解释为同阈值的误报改善。
- 对应指南 G30、G31 和 G35。G31 的弱场景归因可用于提出改动，后续仍需实际训练并按预登记方案复验。脚本不训练、不选择胜者、不改阈值、不触发正式测试。缺少同机测速时不补写速度。合成固定真值只用于核对算法与文件，不能写作实测结果。

## 使用

给出同一组里任意顺序的三个真实验证运行完整引用，格式为 `football-logo-ee/obb-eval/运行编号`。组名使用 1 至 24 位英文字母、数字、下划线或连字符，须以字母开头。下例变量均应由当前实验的验证清单提供。

```powershell
uv run --no-sync python scripts/plot_logo_validation.py --baseline default --group default $d42 $d137 $d2026 --group strip $s42 $s137 $s2026 --target paper/validation-01
```

验证摘要不一致、混用训练来源、误给其他分区、缺少种子或目标目录已存在时，停止且不留下半份结果。核验依赖本地归档、CPU 版几何运算和原发布数据，可按项目说明安装对应依赖。原始图、权重、预测明细均不复制到报告。

## 导出内容

| 文件 | 用途 |
| --- | --- |
| `comparison.svg`、`summary.csv` | 各训练组的指标均值、样本标准差和相对基线的配对差。图中差值列对应 AP50–95。 |
| `confusion.svg`、`seeds.csv` | 各种子在自身阈值下的 TP、FP、FN 和对应模型。表中的 `recovered` 和 `lost` 按同种子、同图、同一真值与基线比较。目标检测没有固定背景真负样本总数。 |
| `pr50.svg`、`pr50.csv` | IoU ≥ 0.50 的 101 点精确率包络。基线细线保留三条种子曲线，其他面板用虚线叠加基线均值。 |
| `scenes.svg`、`scenes.csv` | 分场与目标分组的真值数、召回和漏检。只有比赛分组提供误报和完整 AP。 |
| `errors.svg`、`errors.csv` | 四类漏检、三类误报的全体验证均值与分组归因。漏检按真值计，误报按预测计，同一次定位偏差可能同时计入两类。 |
| `report.json` | 全量图表数据、训练与评估来源、归档摘要、共同漏检数、各维度最低召回组及其并列组。 |
| `manifest.json` | 以上 11 个文件的 SHA-256 清单。另行保存命令行输出的清单摘要。 |

CSV 和 JSON 中的 AP、精确率、召回率、F1 和阈值均在 0 到 1 之间，其差值保留原量纲。SVG 中的比例以百分数表示，比例差以百分点表示。计数的单位为个。某指标的任一种子分母为零时，三次均值与标准差留空，JSON 用 `null`、图中用 `—` 表示。

核对时先将以下命令输出的清单摘要与导出时单独保存的摘要比对，随后检查每个文件。清单用于发现文件修改，不能替代对原始归档的重新验证。

```powershell
$folder = 'paper/validation-01'
$manifest = Join-Path $folder 'manifest.json'
(Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash.ToLowerInvariant()
$items = (Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json).sha256
foreach ($entry in $items.PSObject.Properties) {
    $path = Join-Path $folder $entry.Name
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $entry.Value) {
        throw "文件摘要不符 $path"
    }
}
```

## 离线复核

```powershell
uv run --no-sync python -m pytest -q tests/eval/test_logo_validation_report.py
```

安装 OpenCV 后，测试用固定的两场、四图、七个四角目标，在临时目录构造记录，检查同分排序、种子配对、无真值分组、逐图核验、篡改拒绝及导出文件。模型来源和数据来源由测试替换，不加载真实权重。这些数字只说明测试覆盖范围。
