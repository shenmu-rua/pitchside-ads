# 预标、主动选图和人工复核

## 验收边界

对照组按固定种子等概率抽取同样多的图片。主动组优先取检测分数接近 0.5 的图片。单张图取所有候选中的最大不确定度 `1 - |2s - 1|`，没有预测时分数为零。预先打乱打破同分，输出两组、重叠数、分值和固定预算。两组允许重叠，须分别训练，不能合并后声称主动选择有效。分数是排序启发式，不能当成校准后的概率。

人工提交前一律没有真值。按图片对比预标和最终人工结果，报告改动比例、新增、移除、原样保留的目标数。改变一个框计移除一次、新增一次。完全未改的预标数可作为少画了多少个框的代理量，不等于节约工时。漏标疑点按高分框和现有同类人工框的水平外接框 IoU 判断。疑点只送复核，只有新的人工标注确认后才统计找回。合成样例只检查算法及文件，不报告真实模型增益。

## 使用方法

先用[回流工具](football-feedback.md)创建授权待标池。固定独立保存的 pool_sha256，每次写入新目录。以下示例使用 PowerShell。

```powershell
uv run --no-sync python -m pitchside_ads.cli.football_round propose pool --pool-sha256 $poolSha --budget 60 --seed 42 --target round01
uv run --no-sync python -m pitchside_ads.cli.football_round review pool round01 --plan-sha256 $planSha --arm active --submitted reviewed.json --target reviewed01
uv run --no-sync python -m pitchside_ads.cli.football_round review pool round01 --plan-sha256 $planSha --arm active --baseline reviewed.json --submitted corrected.json --target corrected01
```

1. 默认复用原分析器在获准帧上的标志四角，只提议统一类别 logo，不把图库猜测当人工类别。也可给 propose 增加 `--model <归档模型名>`，使用本地 detect 预测器的绝对像素水平框。拒绝模拟模型及归档目录外的权重，按归档核对权重并记录 SHA-256，模型必须支持 CPU 和 conf，预筛为 0.05。标志检测原分数与模型引用需连同上游记录备查。
2. 将 `active/tasks.json` 或 `random/tasks.json` 导入本地 Label Studio。仅对当前组启用本地图片服务，文档根目录设为同级 `images` 目录，使用任务里随附的 `/data/local-files/?d=` 本地相对路径，不要把原盘根目录暴露给标注服务。图像对象名为 image，矩形标签为 box，四角标签为 quad。保持 data 中相对图片身份、签发批次、分组和图片摘要，导出原始 JSON，保留人工提交编号、人员编号、含时区的日期和 result。空提交明确表示无目标，没有提交或取消不能视为无目标。两组分别复核。只有整组都提交后才打包，组内多个有效结果需按平台规则有唯一 ground_truth。
3. 以独立保存的 plan_sha256、原池和单独的提交文件运行 review。可用 --score 和 --iou 调整疑点阈值，默认 0.80 和 0.50。第一次查看 review.json 中高分而无同类匹配的疑点，再以旧提交为 --baseline，提交新一轮人工标注。找回数按新增人工目标和原疑点一对一配对，不以同一位置的重复预测重复计数。重叠异类另列，不能当成已证实漏标。
4. 未经更改的签发图片须留存到复核结束。输出 `source/images/train` 与清理后的 `source/annotations.json` 可交给 label_studio 读取器，另有 review.json 保存登记、模型、人工裁决和修改记录。历史分区 train 已写入样本身份。此目录只含获批训练图片，不能单独重分成训练、验证和测试。用 [football_merge](football-merge.md) 将目录名与 review.json 内比赛表逐项对应到已有训练比赛，保持验证与测试集锁定，核验新版本后再按项目规则显式训练。

## 验证增益

两臂从相同基线、模型、训练配方和种子出发，在同一份独立验证比赛上报告主指标的变化和两组增量之差。漏标修正另作相同配方的前后对照。误报回流比较同类别、同阈值和同验证集的误报数与每千帧误报数，并保留分母、版本和运行记录。没有这些记录时不得推断精度、召回或误报改善。正式保留测试集不能参与筛选和调参。


## 复算登记的对照实验

`uv run --no-sync python -m pitchside_ads.cli.football_round compare round01 counts.json --plan-sha256 $planSha --target comparison01`

命令只复算独立实验登记的汇总计数。它不访问真实帧、模型或训练目录，不会证明登记来自真实运行。在引用结果之前，须另行核验归档运行、指标文件摘要、训练来源和验证清单。原表归档留存，输出 `comparison.json` 记录原表摘要、输入、各组统计及变化量，`independently_verified` 固定为 false。

`counts.json` 根对象须有 `schema` 等于 `football-validation-counts-v1`、`plan_sha256` 为本轮已固定的摘要、`kind` 和 `records`。每种实验单独制表。

| kind | records 内的组名 | 本轮各组标注图片预算 |
|---|---|---|
| selection | base、active、random | 0、计划预算、计划预算。两组选图完全相同则拒绝对照 |
| correction | base、corrected | 同一批图片修正前与修正后，均为计划预算 |
| feedback | base、feedback | 0、计划预算 |

每组填写以下字段，必须来自同一项验证实验的归档。指标文件里没有训练配方等字段时从训练记录补录。

| 字段 | 含义 |
|---|---|
| training_run、evaluation_run、training_version | 训练运行、验证运行、训练数据版本。各组独立 |
| metrics_sha256 | 对应原始验证指标文件的 SHA-256，各组独立 |
| validation_sha256 | 同一份固定验证清单的 SHA-256，清单应包括比赛、帧身份、图像摘要、类别及真值 |
| base_train_sha256、recipe_sha256 | 各组共同起点的训练清单摘要与相同训练配方摘要。配方含初始权重、架构、增广、训练参数和计数协议 |
| seed、budget | 训练种子和本轮图片预算，均为整数 |
| part、simulated | 只接受字符串 val 和布尔 false |
| class、geometry | 计划类别表中的单一类别，水平框用 box，四角用 quad |
| threshold、iou | 统一的分数阈值和匹配 IoU 阈值 |
| images、tp、fp、fn | 验证图片数、真阳性、误报、漏检，均为整数。图片数须为正，各组真值总数 tp + fn 一致 |

各组 F1 以 `2tp / (2tp + fp + fn)` 计算，无真值目标时留空。`f1_change` 是后者减基线，命令行换算成百分点。误报减少量方向相反，负数表示误报增加，并同时报告每千帧减少量。`active_vs_random` 用随机组作基线。合成计数和人为填入的示例不能用于宣称真实改善。
