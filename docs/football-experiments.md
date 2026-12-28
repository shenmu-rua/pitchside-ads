# 本机足球实验目录

G28 与 G62 的只读入口为 `pitchside_ads.football.experiments.FootballExperiments`。它在构造时绑定 `common.paths.get_workspace()`，读取操作前核对工作区。构造、浏览、预检和比较均不启动训练或操作已有进程。

## 调用

```python
from pitchside_ads.football.experiments import FootballExperiments

experiments = FootballExperiments()
listing = experiments.catalog(dataset="football-board-sn", limit=30)
check = experiments.check("football-board-sn", seed=42)
if listing["runs"]:
    curve = experiments.curve(listing["runs"][0]["ref"], limit=150)
```

服务端应先校验回环、同源和本机读取权限，在工作线程调用上述方法。此补丁不含路由或应用生命周期逻辑。接入时按 ADR 0040 仅允许足球入口模块导入 `pitchside_ads.football.experiments`，并在 API 架构清单登记这一模块。禁止从请求接收工作区、磁盘路径、命令、环境变量或透传训练参数。

- `catalog(*, dataset=None, simulated=False, limit=30)` 分开返回可选 `datasets`、已登记 `versions`、四段配方 `recipes`、训练 `runs`、专项 `validations`、`truncated` 和 `limitations`。每类运行展示 1 至 100 条，按运行编号从新到旧。有效版本编号为 12 位小写十六进制，版本列表按编号排列。只有运行时配方指纹与当前配方相同时才补充配方名，配方变更后仍可按旧指纹追溯。
- `curve(ref, *, simulated=False, limit=150)` 接收完整训练运行引用，返回 `run` 和最近 1 至 500 条 `points`。记录含原轮次和存在的规范指标。模拟记录仅在显式选择 `simulated=True` 时可见。空曲线或残缺尾行不补零。训练中最后一行未换行时等到下次读取。训练框架的像素或实例指标不能代替原图掩膜、裁剪图四角点评估。
- `check(recipe, *, seed=None, simulated=False, version=None)` 只核对许可配方、训练器参数、固定任务与类别、数据发布信息、处理指纹及本机预训练文件状态。可显式为 `latest` 配方指定完整版本编号，已固定的配方不得改成其他版本。微调还需要同种子父权重，转既有微调流程。结果含 `ok`、`recipe`、`problems` 和 `limitations`。它未读取权重内容、样本、标签或导出目录，训练前仍要执行既有平台的深度检查及训练器预检。
- `compare(baseline, candidate)` 每组传入 1 至 8 份专项验证的完整运行引用。比较过程按种子自动对齐，拒绝组内重复、缺少对应种子、重复训练引用、不同数据版本、不同划分、不同几何、不同样本数或不同阈值网格。组内须为同一配方及生效配置，忽略种子和父权重引用、摘要的差异。组间推理参数不同时给出提示。错误输入抛出 `ConfigError`，记录不存在、损坏或不可安全展示时直接查询抛出 `RunNotFoundError`。

## 结果解读

训练 `status` 仅代表运行记录最后一次写入的状态。进程异常退出后可能保留 `running`，不能据此决定接管或终止。训练记录显示最后一个完整轮次 `epoch`、该轮 `metrics`、种子、输入尺寸、提交与本地追踪状态。模型卡与运行、数据指纹、任务、类别、预测器或模拟标记冲突时排除该记录。模拟入口只允许 `football-smoke` 和 `football-demo`，无专项验证对比。

仅核对已成功完成且索引声明为 `val` 的 `football-board-sn/mask-eval` 和 `football-logo-ee/obb-eval`。先检查 `run.json` 的划分与校准输入，排除测试记录后才读取验证指标。核对指标文件摘要、模型卡、训练引用、数据及划分指纹、校准来源、指标和可比参数指纹。界面应显示 `limitations`，不显示本地路径、操作人、原始命令、错误、环境、配置、自由字段或分组名单。

| 任务 | 主指标 | 辅指标 |
| --- | --- | --- |
| 原图可见广告栏并集 | `global_iou` | `mean_positive_iou` |
| 标志裁剪图四角点 | `AP50-95` | `AP50` |

`primary` 与 `secondary` 各含基线、候选与配对差值的均值、样本标准差和改善种子数。差值等于候选减基线，数值保持 0 至 1 的比率单位。仅一对数据时标准差为 `None`。逐种子数据和预登记种子缺口分别在 `pairs`、`missing_seeds`。没有回读权重、逐帧预测、原始图像或外部追踪，不能据此声称正式验收、选模、部署性能或统计显著性。需要正式核验时沿用现有选模与实验复核工具。

## 读取限制与回归

只读取预登记名称及固定文件。禁止符号链接、目录联接及硬链接文件。每次请求最多读 48 MiB 结构化记录，单份配置 64 KiB，普通记录 256 KiB，发布信息 512 KiB，验证指标 1 MiB，曲线 2 MiB。每目录扫描最多 4096 项，每个数据集最多 32 个候选版本，每类运行最多尝试 `max(80, 4 * limit)` 个候选。无法核对的记录会被略过。截断或空列表不证明工作区没有其他记录。

专测 `tests/test_football_experiments.py` 合成工作区、配方、模型卡、指标和曲线，覆盖来源隔离、模拟标记、错配、保留测试、只读行为、并发尾行和逐种子比较。应同时运行原有配方、参数覆盖、指标、足球选模和架构测试。
