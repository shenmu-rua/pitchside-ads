# D5 训练与模型归档：任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D5 |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 优先级 | P0：每个模型都说得清来历、都找得到 |
| 依赖 | D4（标签 `d4`） |
| 基线标签 | `d5` |
| 设计决策 | ADR 0020～0023 |
| 对应 SRS | FR-TRAIN-01～09；FR-MODEL-01～05；UC-06；IF-PLG-03；NFR-REPRO-01 |

## 1. 背景

训练参数一半在命令行、一半在 YAML 里，跑完说不清最终生效的是哪个值；训练跑了两个小时才报“找不到预训练权重”；
训练流程里直接写着 `from ultralytics import YOLO`，没装它的电脑连测试都跑不起来；
预训练权重和自己训的 `best.pt` 堆在一起，`best.pt` 被改名复制到别处，两个月后谁也说不清它是哪次训练的。

## 2. 目标

1. 训练只通过配方和 `pitchside train` 进行；平台只校验自己负责的配置段，训练框架的参数原样交给框架。
2. 每次训练记下实际生效的完整配置、谁改了什么、用了哪个数据集版本；可以按原样复现。
3. 训练开始前一次列出全部可以发现的问题。
4. 每个模型都有一份小小的模型说明，列出全部模型不需要加载权重。

## 3. 范围

**包含**：`models/pretrained/`（受保护）与 `mlflow/`（生成区）两个区域；运行记录的覆盖项与 MLflow 编号；训练配方；
三层参数合并与覆盖记录；训练器约定与注册表（`demo`、`ultralytics`）；每轮指标 `metrics.csv`；训练流程与预检；
`pitchside train check / run / rerun / ui`；模型说明 `model.json`；`pitchside model list / show / alias`；本地 MLflow 记录。

**不包含**：评估（D6，训练框架自带的验证结果只作参考）；模型导出（D7）与推理（D8）；训练集的类别不均衡处理（SRS FR-TRAIN-10，本期不做）；分布式训练。

## 4. 用户故事

- 作为算法工程师，我用一条命令训练，临时把轮数改成 3 跑通流程，事后能看到“轮数被命令行从 100 改成了 3”。
- 作为算法工程师，我在没有显卡、没装训练框架的电脑上，也能用 demo 训练器走通训练、归档、列出模型的全部流程。
- 作为项目负责人，我想一眼看到所有模型和它们的指标，并能从任何一个模型追溯到它的数据、配置和日志。

## 5. 功能需求

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-1 | 必须 | 区域表登记 `models/pretrained/`（受保护，永不清理）与 `mlflow/`（生成区）；配方放在 `configs/train/<名称>.yaml` | FR-MODEL-01、FR-TRAIN-01 |
| FR-2 | 必须 | `run.json` 新增 `overrides`（覆盖项）与 `mlflow_run`（MLflow 编号） | FR-TRAIN-03、08 |
| FR-3 | 必须 | 配方分 dataset、trainer、framework、tracking 四段；平台校验 dataset、trainer、tracking，framework 原样交给训练器 | FR-TRAIN-02 |
| FR-4 | 必须 | 数据集写成“名称@版本编号”，或“名称”“名称@latest”表示最新版本；运行时锁定成完整的版本编号 | FR-TRAIN-04、09 |
| FR-5 | 必须 | 参数三层合并：框架默认值 → 配方 → `--set 键=值`；配方和 `--set` 改动的每一项都记为覆盖项（键、原值、新值、来源） | FR-TRAIN-03 |
| FR-6 | 必须 | 训练器约定只有 `defaults()`、`preflight()`、`train()`；训练器用注册表登记，可选依赖用 `requires` 声明，缺失时只有它不可用并提示安装方式 | FR-TRAIN-05、IF-PLG-03 |
| FR-7 | 必须 | 每轮一行写入 `metrics.csv`（带 BOM）：box_loss、cls_loss、dfl_loss、precision、recall、mAP50、mAP50-95、lr、seconds | FR-TRAIN-07 |
| FR-8 | 必须 | demo 训练器不训练，几秒内产出与真实训练同结构的产物，不依赖任何训练框架 | FR-TRAIN-05 |
| FR-9 | 必须 | 训练前预检：数据集版本存在且核对通过、配方合法、训练器可用、训练器自己的检查（权重、框架参数），全部问题一次列出；`pitchside train check` 只预检 | FR-TRAIN-06 |
| FR-10 | 必须 | 运行目录保存实际生效的完整配置 `config.yaml`；`run.json` 的输入记录数据集版本、数据集指纹、生成数据的运行、配方指纹 | FR-TRAIN-04 |
| FR-11 | 必须 | 训练读取数据集版本只通过 `data.core`，由架构测试检查；训练使用导出目录的硬链接副本，训练框架写的任何东西都不进数据集版本 | 2.5 约束 |
| FR-12 | 必须 | ultralytics 训练器：框架默认值取自 Ultralytics；预检核对预训练权重与框架参数（参数名写错提示相近的名字） | FR-TRAIN-05、06 |
| FR-13 | 必须 | 成功的训练写模型说明 `model.json`：引用、显示名、别名、架构、任务、类别表、输入尺寸、数据集版本与指纹、指标摘要、权重路径与 md5、MLflow 编号 | FR-MODEL-02、03 |
| FR-14 | 必须 | `pitchside model list` 只读模型说明，支持按数据集筛选、按指标排序；`pitchside model show` 核对权重 md5；`pitchside model alias` 设置别名；按引用、别名、显示名都能找到模型 | FR-MODEL-04、05 |
| FR-15 | 应当 | 本地 MLflow 存储在 `mlflow/`；平台运行与 MLflow 互相记录对方的编号；MLflow 不可用或出错只告警，训练照常完成；`pitchside train ui` 打开本地界面 | FR-TRAIN-08 |
| FR-16 | 必须 | `pitchside train rerun <运行>` 读取原运行实际生效的配置，数据集锁定到原来的版本编号 | FR-TRAIN-09 |

## 6. 接口约定

```yaml
# configs/train/helmet-yolo11n.yaml
dataset: helmet@latest                 # 名称@版本编号；latest 表示最新版本，运行时锁定
trainer:
  name: ultralytics                    # 训练器注册表里的名字
  params: {model: yolo11n.pt}          # 训练器的参数，按函数签名校验
framework:                             # 原样交给训练框架，平台不校验也不重复声明
  epochs: 100
  imgsz: 640
tracking: {mlflow: true, experiment: helmet}
```

训练运行目录 `runs/<数据集>/train/<编号>/`：`run.json`、`config.yaml`（实际生效的完整配置）、`run.log`、`metrics.csv`、
`data/`（导出目录的硬链接副本）、`framework/`（训练框架的原始产物，含 `weights/best.pt`）、`model.json`（成功后写入）。

## 7. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 可复现 | `pitchside train rerun` 的输入（数据集版本与指纹、配方中的设置）与原运行一致（SRS NFR-REPRO-01） |
| 性能 | 50 个模型的 `pitchside model list` 1 秒内返回（只读模型说明，SRS FR-MODEL-05） |
| 可移植 | 没装 ultralytics、没有显卡时，测试全部通过，demo 训练器走通全流程 |
| 可靠 | MLflow 出错不影响训练；数据集版本在训练前后核对一致 |
| 安全 | 预训练权重区域受保护；训练不修改数据集版本 |

## 8. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | demo 配方 | `uv run pitchside train run helmet-demo --set framework.epochs=3` | 训练成功；`run.json` 的覆盖项含 framework.epochs；有 `config.yaml`、`metrics.csv`、`model.json` |
| AC-2 | 配方写错框架参数名、权重不存在 | `uv run pitchside train check helmet-yolo11n` | 两个问题一次列出，各有提示，退出码 1，不留运行记录 |
| AC-3 | 没装 ultralytics | `uv run pitchside registry list trainers` | ultralytics 显示为不可用，提示 `uv sync --extra train` |
| AC-4 | 已有两次训练 | `uv run pitchside model list --sort mAP50` | 不加载权重，按指标列出 |
| AC-5 | 替换一个模型的权重文件 | `uv run pitchside model show <引用>` | 报告 md5 不一致，退出码 1 |
| AC-6 | 已有一次训练 | `uv run pitchside train rerun <引用>` | 新运行的数据集版本、配置与原运行一致 |
| AC-7 | 训练之后 | `uv run pitchside data verify <数据集> --deep` | 数据集版本核对通过（训练没有往里写任何东西） |
| AC-8 | 全部完成 | `ruff format --check`、`ruff check`、`pytest`；`git log --oneline d4..d5` | 全部通过；每条提交符合格式，最新提交有标签 `d5` |

## 9. 完成定义

- [ ] AC-1 至 AC-8 全部通过
- [ ] 格式检查、静态检查与测试全部通过（`ruff format --check`、`ruff check`、`pytest`）
- [ ] AGENTS.md 已包含本阶段的全部规则
- [ ] ADR 0020～0023，CHANGELOG、README、架构说明已更新
- [ ] 已打标签 `d5`
