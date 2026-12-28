# D4 数据质检：任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D4 |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 优先级 | P0：坏数据必须在训练之前被拦下 |
| 依赖 | D3（标签 `d3`） |
| 基线标签 | `d4` |
| 设计决策 | ADR 0018、0019 |
| 对应 SRS | FR-QC-01～13；NFR-REL-02、NFR-REL-03、NFR-PERF-03、NFR-PERF-04；IF-PLG-03～05；UC-05 |

## 1. 背景

训练到第 80 轮崩了，因为有一张图是坏的；几个框画到了图片外面，训练框架没报错，学进去的却是错误的东西。
D3 一直假设读进来的数据是干净的，这个假设站不住。质检要做到：坏数据在划分之前被拦下；检查项能插能拔、分得清轻重；
重活不重复做；一项检查出错不连累别的；问题一次报全，并给出建议动作，由清洗统一执行，原始数据永远不动。

还有一种“不该进训练”的东西不是坏数据：数据集标注了几十种物体，这次只想检测其中几类。全部训练，稀有类别会缺席验证集，
被质检拦下；指标是几十类的平均，看不出关心的那几类怎么样。所以要能说清“只检测哪几类”，并管住随之增多的背景图。

## 2. 目标

1. 准备数据集版本时有两道关口：划分之前查样本，导出之后查划分与产物。
2. 改了配置想快速确认时，几秒钟就能跑完轻检查。
3. 数据只新增了一点时，重新完整检查的耗时只有首次的一小部分。
4. 每个问题都有严重程度、位置和建议动作；有未处理的错误时退出码为 1。
5. 标注了几十种物体的数据集，一行配置就能只检测其中几类；不写就检测全部。

## 3. 范围

**包含**：`cache/` 区域与文件哈希缓存；原始指纹使用缓存；只读快照；问题与报告；注册表第三版；
检查项 boxes、classes、labels、readable、duplicates（含跨划分）、coverage、yaml_valid；数据集配置的 `checks`、`clean` 段；
执行器（先轻后重、聚合执行、共享读图）；检查结论缓存；清洗；流程重排；数据集配置的 `detect`、`split.max_background`；
`pitchside data check [--light]`；`pitchside registry list / scaffold / check`。

**不包含**：平台外部插件的加载（SRS IF-PLG-04，训练阶段再做）；图片内容层面的质检（模糊、曝光等）；自动修正标注；
推理时临时只显示几类（那是推理配置的事，模型照样认识全部类别）。

## 4. 用户故事

- 作为算法工程师，我改了配置里的一个类别名，想在几秒钟内知道有没有写错。
- 作为数据标注负责人，数据里混进了几张坏图和几个越界的框，我希望它们在划分之前就被发现，并按我定的规则清洗掉。
- 作为算法工程师，我拿到一份标注了八十多种物体的数据，只想检测其中三种；希望写一行配置就行，也不想看 81×81 的混淆矩阵。
- 作为开发者，我要加一个新的检查项，希望只写一个文件；它自己有缺陷时，不影响其他检查。

## 5. 功能需求

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-1 | 必须 | 区域表登记 `cache/`（生成区，可清理）；文件哈希按“路径、大小、修改时间”缓存在 `cache/` 里，大小和修改时间都没变时不重算 | FR-QC-06、NFR-PERF-04 |
| FR-2 | 必须 | 原始指纹使用文件哈希缓存 | FR-QC-06 |
| FR-3 | 必须 | 检查面对只读快照：样本以生成器逐个产出，样本对象不可修改；快照有指纹，写进报告 | FR-QC-08 |
| FR-4 | 必须 | 每个问题包含严重程度（错误、警告、提示）、检查项、样本、说明、问题代码和建议动作 | FR-QC-10 |
| FR-5 | 必须 | 注册表第三版：注册项可声明附加信息（检查项的代价、关口、问题代码）；按配置挑选并且停用必须写原因；聚合执行（一项出错只影响自己）；逐个模块隔离导入；配置与代码对账 | FR-QC-02、03、09，IF-PLG-03、05 |
| FR-6 | 必须 | 检查项一项一个文件，内置 boxes、classes、labels（轻）、readable、duplicates（重）、coverage、yaml_valid（后置） | FR-QC-02、05 |
| FR-7 | 必须 | 数据集配置新增 `checks`（启用、参数、停用原因）与 `clean`（各建议动作对哪些问题代码执行）段 | FR-QC-03、11 |
| FR-8 | 必须 | 执行器先轻后重；轻检查出现清洗规则处理不了的错误时，不再执行重检查；多个重检查共享一次读图 | FR-QC-04、07 |
| FR-9 | 应当 | 重检查的结论按“检查项、参数、文件哈希”缓存，文件没变时不再重复检查 | NFR-PERF-04 |
| FR-10 | 必须 | 清洗按 `clean` 段执行建议动作，得到新的样本清单；原始数据不变 | FR-QC-11 |
| FR-11 | 必须 | `pitchside data prepare` 的流程为：读取 → 前置质检 → 清洗 → 划分 → 导出 → 后置质检 → 生成版本；有未处理的错误时不生成版本，退出码 1；报告写进运行目录，摘要写进 `dataset.json` | FR-QC-01、UC-05 |
| FR-12 | 必须 | `pitchside data check <名称> [--light]` 执行前置质检并显示报告；`--light` 只执行轻检查 | FR-QC-04 |
| FR-13 | 必须 | `pitchside registry list [表]`、`pitchside registry scaffold <表>`、`pitchside registry check <数据集>` | FR-QC-02、IF-PLG-05 |
| FR-14 | 必须 | 数据集配置可写 `detect`：只检测 `classes` 里的这几类，编号按 `detect` 的顺序；不写时检测全部。空列表、重复、不在 `classes` 里的名字报错。去掉不检测的类别后没有目标的已标注图片记为“无目标”；不在 `classes` 里的类别仍由 classes 检查项报错 | FR-QC-12 |
| FR-15 | 应当 | `split.max_background` 限制 train 里无目标图片的比例，val、test 不受影响，去掉哪些只取决于样本身份；没写上限而 train 里无目标的图片超过一半时告警 | FR-QC-13 |

## 6. 数据接口约定

```yaml
classes: [helmet, head, vest, cone]       # 标注里有哪些类别，pitchside data new 自动统计
detect: [helmet, head]                    # 只检测其中几类，编号按这里的顺序；不写就是 classes 的全部
split:
  max_background: 0.2                     # train 里无目标的图片最多占两成；不写不限制
checks:                                   # 不写时启用全部检查项，参数取默认值
  boxes: {params: {min_size: 2}}
  duplicates: {enabled: false, reason: "演示数据里同一工地的相邻帧本来就很像"}
clean:                                    # 各建议动作对哪些问题代码执行；不写时一律不清洗
  drop_sample: [unreadable, duplicate, unlabeled]
  drop_object: [degenerate, unknown_class]
  clip_box: [out_of_bounds]
```

| 检查项 | 代价 | 关口 | 问题代码（严重程度，建议动作） |
| --- | --- | --- | --- |
| boxes | 轻 | 前置 | out_of_bounds（警告，clip_box）、degenerate（错误，drop_object）、too_small（警告，drop_object） |
| classes | 轻 | 前置 | unknown_class（错误，drop_object） |
| labels | 轻 | 前置 | unlabeled（警告，drop_sample） |
| readable | 重 | 前置 | unreadable（错误，drop_sample） |
| duplicates | 重 | 前置、后置 | duplicate（警告，drop_sample）、cross_split_duplicate（错误） |
| coverage | 轻 | 后置 | missing_class（错误） |
| yaml_valid | 轻 | 后置 | bad_data_yaml（错误） |

## 7. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 性能 | 3 万个样本的轻检查在参考机上 5 秒内完成，不读取图片内容（SRS NFR-PERF-03）；新增 20 张图后重新完整检查，耗时不超过首次的 20%（NFR-PERF-04） |
| 可靠 | 单个检查项有缺陷或导入失败，其余检查结果完整（NFR-REL-03）；数据问题在训练前被拦截（NFR-REL-02） |
| 可扩展 | 新增检查项只新增一个文件 |
| 安全 | 清洗不修改原始数据；删除缓存只会变慢，不会出错 |

## 8. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 植入了问题的演示数据 | `uv run pitchside data check helmet-dirty` | 植入的问题全部被发现，每个问题有严重程度、位置与建议动作；有错误时退出码 1 |
| AC-2 | 同上 | `uv run pitchside data check helmet-dirty --light` | 只执行轻检查，不读取图片内容 |
| AC-3 | 配置了 `clean` 段 | `uv run pitchside data prepare helmet-dirty` | 清洗后生成版本；原始数据的修改时间不变；`dataset.json` 写明质检摘要 |
| AC-4 | 某个检查项人为抛出异常 | 执行检查 | 该项记为“出错”，其余检查结果完整 |
| AC-5 | 停用一个检查项却不写原因 | 执行检查 | 报错并提示必须写原因 |
| AC-6 | 已完整检查过一次 | 再执行一次 | 文件哈希与重检查结论来自缓存，耗时显著下降 |
| AC-7 | 配置里检查项的名字或参数写错 | `uv run pitchside registry check helmet-dirty` | 指出问题并提示相近的写法 |
| AC-8 | 标注了几十种物体的演示数据，配置写 `detect` | `uv run pitchside data prepare site` | 版本里只有要检测的类别，`data.yaml` 的编号按 `detect` 的顺序；名字写错时报错并提示相近的写法 |
| AC-9 | 同上，再写 `split: {max_background: 0.2}` | `uv run pitchside data prepare site` | train 里无目标的图片不超过两成；val、test 与不限制时完全相同 |
| AC-10 | 全部完成 | `ruff format --check`、`ruff check`、`pytest`；`git log --oneline d3..d4` | 全部通过；每条提交符合格式，最新提交有标签 `d4` |

## 9. 完成定义

- [ ] AC-1 至 AC-10 全部通过
- [ ] 格式检查、静态检查与测试全部通过（`ruff format --check`、`ruff check`、`pytest`）
- [ ] AGENTS.md 已包含本阶段的全部规则
- [ ] ADR 0018、0019，CHANGELOG、README、架构说明已更新
- [ ] 已打标签 `d4`
