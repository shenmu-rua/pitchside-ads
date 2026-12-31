# 架构决策记录（ADR）

ADR 记录项目里重要且不容易推翻的设计决定：当时面临什么问题、考虑过哪些方案、最后选了什么、要承担什么后果。
代码说明“现在是什么样”，ADR 说明“为什么是这样”。

## 约定

- 文件名：`四位编号-英文短名.md`。编号只增不减，不复用。
- 状态：提议、已采纳、已废弃、已被 NNNN 取代。决定变了不删旧记录，而是写一条新记录取代它。
- 篇幅：一页以内，四段：背景、决定、备选方案、后果。

## 目录

| 编号 | 标题 |
| --- | --- |
| [0001](0001-use-uv.md) | 用 uv 管理 Python 版本、虚拟环境和依赖 |
| [0002](0002-src-layout.md) | 采用 src 布局，核心包使用 pitchside_ads |
| [0003](0003-cli-click.md) | 命令行框架选用 click，只保留一个命令入口 pitchside |
| [0004](0004-errors-and-exit-codes.md) | 区分用户能处理的错误与程序缺陷，统一退出码 |
| [0005](0005-workspace-marker.md) | 用标记文件识别工作区，PITCHSIDE_HOME 优先，否则从代码位置向上查找 |
| [0006](0006-dependency-direction.md) | 依赖只能向下，由测试自动检查 |
| [0007](0007-naming-and-run-id.md) | 名称只用小写安全字符，运行编号采用“时间 + 随机码” |
| [0008](0008-file-io.md) | 落盘统一原子写入；YAML 按 1.2 规则严格读取；程序不改写人写的配置 |
| [0009](0009-logging.md) | 日志只在入口配置；终端走标准错误，文件记录完整信息 |
| [0010](0010-run-directory.md) | 一次运行一个目录，run.json 是运行的唯一身份记录 |
| [0011](0011-performance-recording.md) | 计时只测实际执行，名称运行时确定，记录随运行保存并自动汇总 |
| [0012](0012-reset-and-trash.md) | 清理只按白名单动生成区，默认 dry-run，默认移入回收区 |
| [0013](0013-unified-representation.md) | 统一表示作为格式之间的中间层；数据怎么摆都能读；数据模块按职责分子包 |
| [0014](0014-registry.md) | 可扩展点用注册表（名字 → 实现），通用实现放在基础层 |
| [0015](0015-stable-split.md) | 划分以稳定为先，方法可插拔，测试集可冻结 |
| [0016](0016-fingerprints-and-versions.md) | 分层指纹带方案版本；数据集版本按处理指纹命名并自动复用，版本代码属于 data.core |
| [0017](0017-data-yaml-and-pipeline.md) | data.yaml 只由程序生成；数据处理的串联放在 pipeline，功能子包互不依赖 |
| [0018](0018-validation-gates.md) | 质检独立成子包；检查项可插拔，分轻重、分关口，聚合执行，停用须写原因 |
| [0019](0019-snapshot-and-caches.md) | 质检面对只读快照，用生成器遍历；文件哈希与检查结论缓存 |
| [0020](0020-train-recipe.md) | 训练配方：三层参数，不重复声明训练框架的参数，覆盖逐条记录 |
| [0021](0021-trainers-and-preflight.md) | 训练器插件与训练前预检 |
| [0022](0022-local-mlflow.md) | 本地 MLflow：存储在工作区，只记录，不作事实来源 |
| [0023](0023-model-is-a-run.md) | 模型就是一次成功的训练运行，模型说明 model.json 记录身份与摘要 |
| [0024](0024-coco-metrics.md) | 指标由平台按 COCO 定义计算，pycocotools 与训练框架作为对照 |
| [0025](0025-eval-gate-and-comparable.md) | 评估的关口、可比较指纹与来源追溯 |
| [0026](0026-predictors-and-error-analysis.md) | 预测器放在模型归档模块；错误分析的分类，推理阈值写进模型说明 |
| [0027](0027-model-export.md) | 模型导出：结果放在训练运行里，先核对再使用，引擎与运行环境绑定 |
| [0028](0028-onnx-backend-without-torch.md) | ONNX 后端自己做前处理与后处理，部署不需要 PyTorch |
| [0029](0029-frame-sources-and-outputs.md) | 帧源统一交付帧对象，来源与输出可插拔，预测与绘制分离 |
| [0030](0030-inference-pipeline.md) | 推理流水线：有界队列，实时丢旧帧、离线不丢，错误必须传出来 |
| [0031](0031-apps-are-core-users.md) | 桌面端与 Web 的分工；所有应用都只是核心库的使用者 |
| [0032](0032-monorepo-uv-workspace.md) | 采用 Monorepo：核心库留在根目录，应用放 apps/，用 uv 工作区连接 |
| [0033](0033-web-api-contract-and-history.md) | Web 接口约定与历史记录的保存 |
| [0034](0034-single-host-containers.md) | 单机容器化交付：一份多阶段 Dockerfile，工作区挂卷，Web 端单进程 |
| [0035](0035-rust-desktop.md) | 独立 Rust 桌面端通过本地 FastAPI 使用 Python 核心库 |
| [0036](0036-experiment-evidence.md) | 数据发布、训练副本隔离、模拟用途与 MLflow 追溯 |
| [0037](0037-board-union.md) | 直接学习可见广告栏的原图并集 |
| [0038](0038-board-refinement.md) | 以同种子父模型做四相位迁移与二阶段全层微调 |
| [0039](0039-football-store.md) | 足球播出分析与复核记录的本机持久化 |
| [0040](0040-football-local-api.md) | 本机足球任务、证据与合同的版本化接口和领域依赖 |
| [0041](0041-football-report-package.md) | 足球报告的离线追溯与评估状态 |
| [0042](0042-football-analysis-draft.md) | 将模型分析草稿与正式核验包隔离 |
| [0043](0043-desktop-model-settings.md) | 模型服务的桌面配置、凭据与连接测试 |
| [0044](0044-pitchside-names.md) | Pitchside 命名与已有工作区升级 |
| [0045](0045-football-vote-review.md) | 追加栏面补检候选 |
| [0046](0046-football-suggestion-filter.md) | 比分条排除与图库近邻拒识 |
| [0047](0047-temporal-hints.md) | 跨帧复核提示与推理前遮挡比分条 |
| [0048](0048-adaptive-ocr.md) | 自适应采样与离线文字辅助复核 |
| [0049](0049-cross-gallery.md) | 跨比赛图库的独立文字纠错与拒识 |
| [0050](0050-graphic-hints.md) | 录像内的图形复核与独立时间核对 |
| [0051](0051-shape-review.md) | 赛事文字优先排除与无文字图形参考 |
| [0052](0052-distant-symbols.md) | 超宽栏复查、轮廓匹配与运动模糊筛选 |
| [0053](0053-desktop-workflow.md) | 直播直链、本场图库与桌面复核导出 |
| [0054](0054-local-template-trial.md) | 本场图库识别、同屏参考与试算证据 |
