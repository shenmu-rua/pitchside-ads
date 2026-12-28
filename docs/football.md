# 足球广告栏工程开发说明

## 来源和边界

课程平台根据项目教程、毕设扩展指南和 `04_课程讲义.zip` 中 D1–D10 各阶段的完整文件整理。讲义未覆盖的 D0 公共工具、入口与部分测试来自同目录的课程平台源码压缩包。没有导入原仓库 Git 历史。保留课程 [架构](architecture.md)、[需求](requirements/)、[决策](adr/) 和变更记录作为参考。课程样例和平台功能应单列来源。

桌面端已迁移为独立 Rust 客户端，见 [ADR 0035](adr/0035-rust-desktop.md)。本项目增加足球任务配置、接口、注册表、冒烟脚本及测试。训练导出向 YOLO 写出器传递 task，数据版本指纹包含任务类型，避免分割、旋转框被当成检测框。训练适配器兼容掩膜指标。现有通用评估和可视化仍取水平外接框，不能替代掩膜 IoU 或旋转框 AP。分割和 OBB 的专用导出及部署仍待验证。

课程各阶段的检查入口和暂缓范围见[工程验收清单](engineering-audit.md)。数据版本和训练隔离策略见 [ADR 0036](adr/0036-experiment-evidence.md)。

## 平台模块与扩展点

| 讲义 | 已接入的工程能力 |
| --- | --- |
| D0–D1 | uv 工作区、统一路径、异常与退出码、日志、性能记录、运行目录、安全回收与恢复 |
| D2–D4 | 读取器与写出器、统一样本、分组划分、数据指纹、质检与清洗、版本核对 |
| D5 | YAML 配方、训练预检、参数覆盖、每轮指标、MLflow、模型卡和别名 |
| D6–D7 | 评估可比性、误差分析、验证集阈值、导出器、核对及基准测试入口 |
| D8 | 帧源、预测器、输出注册表，有界队列和离线流水线 |
| D9–D10 | Rust 桌面骨架、接口契约、SQLite 版本迁移、容器、CI、备份与恢复 |

组件注册表通过 pitchside registry list 查询。新增业务阶段在 src/pitchside_ads/football/plugins 下新建模块，导入 pitchside_ads.football.registry.STAGES，用 @STAGES.register("名称", description="说明") 登记。名称用小写英文，构造参数放在 * 后，导入阶段不要加载权重或访问网络。执行 pitchside registry list football 核对。初始表为空。通用训练器、推理后端和帧源分别扩展 trainers、predictors、sources，避免业务层重复实现。

本地 runs/<数据集>/<阶段>/<运行编号>/run.json 是追溯入口。MLflow 使用 mlflow/mlflow.db 和 mlflow/artifacts，通过 pitchside.ref 与 mlflow_run 双向关联。课程模型归档用模型卡及别名，组件注册表与 MLflow Tracking 分工独立。MLflow 不可用时课程训练器可降级，冒烟脚本要求追踪成功。

## 已接入的真实数据

- [SoccerNet 分割](soccernet-training.md)沿用官方 train、valid 和 test。调色板索引 1 表示可见栏面，每张图的预测掩膜取并集。[实验记录](soccernet-results.md)列出可回查的运行编号。
- [ExposureEngine 裁剪](exposure-training.md)按比赛隔离，保存原图偏移和原始四角点。对整帧自动找到栏内标志的能力仍需独立验证。
- `scripts/verify_training.py` 交叉检查归档、数据版本和 MLflow。`scripts/evaluate_board_masks.py` 与 `scripts/evaluate_logo_obb.py` 分别保存 `mask-eval` 与 `obb-eval`。测试阶段从验证记录继承参数。专项阈值保存在运行记录里，不写入面向水平框的默认阈值或生产别名。
- [单图推理](football-inference.md)使用独立校准包输出可见栏面二值图或标志四角点。[同设备测速](football-bench.md)以验证归档核对几何和参数。

## 后续接入自有比赛数据

1. 在 data/raw/football-board/ 放置 classes.txt（单行 board），每场比赛一个子目录，图像与同名 YOLO 多边形 txt 成对存放。空文件表示确认无目标。football-logo 使用单行 logo，四点旋转框与裁剪图对应。两套数据复用相同比赛目录名，避免跨任务泄漏。
2. 对每套数据运行 pitchside data check、pitchside data prepare 和 `pitchside data verify <名称> <版本> --deep`。再执行 `pitchside data report <名称> <版本>`，在 `runs/<名称>/report/<编号>/` 核对分布、质检及处置明细。确认三份都有样本且比赛互斥。配置按比赛名稳定分组，比例为目标值，少量场次可能出现空集。正式实验冻结测试集，配方锁定具体版本。
3. 将匹配任务的预训练权重放到 models/pretrained/。先运行 pitchside train check football-board，再进行真实训练。仅在验证集上选阈值，使用模型别名 football-board-prod 指向通过验收的模型。视频入口见 configs/infer/football-board.yaml。
4. 按扩展指南先做数据分布与质检两份报告、基线、同划分消融、多种子和分场景误差分析。候选扩展包括栏内区域筛选、品牌匹配与拒识、按时间戳合并曝光、质量加权、证据复核。每项配正常与异常测试及可追溯实验。之后再设计场次、品牌、曝光、复核表和业务页面。

本地数据、模型、运行记录、应用数据库和 MLflow 目录均不进 Git。首次提交前运行记录没有提交号。
