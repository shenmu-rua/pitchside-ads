# 课程工程验收与毕设扩展边界

本次复核依据《04_课程讲义》、通用视觉平台项目教程和毕设扩展指南。逐阶段需求见 [requirements](requirements/)，工程决策见 [ADR](adr/)。课程代码、项目加固和后续原创实验分开验收。通用流程以合成图片、测试替身和隔离工作区验证。真实数据训练的版本、运行记录和限制另列。

## 课程阶段核对

以下源码路径相对 [src/pitchside_ads](../src/pitchside_ads/)。表中列出检查入口及仍需单独验收的范围。

| 阶段 | 工程实现 | 可重复检查与边界 |
| --- | --- | --- |
| D0 公共底座 | common 统一工作区、异常、日志、计时、运行记录与组件发现，uv 锁定依赖 | tests/common、tests/test_architecture.py 和 `pitchside registry doctor` 检查分层与十张注册表。模块导入失败回滚该次注册。缺少可选依赖单独提示 |
| D1 工作区管理 | reset 计划、回收、恢复与路径保护 | tests/reset 覆盖越界、误删与恢复。软链接用例在 Linux 容器核对 |
| D2 格式转换 | data/core、data/convert 保留统一样本、类别与几何信息 | tests/data 核对读写和任务传递。正式数据仍需人工抽检轮廓及四角点 |
| D3 划分 | data/split 按组分配，冻结测试集时整组保留，组内增删触发冲突 | tests/data/test_audit.py 覆盖组完整性。两套正式数据的比赛对应关系仍需建档 |
| D4 质检与发布 | data/pipeline.py、data/reports.py 保留问题、处置、前后数量和分布，发布版本携带质检指纹 | `pitchside data verify football-smoke --deep` 后执行 `pitchside data report football-smoke`。修改处置文件、配置或导出数据后应能检出 |
| D5 训练与追踪 | train 预检、独立副本、权重摘要、重跑检查、逐轮指标、MLflow、模型卡与别名 | tests/train/test_audit.py 覆盖追踪异常、权重变更和任务冲突。scripts/smoke.py 使用真实 MLflow 存储与模拟训练器 |
| D6 评估 | eval 核对数据、划分、几何口径和模拟标记，验证集负责阈值选择 | tests/eval 覆盖错误分析、血缘、可比性、阈值写回限制。通用 AP 仅对应水平外接框。board_masks 和 logo_obb 分别处理原图并集与四角点 |
| D7 部署模型 | models 提供导出、核对和基准测试入口，按声明的任务能力拒绝不支持的导出 | tests/models、tests/train/test_audit.py。未验收真实分割、OBB 的导出、一致性或 GPU 性能 |
| D8 推理 | infer 的帧源、预测器、输出、有界队列、异常传播及分段计时 | tests/infer 与四帧离线冒烟。没有用比赛视频测量精度或吞吐量 |
| D9 应用 | apps/api、apps/web 提供版本化接口、历史记录、迁移与契约。apps/desktop 依照 [0035](adr/0035-rust-desktop.md) 使用 Rust | API 测试、OpenAPI 对照、Web 类型检查与构建、Cargo 检查和连接探测。足球桌面端增加统计定位与[独立模型草稿](adr/0042-football-analysis-draft.md)，使用合成视频和模拟模型服务核查接口，实际录像和服务仍需验收 |
| D10 交付 | deploy、Compose、[CI](../.github/workflows/ci.yml) 分离镜像、挂载工作区、健康探测与备份恢复 | Docker test 阶段以非 root 测试。轻量 Web 与 CLI 通过隔离恢复演练。GPU 配置解析不代表 GPU 实机验收 |

## 验证路径

在独立检出目录执行。已有完整环境可直接运行最后一条，避免同步时移除其他可选依赖。

```powershell
uv sync --locked --extra tracking
uv run --no-sync python scripts/smoke.py
```

- 脚本使用保留的 football-smoke 工作区数据和 football-demo 别名。核对各数据配置、深度校验、两份报告、训练预检及模拟模型任务。每一步核对本次新建的运行记录。
- 在 `runs/football-smoke/report/<编号>/` 阅读 distribution.md、quality.md。对应 JSON 保留逐项统计和质检明细。中心位置网格只表示标注的空间分布。
- 在训练 run.json 中按 mlflow_run 回查 MLflow。要求状态 FINISHED、标签 pitchside.ref 和数据指纹相符，参数、每轮 precision、metrics.csv、config.yaml 和 model.json 均可读取。追踪降级时保留本地证据，冒烟验收失败。
- 检查本次验证集评估写回的阈值来源和四行离线输出。模拟预测器会查阅标注，所有分数仅用于检查程序。CI 的 tracking 作业留存合成运行记录、指标和 Markdown 报告。

## 真实训练和专项评估

| 检查入口 | 当前证据与限制 |
| --- | --- |
| [分割](soccernet-training.md)与[验证记录](soccernet-results.md) | 官方分区各 100 帧，保存可见栏面掩膜与球网分组统计。测试集仅 1 张无栏帧，额外 8 帧单列 |
| [标志定位](exposure-training.md) | 8 场比赛的 39 张裁剪，全部为正例。保留原生四角点和源图回映。仅做单类定位先导实验 |
| `scripts/verify_training.py` | 对照模型卡、发布版本、每轮 CSV 与 MLflow 归档。只对本地可信权重启用反序列化核验 |
| `tests/eval/test_board_masks.py`、`test_board_negatives.py`、`test_logo_obb.py` | 用已知几何检查指标、模拟隔离与测试集校准限制，分割和旋转框各自保存专项结果 |

使用 `uv run --no-sync python scripts/verify_football_eval.py <专项评估完整引用>`，在 CPU 上按发布清单和原始标注重算已保存预测的指标。支持 `mask-eval` 和 `obb-eval`，复核测试集时同步复核所用的验证归档。分割仅保存入选阈值的掩膜，其他候选可核对统计关系和选优规则。第一份分割归档需另传[实验文档](soccernet-training.md)中的 `--masks-fp` 与 `--predictions-sha256` 才能核对外部保留的文件摘要。复核不重新推理，不创建新评估。

## 毕设指南中的后续验收项

| 交付物 | 后续证据 |
| --- | --- |
| 数据分布和质检报告 | 两套试验数据已生成各自的分布和质检报告。扩充自有数据时，结合来源授权、比赛分组、负样本、问题清单和处置前后变化解释偏差。旧版本缺失明细时重新发布 |
| 原创扩展 | 按指南 66 项逐条标注进度，优先可重复的算法实验。每项记录问题、方法、对照、失败样例、测试及提交号。注册空表不计成果 |
| 对照实验 | 每行保留数据与划分指纹、任务和指标口径、模型引用、配方、种子、代码版本、输入尺寸、设备和运行编号。基线与单项消融固定其余条件，多种子列明各次值、均值与标准差。分场景报告样本数、误检与漏检，速度标明预热和时延范围 |
| 专项指标 | 已接入分割与旋转框专用指标。后续数据仍须在验证集定阈值，冻结后报告测试集结果。不得把水平框分数换名使用 |
| 数据库与应用 | 后续单独提交领域实体关系、迁移与回滚、事务和索引依据、升级与恢复测试、前端异常路径及端到端证据。现有 SQLite 历史库和连接探测只覆盖平台能力 |

足球业务阶段注册表已登记视频采样、栏面内标志定位、品牌检索、可见质量、轨迹、曝光及报告导出。对照 [工程任务与指南](football-graduation.md) 区分合成回归、真实录像与合同验收。服务边界见 [ADR 0040](adr/0040-football-local-api.md)。运行 `uv run --no-sync pytest -q tests/test_architecture.py apps/api/tests/test_football_*.py` 核对依赖、来源验证、档案恢复与版本冲突。

## 桌面录像与直播回归记录

按[桌面联调说明](../apps/desktop/README.md#隔离联调)使用本机隔离工作区、葡萄牙对西班牙上半场第 693 秒起的 7 秒 1080p 片段，以及本场 34 张模板。以下是功能检查，不参与识别准确率、实时吞吐或商业报价验收。

| 路径 | 任务编号 | 结果 |
| --- | --- | --- |
| 录像导入 | `24fd22ad59bf4b90b37d84afbf36bea3` | 栏面与标志均使用 CUDA，28 次采样，7 秒，正常读到文件末尾 |
| 本机 HTTP MPEG-TS | `386672dc2b184661aae724e5e6b8877b` | 预览后主动结束，保留 1.76 秒共 7 次采样，任务详情未含直链 |
| 点击标签并粘贴 | `1d4d4c0bc8d241f7b0f57734232bd750` | egui 粘贴事件输入本机直链，启动、预览、结束、复核、品牌总结、本机摘要通过 |

录像初版的候选没有自动计费。AI 核图后通过 API 仅修订前 14 个采样中的 Dipai 和 Yadea，未做人类签认。用立项算例每 30 秒 3000 元及 example-v1 校验第二版桌面 CSV，两品牌各 3.520 秒，去重覆盖 3.520 秒。对应等效秒数 0.178901 和 0.253042，情景金额 17.89 和 25.30 元。其余候选保留未知。

测试通过 egui 事件和真实本机 API 驱动，文件路径由测试提供。没有操作系统文件选择器、外部直播源或付费模型调用的验收证据。
