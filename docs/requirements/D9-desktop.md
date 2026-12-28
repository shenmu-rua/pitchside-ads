# D9 桌面端：现场实时检测——任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D9-DESKTOP |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 实施方式 | 可借助编程智能体实施；本文件即实施依据，第 12 节给出里程碑划分与提示词模板 |
| 依赖 | D8（标签 `d8`） |
| 基线标签 | `d9-desktop`；里程碑标签 `d9-desktop-m1` … `d9-desktop-m5` |
| 设计决策 | 本期新增 ADR 0031、0032 |
| 对应 SRS | FR-APP-01、04、05；UC-13；NFR-USE-01、NFR-PERF-01；IF-APP-04 |
| 关联文档 | `D9-web.md`（Web 端）。两份可由不同团队并行实施；第 5 节标出的“前置改动”由先实施的一方完成 |

## 1. 背景

现场安全员要一个点一下就能用的软件：选相机、选模型、点开始，画面里出现中文标签，有人没戴安全帽时明显地提醒。
他不会用命令行，工地经常断网，相机接在这台电脑上。

到 D8 为止，平台的一切都在核心库 `pitchside_ads` 里：帧源、预测器、绘制、流水线、阈值、运行记录。桌面端不应该再写一遍推理，
而是套在核心库外面的又一个薄壳，和命令行 `pitchside` 平级（ADR 0031）。同一张图，从命令行进来和从桌面端进来，结果必须完全一样。

## 2. 目标

1. 现场安全员不看说明，10 分钟内能独立完成“选相机、选模型、开始检测、看到告警”（NFR-USE-01）。
2. 桌面端不包含任何检测逻辑：读帧、预测、阈值、绘制、流水线全部调用核心库；同一张图与 `pitchside infer run` 的结果一致。
3. 界面始终不卡：推理在后台线程里跑，界面线程只负责显示。
4. 第一个应用进入仓库时，把 Monorepo 的结构定下来：`apps/desktop` 是 uv 工作区的成员，PySide6 只属于它。

## 3. 范围

**包含**：`apps/desktop` 项目（PySide6）；工作区查找；模型列表；输入源选择（相机、视频、网络流、图片文件夹）；开始与停止；
实时画面；告警；状态信息（帧率、丢帧、后端、阈值）；保存检测结果；记住上次的设置；核心库的前置改动（登记 `var/` 区域）；
uv 工作区；架构测试；ADR 0031、0032。

**不包含**：训练、评估、导出（用命令行）；多路相机同时显示；用户登录；打包成安装程序（PyInstaller 等，见 TBD-D2）；Web 端（见 `D9-web.md`）。

## 4. 使用者与使用环境

| 项 | 情况 | 对设计的影响 |
| --- | --- | --- |
| 使用者 | 现场安全员，一两个人，没有命令行经验 | 界面只有一个主窗口；所有错误用对话框给出说明与提示，不出现堆栈 |
| 位置 | 工地固定工位，工控机或笔记本 | 窗口能在 1366×768 的屏幕上完整显示 |
| 硬件 | USB 相机或网络摄像机；可能有 NVIDIA 显卡 | 后端可以选 ultralytics、onnx、tensorrt（看这台电脑上哪些可用） |
| 网络 | 经常断网 | 不依赖任何网络服务；网络摄像机断了自动重连并提示 |
| 系统 | Windows 为主，也要能在 Linux、macOS 上运行 | 路径、字体、相机编号不写死 |

## 5. 功能需求

级别：必须（M）、应当（S）、可以（C）。

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-D1 | M | **前置改动（核心库）**：在 `pitchside_ads.common.paths.AREAS` 登记区域 `var/`（应用私有运行数据，不可清理，不按数据集分），加进 `.gitignore`；`pitchside reset` 默认不碰它；补对应的测试。Web 端也用这个区域，先实施的一方完成 | FR-APP-05 |
| FR-D2 | M | 启动时按平台的规则查找工作区（环境变量 `PITCHSIDE_HOME` 或从当前目录向上找）；找不到时弹出对话框让使用者选择工作区目录，并记住它 | — |
| FR-D3 | M | 模型列表只读模型说明（`list_models`），不加载权重：显示名、别名、数据集、mAP50、推理阈值是否齐全、这台电脑上可用的后端。没有阈值的模型可以看到但不能选，旁边写明原因和办法（先在验证集上选阈值） | FR-APP-01 |
| FR-D4 | M | 后端可选：模型说明里的预测器；导出过 ONNX 且装了 onnxruntime 时可选 onnx；有引擎且装了 TensorRT 时可选 tensorrt。依赖没装的后端灰掉并提示怎么装 | FR-APP-01 |
| FR-D5 | M | 输入源可选：相机（编号 0～4 中能打开的）、视频文件、网络流地址、图片文件夹。相机可以填分辨率和帧率（可选）；视频可以选“按原速播放” | FR-APP-01 |
| FR-D6 | M | 点“开始”后，用核心库按模型说明里的阈值启动多线程流水线（实时模式，队列上限 2）；点“停止”或关闭窗口时 1 秒内停下，相机被释放 | FR-APP-01、04 |
| FR-D7 | M | 实时画面显示核心库绘制好的帧（中文标签、统一配色），按窗口大小保持比例缩放；只显示最新的一帧 | FR-APP-01 |
| FR-D8 | M | 告警：告警类别（默认取类别表里的 head，可以在设置里改）连续出现 N 帧（默认 3）时，画面加红色边框、顶部出现横幅“发现未戴安全帽（x 人）”；冷却时间内（默认 10 秒）不重复告警；告警记录列表显示时间、帧号、人数 | FR-APP-01 |
| FR-D9 | S | 告警时把那一帧画好的图存进本次运行目录的 `alarms/`；声音提示为可选（见第 13 节 TBD-04） | — |
| FR-D10 | M | 状态栏：当前帧率（最近 2 秒的滑动平均）、本次丢掉的帧数、模型、后端、各类阈值；网络流断线重连时显示“正在重连（第 n 次）” | FR-APP-01 |
| FR-D11 | M | 每次检测都是一次推理运行（与 D8 一致，阶段 `infer`，输入记录模型）；勾选“保存结果”时额外写 `detections.jsonl` 和 `output.mp4`；界面上能一键打开本次运行目录 | UC-13 |
| FR-D12 | S | 记住上次的工作区、模型、后端、输入源和告警参数，保存在 `var/desktop/settings.json`；文件损坏时用默认值并提示，不崩溃 | FR-APP-05 |
| FR-D13 | M | 错误都用对话框显示核心库异常的 `message` 和 `hint`；流水线出错（`PipelineError`）时自动停止并说明是哪个阶段；不出现 Python 堆栈（堆栈写进日志文件） | NFR-USE-02 |
| FR-D14 | M | 一致性：同一张图片、同一个模型、后端和阈值，桌面端的检测结果与 `pitchside infer run` 完全一致（写成测试） | FR-APP-04 |
| FR-D15 | M | 仓库结构：`apps/desktop/` 是独立的 Python 项目（发布名 `pitchside-desktop`，包名 `pitchside_desktop`，命令 `pitchside-desktop`）；根目录 `pyproject.toml` 加 `[tool.uv.workspace]`，共用一份 `uv.lock`；PySide6 只出现在 `apps/desktop/pyproject.toml` 里 | IF-APP-04 |
| FR-D16 | M | 架构测试（放在根目录 `tests/test_architecture.py`）：核心库不导入 `pitchside_desktop` 和 PySide6；`pitchside_desktop` 只导入第 6 节列出的核心库模块，不导入 `pitchside_ads.cli`，不直接导入任何预测器的实现 | IF-APP-04 |

## 6. 与核心库的接口

桌面端只用下面这些（都在 `d8` 里已经存在，签名以代码为准）。用到表外的核心库内容，先经架构评审，必要时修改本表。

| 用途 | 核心库接口 |
| --- | --- |
| 工作区 | `pitchside_ads.common.paths`：`get_workspace()`、`area_dir("var")`（FR-D1 之后）、环境变量 `ENV_HOME` |
| 错误 | `pitchside_ads.common.errors.PitchsideError`（有 `message`、`hint`） |
| 模型列表 | `pitchside_ads.models.catalog`：`list_models()`、`find_model(name)`、`verify_weights(entry)`、`find_export(entry, fmt)`；`ModelEntry.card`（`display_name`、`aliases`、`classes`、`thresholds`、`predictor`、`exports`、`metrics`、`dataset`） |
| 检测结果 | `pitchside_ads.models.prediction.Detection`（`cls`、`score`、`box`）：告警时数一数告警类别有几个 |
| 类别的显示名 | `pitchside_ads.data.core.config.load_dataset_config(数据集).display_names`；配置不在时用类别名 |
| 后端是否可用 | `pitchside_ads.models.predictor.PREDICTORS`：`names()`、`missing(name)`、`entry(name).meta["extra"]` |
| 帧源是否可用 | `pitchside_ads.infer.frames.FRAME_SOURCES`：`missing("camera")` 等 |
| 推理配置 | `pitchside_ads.infer.config.parse_infer_config(data, name="desktop", where="桌面端")`：用界面上的选择拼出配置字典 |
| 准备与运行 | `pitchside_ads.infer.service.plan_inference(config)`；`pitchside_ads.infer.pipeline.run_pipeline(plan, run=run)`；`pitchside_ads.common.run.start_run("infer", dataset=…, config=…)` |
| 把帧交给界面 | 在桌面端里写一个输出：`@OUTPUTS.register("desktop", description=…, rendered=True)`，`write(frame, detections, rendered)` 把画好的图交给界面线程；要停下时在 `write` 里抛 `StopRequested` |
| 出错与停止 | `pitchside_ads.infer.pipeline.PipelineError`；`pitchside_ads.infer.output.StopRequested` |
| 重连提示 | 日志记录器 `pitchside_ads.infer.sources.live` 的警告（给它挂一个 `logging.Handler`，转成界面上的状态） |

三条硬性约束：

1. **不碰界面线程以外的控件**。流水线在后台线程里调用输出的 `write`；`write` 只能通过 Qt 信号（排队连接）或线程安全的“最新一帧”槽位把图交出去，不能直接操作任何控件。
2. **不在界面里写检测逻辑**。不调用预测器、不自己过滤阈值、不自己画框：这些都在 `plan_inference` 和流水线里。
3. **不写阈值**。阈值来自模型说明；模型说明里没有就不让开始（FR-D3）。

## 7. 界面草图

```
┌ Pitchside Ads 现场检测 ─────────────────────────────────────────────┐
│ 输入源 [相机 ▾] [0 ▾]   模型 [helmet-prod（mAP50 0.70）▾]   后端 [onnx ▾]  │
│ ☐ 保存结果   告警类别 [未戴安全帽 ▾] 连续 [3] 帧        [ 开始 ] [ 停止 ] │
├──────────────────────────────────────────────┬──────────────────────┤
│ ▌发现未戴安全帽（1 人）▐                         │ 告警记录             │
│                                              │ 14:03:21  第 812 帧 1 人│
│            实时画面（保持比例）                 │ 14:01:05  第 120 帧 2 人│
│                                              │                      │
├──────────────────────────────────────────────┴──────────────────────┤
│ 每秒 24.6 帧 · 丢帧 3 · 后端 onnx · 阈值 helmet 0.52 / head 0.05 · 正在运行 │
└──────────────────────────────────────────────────────────────────┘
```

## 8. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 易用 | 首次使用 10 分钟内完成主流程；所有文字中文；没有命令行窗口也能用 |
| 流畅 | 推理期间界面操作（拖动窗口、点按钮）响应不超过 100 毫秒；参考机上 1080p 相机不低于 25 帧每秒（NFR-PERF-01） |
| 可靠 | 停止、关窗 1 秒内完成，相机被释放，视频文件完整；流水线出错不会让界面卡死 |
| 一致 | 同一张图与命令行结果完全一致（FR-D14） |
| 可移植 | Windows、Linux、macOS 上都能启动；高分屏下文字清晰 |
| 可测试 | 无显卡、无相机、无图形界面的电脑上，全部测试通过（Qt 用 offscreen 平台） |

## 9. 测试要求

- 用 `pytest-qt`，环境变量 `QT_QPA_PLATFORM=offscreen`；测试放在 `apps/desktop/tests/`，根目录的 `uv run pytest` 也要跑到它们（在根 `pyproject.toml` 的 pytest 配置里加上 `testpaths`）。
- 夹具参考 `tests/infer/conftest.py` 的 `demo_model`、`labeled_images`：用 demo 预测器的模型和带标注的图片走通全流程；不需要真实框架。
- 相机和网络流：在测试里临时登记一个假的帧源（或复用 D8 的假 `cv2`），不依赖真实设备。
- 至少覆盖：模型列表不加载权重、没有阈值的模型不能选；后端可用性判断；开始后收到画面、停止 1 秒内结束；告警的连续帧、冷却时间；
  设置文件损坏时的处理；流水线出错时的对话框；FR-D14 的一致性；FR-D16 的架构测试。
- 告警逻辑（连续帧、冷却）写成不依赖 Qt 的纯函数或类，单独测试。

## 10. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 首次使用本软件的现场安全员 | 选相机、选模型、开始 | 10 分钟内看到带中文标签的画面 |
| AC-2 | 画面里有人不戴安全帽 | 持续 3 帧以上 | 红框、横幅、告警记录；10 秒内不重复告警 |
| AC-3 | 网络流运行中 | 拔掉网线再插上 | 状态栏显示重连，恢复后继续检测，程序不退出 |
| AC-4 | 运行中 | 点停止或关窗 | 1 秒内停下；勾选了保存时视频能正常播放 |
| AC-5 | 同一张图 | 桌面端与 `pitchside infer run` 各检测一次 | 检测结果完全一致 |
| AC-6 | 全部完成 | `uv sync`、`ruff format --check`、`ruff check`、`pytest`、`uv sync --package pitchside-desktop` | 全部通过；只装桌面端时不安装 FastAPI 等 Web 依赖 |

## 11. 交付物与完成定义

- [ ] FR-D1 至 FR-D16 中全部“必须”项完成，AC-1 至 AC-6 通过
- [ ] `apps/desktop/` 项目、根目录的 uv 工作区配置、共用的 `uv.lock`
- [ ] 测试、格式检查与静态检查全部通过；架构测试新增的规则生效
- [ ] ADR 0031（桌面端与 Web 的分工；所有应用都只是核心库的使用者）、ADR 0032（采用 Monorepo：核心库留在根目录，应用放 `apps/`，用 uv 工作区连接）
- [ ] AGENTS.md 补充桌面端的规则（至少包括第 6 节的三条硬性约束）；README 增加启动方式；CHANGELOG 记录；核心库版本 0.7.0
- [ ] 一段 1 分钟以内的录屏：从启动到告警

## 12. 实施计划：里程碑与编程智能体的使用

每个里程碑一次提交（或几次小提交），完成后打标签，格式检查、静态检查与测试必须全部通过。每次对话开头都把三样东西交给编程智能体：`AGENTS.md`、本文件、这个里程碑要用到的核心库源码（第 6 节表里的文件）。

| 里程碑 | 内容 | 怎么验收 |
| --- | --- | --- |
| M1 | FR-D1：登记 `var/` 区域与测试；FR-D15：`apps/desktop` 骨架、uv 工作区、能打开一个空窗口的 `pitchside-desktop` 命令；FR-D16 的架构测试 | 核心库测试全部通过；`pitchside reset` 的预览里看不到 var/；`uv run pitchside-desktop` 打开窗口；架构测试通过 |
| M2 | FR-D2～D5、FR-D12：工作区、模型列表、后端、输入源、设置记忆 | 模型列表与 `pitchside model list` 一致；不加载权重（测试里断言） |
| M3 | FR-D6、D7、D11、D13：输出适配器、后台线程、开始与停止、实时画面、错误对话框 | 用 demo 模型和图片文件夹走通；停止 1 秒内完成 |
| M4 | FR-D8～D10：告警、状态栏、重连提示 | 告警逻辑的单元测试；假网络流断线时状态栏有提示 |
| M5 | FR-D14：一致性测试；整体打磨；ADR、AGENTS.md、README、CHANGELOG、录屏 | AC-5 通过；第 11 节全部勾选 |

提示词模板（按里程碑替换括号里的内容）：

```text
你在本项目仓库里工作。先读 AGENTS.md 和 docs/requirements/D9-desktop.md，再读下面这些核心库文件：（列出文件）。
这次只做里程碑（M3）：（复制该里程碑的内容和第 5 节对应的需求编号）。
要求：
1. 先给出接口设计（类、函数、信号）和测试清单，等我确认后再写代码。
2. 只用第 6 节列出的核心库接口；需要别的接口时先停下来问我。
3. 流水线在后台线程运行，任何控件只在界面线程里操作。
4. 每写完一部分就跑 uv run ruff format、uv run ruff check、uv run pytest，全部通过再继续。
5. 不写 print，不用 pip，不手改 uv.lock。
```

评审清单（编程智能体实施时常见的偏差）：

| 偏差 | 典型表现 | 怎么发现 |
| --- | --- | --- |
| 在界面里重写推理 | `YOLO(...)`、`onnxruntime.InferenceSession` 出现在 `pitchside_desktop` 里 | 架构测试；搜索代码 |
| 在后台线程里操作控件 | `write` 里直接 `label.setPixmap(...)` | 代码评审；偶发崩溃 |
| 阈值写死 | `conf=0.5` | 搜索代码；没有阈值的模型居然能开始 |
| 界面卡死 | 在按钮回调里直接调用 `run_pipeline` | 点开始后窗口拖不动 |
| PySide6 进了核心库 | 根目录 `pyproject.toml` 的依赖里出现 PySide6 | `uv sync --package pitchside-api` 也装了 PySide6 |
| 用 OpenCV 窗口显示 | `cv2.imshow` | 代码评审 |

## 13. 待定事项

| 编号 | 问题 | 负责人 | 期限 |
| --- | --- | --- | --- |
| TBD-04 | 告警形式：是否需要声音、是否必须存截图（本文件暂定：红框和横幅必须，截图应当，声音可以） | 产品方 + 架构组 | M5 之前 |
| TBD-D1 | Windows 上相机编号与名称的对应（不同驱动顺序不同），是否需要显示相机名称 | 桌面端开发组 | M3 之前 |
| TBD-D2 | 是否需要打包成安装程序交付现场 | 产品方 | 验收之前 |
