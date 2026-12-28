# D9 Web 端：上传检测、批量检测、历史与统计——任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D9-WEB |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 实施方式 | 可借助编程智能体实施；本文件即实施依据，第 13 节给出里程碑划分与提示词模板 |
| 依赖 | D8（标签 `d8`）；与 `D9-desktop.md` 共用两项前置改动（第 5 节 FR-W1、FR-W2），先实施的一方完成 |
| 基线标签 | `d9-web`；里程碑标签 `d9-web-m1` … `d9-web-m8` |
| 设计决策 | ADR 0031、0032（与桌面端共用，由先实施的一方编写）；本期新增 ADR 0033 |
| 对应 SRS | FR-APP-02～06；UC-14；IF-APP-01～04；NG-03 |

## 1. 背景

项目经理要在浏览器里看每天的检测记录和统计：上传几张现场照片看看有没有人没戴安全帽，把一批照片交给系统慢慢检测，
回头查某一天的记录，看违规率是不是在下降，以及现在用的是哪个模型。他不会装 Python，也不在现场。

Web 端分两部分：后端（FastAPI）调用核心库，对外提供 HTTP 接口；前端（Vue 3 + TypeScript）在浏览器里运行，只通过接口拿数据。
和桌面端一样，后端只是核心库外面的又一个薄壳，不写任何检测逻辑（ADR 0031）。

## 2. 目标

1. 项目经理在浏览器里完成：单图检测、批量检测、查历史、看统计、看和切换当前模型（UC-14）。
2. 后端不包含检测逻辑；同一张图，Web 端、桌面端、命令行的检测结果完全一致（FR-APP-04）。
3. 前后端靠自动生成的接口约定协作：后端改了接口而前端没跟上，前端一编译就报错。
4. 历史记录可追溯：保存当时用的模型和阈值，之后切换模型不改变历史判定（FR-APP-06）。
5. 应用自己的数据（数据库、上传的图片）放在受保护的 `var/` 区域，清理不会碰到（FR-APP-05）。

## 3. 范围

**包含**：`apps/api`（FastAPI）与 `apps/web`（Vue 3 + TypeScript + Vite）；单图检测；批量检测（后台任务与进度）；历史记录；
统计；模型列表与切换；接口文档与前端类型的自动生成；`var/api/` 下的数据库与上传图片；测试；ADR。

**不包含**：登录与权限（NG-03：仅在内网使用，默认只监听本机）；视频与相机的实时检测（桌面端的事）；训练、评估、导出（用命令行）；
负载均衡与容器编排（NG-04）；单机容器化交付见 `D10-deploy.md`。

## 4. 使用者与使用环境

| 项 | 情况 | 对设计的影响 |
| --- | --- | --- |
| 使用者 | 项目经理、技术负责人，几个人同时用 | 页面简单；中文；不需要安装任何东西 |
| 位置 | 办公室，内网 | 默认只监听 127.0.0.1；需要内网访问时由部署者明确改成 0.0.0.0 |
| 服务器 | 一台装了平台和模型的电脑，可能有显卡 | 模型只加载一次；预测串行执行（预测器不保证线程安全） |
| 数据 | 历史与统计要集中保存、多人共享 | 数据库放 `var/api/`；图片按日期分目录保存 |

## 5. 功能需求

级别：必须（M）、应当（S）、可以（C）。

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-W1 | M | **前置改动（核心库）**：登记区域 `var/`（不可清理、不按数据集分）并加进 `.gitignore`；与桌面端 FR-D1 相同，已经做过就跳过 | FR-APP-05 |
| FR-W2 | M | **前置改动（仓库）**：根目录 `pyproject.toml` 有 `[tool.uv.workspace]`；`apps/api` 是成员（发布名 `pitchside-api`，包名 `pitchside_api`，命令 `pitchside-api`），共用一份 `uv.lock`；FastAPI 等依赖只在 `apps/api/pyproject.toml` 里；`uv sync --package pitchside-api` 不安装 PySide6 | IF-APP-04 |
| FR-W3 | M | 后端启动时加载“当前模型”（上次选择的；没有时取 `list_models()` 里第一个阈值齐全的），用核心库准备好推理（`plan_inference`），之后每次检测复用它，不重复加载 | FR-APP-02 |
| FR-W4 | M | 单图检测：上传一张图（jpg、png，不超过 10 MB），返回检测结果（类别、显示名、置信度、框）、是否违规、画好框的图片地址；同时写一条历史记录 | FR-APP-02 |
| FR-W5 | M | 批量检测：上传多张图或一个 zip（不超过 500 张），立即返回任务编号；后台按顺序检测，可以查询进度（总数、已完成、失败数）和结果；每张图各写一条历史记录，标明所属任务 | FR-APP-02 |
| FR-W6 | M | 历史记录：按时间范围、模型、是否违规筛选，分页；查看单条详情（原图、画好框的图、检测结果、模型引用、阈值、检测时间） | FR-APP-02 |
| FR-W7 | M | 历史记录保存检测当时的模型引用、显示名、后端和每类阈值；之后切换模型不改变已有记录 | FR-APP-06 |
| FR-W8 | M | 统计：按天（可选按周）统计检测张数、违规张数、违规率，可以按模型筛选；时间范围默认最近 30 天 | FR-APP-02 |
| FR-W9 | M | 模型：列出全部模型（只读模型说明，不加载权重；显示名、别名、数据集、mAP50、阈值是否齐全、是否当前模型）；切换当前模型（阈值不齐的模型不能选，返回原因） | FR-APP-02 |
| FR-W10 | M | 接口路径以 `/api/v1/` 开头；接口文档（OpenAPI）由 FastAPI 自动生成；错误响应是 JSON，包含 `message` 和 `hint`；核心库的 `PitchsideError` 统一转换成这种格式 | IF-APP-01～03 |
| FR-W11 | M | 前端只通过接口访问数据，不读工作区里的文件；TypeScript 类型由接口文档自动生成（例如 `openapi-typescript`），生成的文件提交进仓库；类型检查是持续集成的一步 | FR-APP-03、IF-APP-02 |
| FR-W12 | M | 前端页面：检测（拖拽上传单图，显示画好的图和结果列表）、批量（上传、进度、结果）、历史（筛选、分页、详情）、统计（折线或柱状图）、模型（列表、当前模型、切换） | FR-APP-02 |
| FR-W13 | M | 数据放在 `var/api/`：数据库 `var/api/app.db`（SQLite），上传的原图和画好的图按日期分目录保存在 `var/api/images/`；文件名由程序生成（不用上传时的文件名） | FR-APP-05 |
| FR-W14 | M | 一致性：同一张图、同一个模型和阈值，Web 端的检测结果与 `pitchside infer run` 完全一致（写成测试） | FR-APP-04 |
| FR-W15 | M | 架构测试：核心库不导入 `pitchside_api`；`pitchside_api` 只导入第 6 节列出的核心库模块，不导入 `pitchside_ads.cli`、`pitchside_desktop`、PySide6，不直接导入任何预测器的实现 | IF-APP-04 |
| FR-W16 | S | 统计与历史页面可以导出 CSV | — |
| FR-W17 | C | 端到端测试（Playwright）覆盖“上传一张图、看到结果、在历史里找到它” | — |

## 6. 与核心库的接口

后端只用下面这些（都在 `d8` 里已经存在，签名以代码为准）。用到表外的核心库内容，先经架构评审，必要时修改本表。

| 用途 | 核心库接口 |
| --- | --- |
| 工作区与 var/ | `pitchside_ads.common.paths`：`get_workspace()`、`area_dir("var")` |
| 错误 | `pitchside_ads.common.errors.PitchsideError`（`message`、`hint`） |
| 模型 | `pitchside_ads.models.catalog`：`list_models()`、`find_model(name)`；`ModelEntry.card` 的字段 |
| 准备推理 | `pitchside_ads.infer.config.parse_infer_config(…)`（帧源随便写一个，后端不用它读帧）；`pitchside_ads.infer.service.plan_inference(config)` |
| 单张图检测 | 先把上传的原图存进 `var/api/images/`，再用 `pitchside_ads.infer.frames.Frame(image, 0, 0.0, 文件名, path=保存的路径)` 包装（图像用下一行的 `load_image` 读入），调用 `pitchside_ads.infer.service.predict_frame(plan, frame)` 与 `render_frame(plan, frame, detections)`。带上 path，预测器拿到的输入与命令行的图片帧源完全相同，FR-W14 才能成立。`plan.thresholds` 就是要写进历史的阈值 |
| 显示名 | `plan.renderer.names`（类别 → 显示名，与画在图上的一致） |
| 读图 | 建议复用 `pitchside_ads.infer.sources.files.load_image`（按 EXIF 转正），保证与命令行一致 |

四条硬性约束：

1. **不写检测逻辑**：不调用预测器、不自己过滤阈值、不自己画框。
2. **预测串行执行**：所有检测（单图与批量）经过同一个“检测器”对象，内部加锁或用单个后台工作线程；请求处理函数里不要并发调用预测器。
3. **不写阈值**：阈值来自模型说明；切换到阈值不齐的模型时拒绝并说明原因。
4. **前端不碰文件系统**：图片一律通过后端的图片接口取得。

## 7. 接口清单

| 方法与路径 | 说明 | 请求 | 响应要点 |
| --- | --- | --- | --- |
| `GET /api/v1/health` | 健康检查 | — | `{status, version, current_model}` |
| `GET /api/v1/models` | 模型列表 | — | `[{ref, display_name, aliases, dataset, metrics, classes, display_names, thresholds_ready, backends, is_current}]` |
| `PUT /api/v1/models/current` | 切换当前模型 | `{ref, backend?}` | 新的当前模型；阈值不齐时 409 与 `{message, hint}` |
| `POST /api/v1/detections` | 单图检测 | `multipart/form-data`：`file` | `{id, created_at, model, thresholds, detections:[{cls, display_name, score, box}], violation, image_url, rendered_url}` |
| `POST /api/v1/batches` | 批量检测 | `multipart/form-data`：多个 `files` 或一个 zip | `{id, total}`（202） |
| `GET /api/v1/batches/{id}` | 批量进度 | — | `{id, total, done, failed, status, items:[{record_id, filename, violation, error}]}` |
| `GET /api/v1/records` | 历史列表 | `from, to, model, violation, page, size` | `{total, items:[…]}` |
| `GET /api/v1/records/{id}` | 历史详情 | — | 同单图检测的响应，另加 `batch_id` |
| `GET /api/v1/images/{id}/original`、`/rendered` | 取图片 | — | 图片文件 |
| `GET /api/v1/stats` | 统计 | `from, to, model, by=day\|week` | `[{period, images, violations, rate}]` |
| `GET /api/v1/openapi.json` | 接口文档 | — | 由 FastAPI 自动生成 |

“违规”的定义：检测结果里有告警类别（默认 head，可在后端设置里修改）的框，即为违规。

## 8. 数据模型（SQLite）

| 表 | 字段 | 说明 |
| --- | --- | --- |
| `records` | `id`、`created_at`、`batch_id`（可空）、`filename`（上传时的名字，只用于显示）、`original_path`、`rendered_path`、`model_ref`、`model_name`、`backend`、`thresholds`（JSON）、`detections`（JSON）、`violation`（布尔）、`width`、`height` | 一张图一条；路径相对 `var/api/` |
| `batches` | `id`、`created_at`、`total`、`done`、`failed`、`status`（queued、running、finished、failed） | 一个批量任务一条 |
| `settings` | `key`、`value` | 当前模型、告警类别等 |

用标准库 `sqlite3` 或 SQLAlchemy 均可；表结构的变化要有迁移脚本或版本号检查，不能悄悄改表。

## 9. 前端

| 页面 | 内容 |
| --- | --- |
| 检测 | 拖拽或选择一张图；显示画好框的图、结果表（显示名、置信度）、是否违规；“在历史中查看”链接 |
| 批量 | 选择多张图或一个 zip；上传后显示进度条（每 1 秒查询一次，任务结束后停止）；完成后列出每张图的结果 |
| 历史 | 时间范围、模型、是否违规筛选；分页表格（缩略图、时间、模型、违规）；点开看详情 |
| 统计 | 时间范围与模型筛选；按天的检测张数与违规率图表 |
| 模型 | 模型卡片列表；当前模型标记；切换按钮（阈值不齐的禁用并显示原因） |

技术约定：Vue 3 组合式接口 + TypeScript 严格模式；Vite；接口调用集中在 `src/api/`，类型来自生成的 `schema.d.ts`；
请求失败时显示后端返回的 `message` 与 `hint`；`package-lock.json` 提交进仓库；`npm run typecheck`（`vue-tsc --noEmit`）与 `npm test`（Vitest）必须通过。

## 10. 非功能需求

| 类别 | 要求 |
| --- | --- |
| 正确 | 同一张图与命令行结果完全一致（FR-W14） |
| 性能 | 参考机上单图检测（不含上传时间）不超过 1 秒；模型列表 1 秒内返回（NFR-PERF-02） |
| 可靠 | 批量任务中某张图坏了只记为失败，其余继续；后端重启后已完成的记录不丢；进行中的任务标为失败并可以重新提交 |
| 安全 | 默认只监听 127.0.0.1；上传大小和数量有上限；只接受 Pillow 能打开的图片；文件名由程序生成，防止路径穿越 |
| 可移植 | 后端在 Windows、Linux 上都能运行；只装 `pitchside-api` 时不安装 PySide6 |
| 可测试 | 无显卡、未装训练框架的电脑上全部测试通过（用 demo 模型） |

## 11. 测试要求

- 后端：`apps/api/tests/`，用 FastAPI 的 `TestClient`；夹具参考 `tests/infer/conftest.py` 的 `demo_model`、`labeled_images`；每个测试用临时工作区（`PITCHSIDE_HOME` 指向临时目录，平台的 `workspace` 夹具就是这样做的）。根目录的 `uv run pytest` 也要跑到这些测试。
- 至少覆盖：每个接口的正常与出错路径；错误响应的 `message`、`hint`；单图检测写历史；批量任务的进度与单张失败；
  切换模型后旧记录不变（FR-W7）；统计的计算（手算的小例子）；上传限制与非图片文件；FR-W14 的一致性；FR-W15 的架构测试。
- 接口约定：持续集成里先生成接口文档和前端类型，再检查生成结果与仓库里的一致（`git diff --exit-code`），然后跑前端类型检查。
- 前端：Vitest 覆盖接口层和关键组件；类型检查必须通过。

## 12. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 后端与前端已启动 | 浏览器上传一张现场照片 | 1 秒左右看到画好框的图和结果；历史里多一条 |
| AC-2 | 准备 100 张图 | 批量上传 | 进度条走完；每张图都有记录；坏图标为失败，其余正常 |
| AC-3 | 有历史记录 | 切换模型后查看旧记录 | 旧记录的模型、阈值、判定不变 |
| AC-4 | 一周的数据 | 打开统计 | 每天的检测张数与违规率正确（与数据库手算一致） |
| AC-5 | 后端改了一个字段名 | 重新生成类型并做前端类型检查 | 类型检查报错，指出用到旧字段的位置 |
| AC-6 | 同一张图 | Web 端与 `pitchside infer run` 各检测一次 | 检测结果完全一致 |
| AC-7 | `pitchside reset --yes` | 清理工作区 | `var/api/` 下的数据库和图片都还在 |
| AC-8 | 全部完成 | `uv sync --package pitchside-api`；`ruff format --check`、`ruff check`、`pytest`；前端类型检查与测试 | 全部通过；没有安装 PySide6 |

## 13. 实施计划：里程碑与编程智能体的使用

每个里程碑一次提交（或几次小提交），完成后打标签，检查必须全部通过。每次对话开头都把三样东西交给编程智能体：`AGENTS.md`、本文件、这个里程碑要用到的核心库源码（第 6 节表里的文件）。

| 里程碑 | 内容 | 怎么验收 |
| --- | --- | --- |
| M1 | FR-W1、W2：var/ 区域（如未做）、`apps/api` 骨架、uv 工作区、`/api/v1/health`、FR-W15 架构测试 | `uv run pitchside-api` 启动；health 返回版本；架构测试通过 |
| M2 | FR-W3、W9、W10：检测器对象（加载一次、串行预测）、模型列表与切换、统一的错误响应 | 接口测试；切换到阈值不齐的模型返回 409 |
| M3 | FR-W4、W7、W13、第 8 节的数据库：单图检测与历史写入 | 单图检测测试；var/api/ 下有库和图片 |
| M4 | FR-W5：批量任务与进度 | 坏图不影响其余；进度正确 |
| M5 | FR-W6、W8：历史与统计接口 | 统计的手算测试 |
| M6 | FR-W11：接口文档与前端类型的生成与检查；前端骨架（Vite + Vue 3 + TS） | AC-5 |
| M7 | FR-W12：五个页面 | AC-1～AC-4 在浏览器里走通 |
| M8 | FR-W14 一致性测试；ADR 0033（建议标题：Web 接口约定与历史记录的保存）；AGENTS.md、README、CHANGELOG；核心库版本 1.0.0 | 第 12 节全部通过 |

提示词模板（按里程碑替换括号里的内容）：

```text
你在本项目仓库里工作。先读 AGENTS.md 和 docs/requirements/D9-web.md，再读下面这些核心库文件：（列出文件）。
这次只做里程碑（M3）：（复制该里程碑的内容和第 5 节对应的需求编号）。
要求：
1. 先给出接口与数据表设计、测试清单，等我确认后再写代码。
2. 只用第 6 节列出的核心库接口；需要别的接口时先停下来问我。
3. 所有检测经过同一个检测器对象，串行执行；不在请求处理函数里直接调用预测器。
4. 错误一律返回 {message, hint}；核心库的 PitchsideError 统一转换。
5. 每写完一部分就跑 uv run ruff format、uv run ruff check、uv run pytest，全部通过再继续。
6. 不写 print，不用 pip，不手改 uv.lock。
```

评审清单（编程智能体实施时常见的偏差）：

| 偏差 | 典型表现 | 怎么发现 |
| --- | --- | --- |
| 在后端重写推理 | `YOLO(...)`、`onnxruntime` 出现在 `pitchside_api` 里 | 架构测试；搜索代码 |
| 每次请求加载一次模型 | 请求处理函数里调用 `plan_inference` | 单图检测要好几秒 |
| 并发调用预测器 | 多个请求同时进预测器，结果偶尔错乱 | 代码评审；并发测试 |
| 历史只存模型名 | 切换模型后旧记录的判定变了 | AC-3 |
| 前端手写类型 | `interface Record { … }` 手写在组件里 | 改字段后类型检查不报错 |
| 数据放错地方 | 数据库放在 `runs/` 或代码目录里 | `pitchside reset` 之后历史没了 |
| 用上传的文件名存文件 | `../../etc/passwd` 之类的名字 | 安全测试 |

## 14. 待定事项

| 编号 | 问题 | 负责人 | 期限 |
| --- | --- | --- | --- |
| TBD-05 | Web 端是否需要最简单的访问口令（本文件暂定：不需要，默认只监听本机） | 产品方 | M1 之前 |
| TBD-W1 | 统计是否需要按现场（site）分组：需要从文件名或上传表单里得到现场信息 | 产品方 | M5 之前 |
| TBD-W2 | 历史图片保留多久、超过后是否自动删除 | 产品方 + 架构组 | 验收之前 |
