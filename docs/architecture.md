# 架构说明

本文件描述 ODPlatform 的整体结构，随阶段推进持续更新。具体决定的来龙去脉见 [adr/](adr/)。

## 1. 分层与依赖方向

```
odplatform.cli      命令行：解析参数、调用功能、输出结果
   │
   ▼
功能模块            odplatform.reset（D1：清理与回收区）、odplatform.data（D2 起：数据）；以后还有训练、评估、推理……
   │
   ▼
odplatform.common   基础层：错误、路径、命名、读写、日志、运行记录、查询、计时
```

- 依赖只能向下：命令行可以依赖一切；功能模块不能依赖命令行；基础层只依赖自己。
- 由 `tests/test_architecture.py` 自动检查。
- 功能模块自己的错误类型定义在功能模块里（继承 `OdpError`），基础层不知道上层有哪些功能。

基础层内部的依赖（箭头表示“依赖于”）：

```
errors  ←  naming  ←  paths  ←  run  ←  runs
   ↑          ↑         ↑        ↑  ↖
fileio ───────┴─────────┘        │   perf
   ↑                             │
logs  ───────────────────────────┘
```

## 2. 工作区

工作区是平台所有文件的根，以标记文件 `odp-workspace.yaml` 识别（[ADR 0005](adr/0005-workspace-marker.md)）。
仓库根目录就是工作区。工作区里的每个区域都登记在区域表 `paths.AREAS` 里（[ADR 0012](adr/0012-reset-and-trash.md)），
`odp init` 按这张表补齐，`odp reset` 只清理登记为可清理的区域：

| 区域 | 内容 | 可清理 | 按数据集分目录 | 进 git |
| --- | --- | --- | --- | --- |
| `odp-workspace.yaml` | 标记文件兼工作区配置（受保护，不是区域） | 否 | — | 是 |
| `runs/` | 运行记录与产物：`runs/<数据集>/<阶段>/<运行编号>/` | 是 | 是 | 否 |
| `.odp/` | 平台元数据：操作历史 `history.jsonl`、回收区 `trash/`（受保护） | 否 | 否 | 否 |
| `configs/` | 人写的配置：数据集配置 `datasets/<名称>.yaml`（受保护） | 否 | 否 | 是 |
| `data/raw/` | 原始数据：`data/raw/<来源目录>/`（受保护，永不清理） | 否 | 是 | 否 |
| `data/processed/` | 数据处理结果：`data/processed/<数据集>/` 下的样本清单与转换输出 | 是 | 是 | 否 |
| `cache/` | 缓存：文件哈希 `hashes.sqlite`、检查结论 `checks.sqlite`；删了只会变慢 | 是 | 否 | 否 |
| `models/pretrained/` | 预训练权重：从外面下载来的输入 | 否 | 否 | 是 |
| `mlflow/` | 本地 MLflow：`mlflow.db` 与 `artifacts/`；方便浏览的视图，不是事实来源 | 是 | 否 | 否 |

代码中一律通过 `odplatform.common.paths` 取得路径（`area_dir()`、`runs_dir()` 等），不自己拼接。
新的生成区：先在 `AREAS` 登记，再加进 `.gitignore`，然后才能写入。

## 3. 错误与退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 用户能处理的错误（`OdpError`），只显示“错误：……”“提示：……” |
| 2 | 命令用法错误 |
| 130 | 用户中断（Ctrl+C） |

## 4. 运行记录

| 文件 | 内容 |
| --- | --- |
| `run.json` | 身份与结局：引用、阶段、数据集、命令、状态、时间、代码版本、环境、输入、摘要、错误 |
| `run.log` | 本次运行的完整日志 |
| `config.yaml` | 实际生效的配置（有配置时） |
| `perf.jsonl` | 计时记录（有计时时），结束时汇总进 `run.json` 的 `summary.perf` |

## 5. 清理与回收区

```
odp reset --dataset helmet          dry-run：列出将要处理的每一项、文件数、大小
        │  加 --yes
        ▼
build_plan        候选项只来自可清理区域（白名单），逐项检查受保护路径（第二道防线）
        │
        ▼
move_to_trash     ① 写清单 manifest.json   ② 逐项改名移入 .odp/trash/<编号>/files/
        │         出错或 Ctrl+C：按清单放回原处（回滚）
        ▼
odp trash list / restore / empty    查看；恢复（合并，同名不覆盖）；永久删除（默认 dry-run）
```

模块 `odplatform.reset` 里按职责分文件（[ADR 0012](adr/0012-reset-and-trash.md)）：

| 文件 | 回答的问题 | 依赖 |
| --- | --- | --- |
| `plan.py` | 清理会动哪些东西（dry-run，只读不写） | `errors` |
| `trash.py` | 回收区里的一批是什么样子：目录布局、清单读写、查看、查找、搬动 | `plan`、`history` |
| `clean.py` | 怎样按计划移入回收区，出错时怎样回滚 | `plan`、`trash`、`history`、`errors` |
| `restore.py` | 怎样放回原处、与新内容合并 | `trash`、`history`、`errors` |
| `empty.py` | 怎样永久删除较早的批次（整个模块里唯一真正删除用户内容的地方） | `trash`、`history`、`errors` |
| `history.py` | 操作历史怎么记 | 基础层 |
| `errors.py` | 属于整个模块的错误 | 基础层 |

三种操作 `clean`、`restore`、`empty` 互不依赖；内容在工作区和回收区之间的每一次搬动都走 `trash.move_entry`。
命令行 `cli/reset_cmd.py`（`odp reset`）与 `cli/trash_cmd.py`（`odp trash`）各占一个文件。

- 清理、恢复、清空不是运行，记录追加到 `.odp/history.jsonl`，每行包含时间、用户、动作、命令、范围、结果。
- 回收区批次的状态：`moving`（正在移入；停在这里说明进程被强制结束）、`done`（已移入）、`partial`（恢复过，有冲突项留下）。

## 6. 数据模块

```
odplatform.data
├── core/        核心：统一表示与划分结果（model）、任务类型（tasks）、图片信息与 EXIF（image）、样本清单与划分的读写（manifest）、
│                数据集配置（config）、分层指纹（fingerprints）、数据集版本（version）、错误；也是对外公开的部分
├── convert/     格式转换：读取器表与写出器表（registry）、自动扫描（scan）、readers/、writers/、转换服务（service）、导出训练格式（export）
├── split/       划分：划分方法表（registry）、methods/、比例与稳定数值（ratios）、划分服务（service）
├── validate/    质检：快照（snapshot）、问题与报告（report）、检查项表（registry）、checks/、执行器（runner）、
│                结论缓存（cache）、清洗（clean）
└── pipeline.py  编排：odp data prepare / check；只有命令行调用它
```

- 统一表示：绝对像素，左上与右下两个角点，从 0 起算，规范到 0.01 像素，显示方向（[ADR 0013](adr/0013-unified-representation.md)）。
- 功能子包只依赖 `data.core`，彼此不互相依赖；`data.core` 不依赖任何功能子包；`pipeline.py` 依赖功能子包，只有命令行调用它。
  由 `tests/test_architecture.py` 检查。
- 任务类型写在数据集配置的 `task` 里：detect、segment、obb、pose。读取时标注里有什么读什么，写出训练格式时按任务写。
- 原始数据放在 `data/raw/<来源目录>/` 下，里面怎么摆都可以：`convert/scan.py` 找出图片、算出样本身份、配好标注，分不清时报错。
  图片散在各处时，转换服务按身份整理进 `data/processed/<数据集>/source/`（硬链接）。
- 读取器与写出器用注册表登记，一种格式一个文件（[ADR 0014](adr/0014-registry.md)）。写出时用下面的标准位置，读取时不要求：

| 格式 | 读取 | 写出 | 图片 | 标注 |
| --- | --- | --- | --- | --- |
| VOC | 是 | 是 | `JPEGImages/` | `Annotations/*.xml`，从 1 起算 |
| YOLO | 是 | 是 | `images/` | `labels/*.txt` 与 `classes.txt`（读取时也认 `data.yaml`、`*.names`），中心点加宽高的比例；四种任务都写得下 |
| COCO | 是 | 是 | `images/` | `annotations.json`，左上角加宽高；轮廓、关键点也写得下 |
| LabelMe | 是 | 否 | 与标注同目录 | 每张图一个 JSON，矩形读成框，多边形读成轮廓 |

- `odp data new` 生成数据集配置初稿；`odp data convert` 写出样本清单与目标格式，记录为一次 `data` 阶段的运行。

### 划分与数据集版本（D3）

- 划分方法：hash（默认，新增数据不影响老样本）、random（对照）、group（同组同份）、stratified（迭代分层），
  参数写在函数签名里，配置按签名校验（[ADR 0015](adr/0015-stable-split.md)）。
- 分层指纹：原始、数据集、划分、处理；版本目录 `data/processed/<数据集>/<处理指纹前 12 位>/`，
  内含 `dataset.json`、`manifest.jsonl`、`split.json`、`export/yolo/`（[ADR 0016](adr/0016-fingerprints-and-versions.md)）。
- `data.yaml` 只由程序生成（[ADR 0017](adr/0017-data-yaml-and-pipeline.md)）。
- 命令：`odp data prepare`（生成或复用版本，记录为一次运行）、`odp data list`、`odp data verify [--deep]`。

### 质检（D4）

- 流程：读取 → 前置质检 → 清洗 → 划分 → 导出 → 后置质检 → 生成版本（[ADR 0018](adr/0018-validation-gates.md)）。
- 检查项：boxes、classes、labels（轻，前置）；readable（重，前置）；duplicates（重，前置与后置）；coverage、yaml_valid（轻，后置）。
- 注册表第三版：附加信息、按配置挑选（停用须写原因）、聚合执行、隔离导入、配置与代码对账。
- 只读快照与生成器；文件哈希缓存与检查结论缓存放在 `cache/`（[ADR 0019](adr/0019-snapshot-and-caches.md)）。
- 只检测一部分类别：配置的 `detect` 在读取时生效，不检测的类别不再往下传；后面的每一步只读 `cfg.classes`。背景图用 `split.max_background` 限制，只作用于 train。
- 命令：`odp data check [--light]`、`odp registry list / scaffold / check`。

### 训练与模型归档（D5）

```
odplatform.train
├── recipe.py     训练配方：dataset、trainer、framework、tracking 四段；数据集锁定成具体版本
├── overrides.py  三层合并：框架默认值 → 配方 → --set，覆盖项逐条记录
├── registry.py   训练器表 TRAINERS 与训练器约定（defaults、preflight、train）
├── trainers/     demo（不训练）、yolo.py（ultralytics，可选依赖组 train）
├── metrics.py    每轮指标 metrics.csv
├── tracking.py   本地 MLflow，出错只告警
└── service.py    预检、训练、复现；成功后写模型说明
odplatform.models
├── card.py       模型说明 model.json
└── catalog.py    列出、查找、别名、核对权重
```

- 训练读取数据集版本只通过 `data.core`；`models` 只依赖基础层。由 `tests/test_architecture.py` 检查。
- 训练运行目录：`config.yaml`、`metrics.csv`、`data/`（导出目录的硬链接副本）、`framework/`（框架的原始产物）、`model.json`。
- 命令：`odp train check / run / rerun / ui`、`odp model list / show / alias`。
- ADR：[0020](adr/0020-train-recipe.md)、[0021](adr/0021-trainers-and-preflight.md)、[0022](adr/0022-local-mlflow.md)、[0023](adr/0023-model-is-a-run.md)。

### 评估（D6）

```
odplatform.models
├── prediction.py   统一的预测结果 Detection
├── predictor.py    预测器表 PREDICTORS 与约定 predict(images)
└── predictors/     demo（按标注模拟一个会犯错的模型）、yolo.py（ultralytics）
odplatform.eval
├── metrics.py      按 COCO 定义计算：匹配、AP、mAP、按大小、混淆矩阵
├── gate.py         评估前的关口：权重、数据集版本、类别表；用别的数据统计重叠
├── service.py      评估流程：预测边算边写，可比较指纹
├── compare.py      只比较可比较指纹相同的评估
├── analysis.py     错误分析；每类推理阈值
└── errors.py       odp eval errors：统计与样例图
odplatform.common
├── runs.py         新增来源追溯 lineage、latest_run
└── draw.py         在图片上画框和中文标签
```

- 评估运行目录：`config.yaml`（评估参数）、`predictions.jsonl`、`metrics.json`、`errors/`。
- 评估不依赖训练模块，由架构测试检查；指标与 pycocotools 的对照测试在 `tests/eval/test_against_pycocotools.py`。
- 命令：`odp eval run / compare / errors`、`odp runs show --lineage`、`odp runs latest`。
- ADR：[0024](adr/0024-coco-metrics.md)、[0025](adr/0025-eval-gate-and-comparable.md)、[0026](adr/0026-predictors-and-error-analysis.md)。

### 模型导出与加速后端（D7）

```
odplatform.models
├── exporter.py     导出器表 EXPORTERS 与约定 export(out)；run_export、check_export
├── exporters/      onnx.py（Ultralytics 导出 ONNX）、tensorrt.py（编译引擎，需要 NVIDIA 显卡）
├── yolo_io.py      YOLO 的前处理与后处理：等比缩放填充、解码、按类别 NMS、坐标还原（只依赖 numpy、Pillow）
├── predictors/     新增 onnx.py（onnxruntime，不需要 PyTorch）、tensorrt.py（核对编译时的环境）
├── gpu.py          显卡与 TensorRT 的运行环境
└── bench.py        用 D0 的 benchmark 比较各后端
```

- 导出结果放在训练运行的 `exports/`，记进模型说明的 `exports`；导出后核对，结果写进导出记录。
- 可选依赖组：`export`（导出）、`onnx`（只运行 ONNX）、`tensorrt`（有 NVIDIA 显卡时）。
- 命令：`odp model export`、`odp model bench`；评估时 `--predictor onnx` 换后端。
- ONNX 后端不导入 PyTorch、Ultralytics，由架构测试检查。
- ADR：[0027](adr/0027-model-export.md)、[0028](adr/0028-onnx-backend-without-torch.md)。

### 推理（D8）

```
odplatform.infer
├── frames.py      帧 Frame 与帧源表 FRAME_SOURCES；open_source
├── sources/       files.py（image、folder）、video.py（video）、live.py（camera、rtsp，断线重连）
├── draw.py        绘制：中文标签、统一配色、随尺寸缩放、标签避让、文字缓存
├── output.py      输出表 OUTPUTS 与约定 write / close；open_output
├── outputs/       files.py（json、images）、screen.py（video、window）
├── config.py      推理配置 configs/infer/；阈值从模型说明读
├── service.py     准备推理；最朴素的串行循环，分段计时
├── queues.py      有上限的队列：实时丢最旧的，离线就等
└── pipeline.py    多线程流水线：四个阶段各一个线程，错误必须传出来
```

- 推理运行目录：`config.yaml`（实际用的后端与阈值）、`perf.jsonl`（分段计时）、`detections.jsonl`、`frames/` 或 `output.mp4`。
- 可选依赖组 `infer`：OpenCV（视频、摄像头、网络流、保存视频、窗口显示）。
- 推理只依赖基础层、`data.core` 与模型归档，由架构测试检查。
- 命令：`odp infer run <配置> [--threads/--serial]`。
- ADR：[0029](adr/0029-frame-sources-and-outputs.md)、[0030](adr/0030-inference-pipeline.md)。

### 应用：桌面端（D9）

```
apps/desktop/                 uv 工作区的成员（发布名 odp-desktop，命令 odp-desktop）
├── pyproject.toml            依赖 odplatform（工作区）和 PySide6
├── src/odp_desktop/
│   ├── app.py                启动：日志 → 主题 → 找工作区 → 主窗口
│   ├── main_window.py        主窗口：设置栏、画面、状态、告警记录、日志、状态栏
│   ├── session.py            一次检测：拼推理配置、后台线程、桌面端输出 desktop、重连提示
│   ├── alarms.py             告警：连续 N 帧、冷却时间（纯逻辑）
│   ├── catalog.py            模型列表（只读模型说明）与后端
│   ├── sources.py            输入源 → 推理配置的 source 段；找相机
│   ├── settings.py           设置：var/desktop/settings.json
│   ├── workspace.py          找工作区，找不到时让使用者选
│   ├── workers.py            后台任务
│   ├── theme.py、style.qss   深色主题
│   └── widgets/              标题栏、面板、画面、日志面板、设置栏
└── tests/                    offscreen 下运行；没装桌面端时跳过
```

- 核心库的改动：登记 `var/` 区域（受保护）；`run_pipeline` 新增可选的外部停止信号 `stop`。
- 架构测试：核心库不导入任何应用和界面库；桌面端只导入需求文档第 6 节列出的核心库模块。
- ADR：[0031](adr/0031-apps-are-core-users.md)、[0032](adr/0032-monorepo-uv-workspace.md)。

### 应用：Web 端（D9）

```
apps/api/                     uv 工作区的成员（发布名 odp-api，命令 odp-api）
├── pyproject.toml            依赖 odplatform（工作区）、FastAPI、uvicorn、python-multipart
├── src/odp_api/
│   ├── app.py                启动：参数、日志、应用；odp-api openapi 生成接口文档
│   ├── routes.py             接口：取参数、调用、组装响应
│   ├── detector.py           检测器：模型只加载一次，预测加锁串行
│   ├── records.py            存原图 → 检测 → 存画好的图 → 写历史（单图与批量共用）
│   ├── batches.py            批量：多张图或 zip，一个工作线程、有上限的队列
│   ├── history.py            筛选、按天或按周统计、CSV
│   ├── catalog.py            模型列表（只读模型说明）与后端
│   ├── db.py                 SQLite var/api/app.db：表结构版本与迁移
│   ├── storage.py            上传检查、按日期存图、文件名由程序生成
│   ├── limits.py、errors.py  请求体上限；出错响应 {message, hint}
│   └── state.py、schemas.py  运行状态；接口格式（生成前端类型的来源）
└── tests/                    TestClient + demo 模型；没装 Web 后端时跳过
apps/web/                     Node 项目（Vite + Vue 3 + TypeScript），不是 uv 工作区成员
├── openapi.json、src/api/schema.d.ts   由后端生成并提交
├── src/api/client.ts         访问后端的唯一入口
├── src/pages/                检测、批量、历史（含详情）、统计、模型
└── tests/                    Vitest
```

- 核心库的改动：`common.fileio.atomic_write_bytes`。
- 架构测试：Web 后端只导入列出的核心库模块，不导入命令行、桌面端、PySide6 与推理框架；核心库不导入任何应用、界面库与 Web 框架（修正了原先查不到任何东西的检查）。
- 持续集成：只装核心库、装全部应用、前端（生成结果核对、类型检查、测试、构建）三种环境。
- ADR：[0033](adr/0033-web-api-contract-and-history.md)。

## 部署（D10）

```
deploy/Dockerfile     一份文件、多个目标；构建上下文是仓库根目录
  uv                  固定版本的 uv（只拷二进制）
  web-build           Node：npm ci、npm run build → dist/
  base                python:3.12-slim：tzdata、Noto CJK 字体、账号 odp；TZ、ODP_FONT、ODP_HOME=/workspace
  py-build            base + uv：先拷依赖声明（依赖层），再拷代码
  api-build           uv sync --locked --no-editable --package odp-api（不装 PySide6）
  cli-build           uv sync --locked --no-editable（只装核心库，可选组由构建参数决定）
  test                uv sync --locked --all-packages；以 odp 账号跑三道检查（与持续集成 apps 任务相同）
  cli                 base + /opt/venv + OpenCV 的系统库；入口 odp
  web（默认）          base + /opt/venv + dist/；odp-api 单进程，监听 0.0.0.0:8000；健康检查 /api/v1/health
compose.yaml          web（端口默认只绑宿主机 127.0.0.1、自动重启）与 cli（profile，只在 run 时用），共用 ODP_WORKSPACE
deploy/compose.gpu.yaml  叠加文件：cli 装训练框架、申请 GPU
deploy/smoke.py       冒烟测试（只用标准库）
```

- 镜像里没有工作区：工作区目录挂到 `/workspace`，区域表、受保护区域等规则照旧（ADR 0005、0012）。
- 核心库的改动：`common.run` 设置了 `ODP_CODE_COMMIT`、`ODP_CODE_LOCK` 时以它们为准记录代码版本（镜像里没有 `.git`）。
- Web 端新增 `odp-api backup`、`odp-api restore`（`odp_api/backup.py`）；接口与接口文档不变。`odp-api` 声明了自己的 `onnx` 组。
- 测试：`tests/test_deploy_files.py`（部署文件的一致性，不需要 Docker）；持续集成新增 `docker` 任务（test 目标、镜像构建、冒烟测试、备份与恢复演练）。
- ADR：[0034](adr/0034-single-host-containers.md)。
