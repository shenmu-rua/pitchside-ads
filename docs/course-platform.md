# 课程通用视觉平台

通用视觉平台：把“数据接入 → 质检 → 划分 → 训练 → 评估 → 推理”这条链路做成可复现、可追溯、可扩展的工程。
第一个落地的任务是目标检测。

## 环境要求

- [uv](https://docs.astral.sh/uv/)：管理 Python 版本、虚拟环境和依赖。不需要手动安装 Python，uv 会按 `.python-version` 准备 3.12。
- git

## 快速开始

```bash
git clone <仓库地址> pitchside-ads
cd pitchside-ads
uv sync                      # 按 uv.lock 创建 .venv 并安装全部依赖（含开发依赖）
uv run pitchside --version         # 输出：pitchside 0.9.0
uv run pitchside init              # 补齐工作区（创建 runs/、.pitchside/、configs/、data/），并记录一次运行
uv run pitchside runs list         # 查看运行记录
```

## 日常命令

| 做什么 | 命令 |
| --- | --- |
| 查看命令帮助 | `uv run pitchside --help` |
| 创建或补齐工作区 | `uv run pitchside init [目录]` |
| 查看运行记录 | `uv run pitchside runs list`、`uv run pitchside runs show <运行编号>` |
| 生成数据集配置初稿 | 先把数据放进 `data/raw/<名称>/`（里面怎么摆都可以），再执行 `uv run pitchside data new <名称> --format <格式>` |
| 转换数据格式 | `uv run pitchside data convert <名称> --to <格式>` |
| 准备数据集版本（划分、导出、记录来历） | `uv run pitchside data prepare <名称>` |
| 查看、核对数据集版本 | `uv run pitchside data list <名称>`、`uv run pitchside data verify <名称> [--deep]` |
| 数据质检（不生成版本） | `uv run pitchside data check <名称> [--light]` |
| 只检测一部分类别 | 在数据集配置里写 `detect: [类别, …]`，再执行 `uv run pitchside data prepare <名称>` |
| 查看注册表、生成配置模板、配置对账 | `uv run pitchside registry list [表]`、`scaffold <表>`、`check <数据集>` |
| 安装真实训练需要的依赖（Ultralytics、MLflow） | `uv sync --extra train` |
| 训练前预检、训练、复现 | `uv run pitchside train check <配方>`、`run <配方> [--set 键=值]`、`rerun <运行>` |
| 本地 MLflow 界面 | `uv run pitchside train ui` |
| 列出、查看模型，设别名 | `uv run pitchside model list [--sort mAP50]`、`show <模型>`、`alias <模型> <别名>` |
| 评估模型、比较评估、错误分析 | `uv run pitchside eval run <模型>`、`compare [--dataset 数据集]`、`errors <评估> [--apply-thresholds]` |
| 追溯来源；某数据集最近一次成功的运行 | `uv run pitchside runs show <运行> --lineage`、`uv run pitchside runs latest <数据集> --stage train` |
| 导出模型（需要 `uv sync --extra export`） | `uv run pitchside model export <模型> --format onnx` |
| 用导出的模型评估；比较各后端的速度 | `uv run pitchside eval run <模型> --predictor onnx`、`uv run pitchside model bench <模型> --backends ultralytics,onnx` |
| 推理（读视频要 `uv sync --extra infer`） | `uv run pitchside infer run <推理配置> [--threads/--serial]` |
| 桌面端（现场实时检测，先 `uv sync --all-packages`） | `uv run pitchside-desktop` |
| Web 端（浏览器里上传检测、历史与统计，见下一节） | `uv run pitchside-api --web apps/web/dist` |
| 备份、恢复 Web 端的数据（数据库与图片） | `uv run pitchside-api backup -o <目录>`、`uv run pitchside-api restore <备份> [--yes]` |
| 用 Docker 部署（见“用 Docker 部署”一节） | `docker compose up -d --build`、`docker compose run --rm cli <子命令>` |
| 清理生成物（默认只演练） | `uv run pitchside reset --dataset <名称>`、`uv run pitchside reset --all`；确认后加 `--yes` |
| 回收区 | `uv run pitchside trash list`、`uv run pitchside trash restore <编号>`、`uv run pitchside trash empty [--older-than 天数] [--yes]` |
| 显示更多 / 更少过程信息 | `uv run pitchside -v ...` / `uv run pitchside -q ...` |
| 运行测试 | `uv run pytest` |
| 代码检查 / 格式化 | `uv run ruff check` / `uv run ruff format` |
| 添加依赖 | `uv add <包名>`（开发依赖加 `--dev`） |

## Web 端（D9）

```bash
uv sync --all-packages                 # 或只装 Web 后端：uv sync --package pitchside-api（不装 PySide6）
cd apps/web && npm ci && npm run build && cd ../..
uv run pitchside-api --web apps/web/dist     # 打开 http://127.0.0.1:8000 ；接口文档 http://127.0.0.1:8000/api/v1/docs
```

默认只监听本机（没有登录，NG-03）；要让内网其他电脑访问，部署者明确加 `--host 0.0.0.0`。数据库和上传的图片在 `var/api/`，`pitchside reset` 不碰它们。
开发前端时另开一个终端在 `apps/web` 里执行 `npm run dev`（把 `/api` 转给 8000 端口的后端）。详见 `apps/api/README.md`、`apps/web/README.md`。

## 用 Docker 部署（D10）

一台装了 Docker（Linux 上 Docker Engine 24 以上与 Compose v2；Windows、macOS 用 Docker Desktop）的机器，在仓库根目录：

```bash
cp deploy/env.example .env               # 改 PITCHSIDE_WORKSPACE 等几项；Linux 上把 PITCHSIDE_UID、PITCHSIDE_GID 改成 id -u、id -g 的结果
mkdir -p ../pitchside-workspace ../pitchside-backups # 先建好目录，否则 Docker 会以 root 身份建，容器里的账号写不进去
docker compose run --rm cli init         # 第一次：在工作区目录里建好工作区
docker compose up -d --build             # 构建并启动 Web 端：http://127.0.0.1:8000
docker compose ps                        # 状态是 healthy 就好了
```

- 镜像里只有代码和依赖，工作区在 `PITCHSIDE_WORKSPACE` 指的目录里：数据、模型、运行记录、Web 端的数据库与图片都在那里，重建镜像不丢。
- 端口默认只对本机开放（Web 端没有登录，NG-03）；要让内网访问，在 `.env` 里明确改成 `PITCHSIDE_BIND=0.0.0.0`。
- 命令行：`docker compose run --rm cli data prepare helmet`，与 Web 端共用同一个工作区。GPU 训练：
  `docker compose -f compose.yaml -f deploy/compose.gpu.yaml run --rm cli train run <配方>`（需要 NVIDIA Container Toolkit）。
- 运行记录要追溯到代码版本：构建时传入提交号 `PITCHSIDE_CODE_COMMIT=$(git rev-parse --short HEAD) docker compose build`
  （PowerShell：`$env:PITCHSIDE_CODE_COMMIT = git rev-parse --short HEAD`）。
- 备份：`docker compose exec web pitchside-api backup -o /backups`（写到 `PITCHSIDE_BACKUP_DIR`）。恢复只做到新的工作区：
  `docker compose down`，把 `.env` 的 `PITCHSIDE_WORKSPACE` 改成一个新建的空目录，`docker compose run --rm cli init`，
  再 `docker compose run --rm web pitchside-api restore /backups/<备份目录>`，核对无误后加 `--yes`，最后 `docker compose up -d`。
- 升级：`git pull` 之后 `docker compose up -d --build`。数据库结构比程序新时 pitchside-api 拒绝启动，回退镜像前先确认。
- 验收与排查：`python deploy/smoke.py`（有模型时加 `--require-model --expect-tz Asia/Shanghai`）；`docker compose logs web`。
- 离线交付：`docker save pitchside-web:<版本> pitchside-cli:<版本> -o pitchside-<版本>.tar`，再 `sha256sum` 一份校验值；
  在断网机器上 `docker load -i` 之后照上面的步骤启动（不加 `--build`）。
- 工作区放在本机磁盘上，不要放 NFS、SMB（SQLite 的 WAL 需要本机文件系统）。国内构建慢时用 `HTTP_PROXY`、`HTTPS_PROXY` 构建参数，
  apt、npm 可以用 `APT_MIRROR`、`NPM_REGISTRY` 换源；不要换 PyPI 源（锁文件里记的是 pypi.org，`--locked` 会失败）。

需求见 `docs/requirements/D10-deploy.md`，决定见 ADR 0034。

不要用 `pip install` 或 `uv pip install` 装依赖：它们只改当前电脑上的 `.venv`，不会写进 `pyproject.toml` 和 `uv.lock`。

## 目录结构

```
pitchside-ads/
├── pitchside-workspace.yaml   工作区标记文件：仓库根目录就是工作区
├── src/pitchside_ads/      平台代码
│   ├── cli/             命令行：根命令与子命令
│   ├── reset/           功能模块：清理与回收区
│   ├── data/            功能模块：数据（core 核心、convert 转换、split 划分、validate 质检、pipeline 编排）
│   ├── train/           功能模块：训练（配方、训练器、每轮指标、MLflow）
│   ├── models/          功能模块：模型归档（模型说明、目录、预测器、导出器）
│   ├── eval/            功能模块：评估（指标、关口、比较、错误分析）
│   ├── infer/           功能模块：推理（帧源、绘制、输出、串行循环、多线程流水线）
│   └── common/          基础层：错误、路径、命名、读写、日志、运行记录、查询、计时
├── apps/
│   ├── desktop/         桌面端（PySide6）：uv 工作区的成员，只调用核心库
│   ├── api/             Web 后端（FastAPI）：uv 工作区的成员，只调用核心库
│   └── web/             Web 前端（Vue 3 + TypeScript）：Node 项目
├── deploy/              部署（D10）：Dockerfile、GPU 叠加文件、env.example、冒烟测试
├── compose.yaml         单机部署的编排：Web 端与命令行
├── tests/               测试（tests/common/ 基础层，tests/reset/ 清理功能，tests/data/ 数据模块）
├── docs/                需求、架构说明、架构决策记录（ADR）
├── pyproject.toml       项目配置：依赖、命令入口、ruff 与 pytest 设置
├── uv.lock              依赖的精确版本，必须提交
├── AGENTS.md            开发规则（人和 AI 编程助手都要遵守）
└── CHANGELOG.md         变更日志
```

运行时生成、不进 git：`runs/`（运行记录，可清理）、`.pitchside/`（操作历史与回收区，永不清理）、
`data/raw/`（原始数据，永不清理）、`data/processed/`（处理结果，可清理）、`cache/`（缓存，删了只会变慢）、`models/pretrained/`（预训练权重，永不清理）、`mlflow/`（本地 MLflow）。人写的数据集配置在 `configs/datasets/`，进 git。
工作区里的区域登记在 `src/pitchside_ads/common/paths.py` 的 `AREAS` 中。

## 开发规则

常用命令、工程约束和提交前检查见 [AGENTS.md](../AGENTS.md)。
