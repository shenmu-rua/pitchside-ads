# D10 单机容器化交付：Web 端与命令行的镜像、编排、验证与运维——任务需求说明

| 项 | 内容 |
| --- | --- |
| 文档编号 | REQ-D10 |
| 版本 | 1.0 |
| 状态 | 已批准 |
| 编写 / 审核 / 批准 | 架构组 / 各开发团队 / 产品方 |
| 实施方式 | 可借助编程智能体实施；本文件即实施依据，第 13 节给出里程碑划分与提示词模板 |
| 依赖 | D9（标签 `d9-web`）：Web 端与 uv 工作区已经就位 |
| 基线标签 | `d10`；里程碑标签 `d10-m1` … `d10-m5` |
| 设计决策 | ADR 0034（单机容器化交付）；沿用 ADR 0005（工作区）、0010（运行记录）、0032（uv 工作区）、0033（Web 端） |
| 对应 SRS | FR-DEPLOY-01～06；NG-03；NG-04；A-04；NFR-TRACE-01 |

## 1. 背景

D9 之后，Web 端要在一台服务器上长期跑起来，命令行要在研发、测试、评审各方的电脑上复现同一个结果。眼下这两件事都要手工装环境：

- 部署 Web 端：装 uv 和 Node 20，`npm ci && npm run build`，设 `PITCHSIDE_HOME`，再 `pitchside-api --web apps/web/dist`；服务退出后没人把它拉起来；
- 复现结果：交付验收要求在干净环境里照 README 复现主要指标，而“干净环境”在每台电脑上各不相同；
- 测真实模型的速度：参考机上的 CUDA、PyTorch、Ultralytics 版本要固定下来，测出的数字才能对得上。

SRS 的干系人表里有“运维人员：部署 Web 服务，部署简单、依赖明确”。D10 做的是**单机**容器化交付：一台机器、一个工作区、一个 Web 服务，
用镜像把“依赖明确”落到实处。容器编排、自动扩缩容、灰度发布属于生产级模型服务，不在本期范围内（NG-04）。

## 2. 目标

1. 运维人员在一台装了 Docker 的机器上，复制一份 `.env`、执行一条命令，就能起好 Web 端；异常退出后自动重启。
2. 镜像里只有代码和依赖，没有工作区：数据、模型、历史记录都在挂进来的工作区里，换镜像不丢数据。
3. 镜像与宿主机的检测结果一致：时区、中文字体在镜像里固定下来；同一张图，容器里的 Web 端与命令行逐框相同、画好的图逐像素相同。
4. 容器里的运行同样可追溯：运行记录能查到镜像构建时的代码提交与锁文件。
5. 镜像本身经过测试：容器里以非 root 账号执行格式检查、静态检查与测试；起好的服务有冒烟测试；持续集成里两者都跑。
6. Web 端的数据能在线备份、能恢复到新的工作区。

## 3. 范围

**包含**：一份多阶段 `deploy/Dockerfile`（目标 `web`、`cli`、`test`）；`.dockerignore`；仓库根目录的 `compose.yaml` 与 `deploy/env.example`；
GPU 训练用的叠加文件 `deploy/compose.gpu.yaml`；冒烟测试 `deploy/smoke.py`；`pitchside-api backup`、`pitchside-api restore`；
运行记录读取构建时写入的代码版本（核心库 `common.run`）；持续集成的 `docker` 任务；ADR 0034。

**不包含**：

- 桌面端进容器：桌面端是 PySide6 界面加 USB 或网络相机，跑在 Windows 工控机上，现场端需要的是 Windows 安装程序与开机自启（MRS-11 SITE-F10、F13），不是容器；
- 容器编排、自动扩缩容、灰度发布、多机部署（NG-04）；
- 登录、权限、HTTPS（NG-03；企业版见 MRS-12）：镜像默认只把端口映射到宿主机的 127.0.0.1；
- 多个 uvicorn 工作进程或多个 Web 副本：检测器、批量任务都在一个进程里，数据库是 SQLite（ADR 0033）；
- 发布到镜像仓库（TBD-D1）、Windows 容器、ARM 设备的性能验证。

## 4. 使用者与使用环境

| 使用者 | 做什么 | 对设计的影响 |
| --- | --- | --- |
| 运维人员 | 在内网服务器上部署、升级、备份 Web 端 | 一份 `.env` 写清全部可改项；`docker compose up -d`；健康检查；自动重启 |
| 算法工程师 | 在同一个工作区里用命令行准备数据、训练、评估 | `docker compose run --rm cli <子命令>`；GPU 训练用叠加文件 |
| 评审与测试人员 | 复现交付报告里的结果 | 镜像按锁文件构建；运行记录写明镜像的代码提交 |
| 持续集成 | 每次提交构建镜像并验证 | `--target test` 在容器里跑全部测试；冒烟测试只用标准库 |

| 环境 | 要求 |
| --- | --- |
| Linux 服务器 | Docker Engine 24 以上与 Compose v2；GPU 训练另需 NVIDIA 驱动与 NVIDIA Container Toolkit |
| Windows、macOS | Docker Desktop（WSL 2 后端）；只用于开发与演示，不承诺 GPU |
| 网络 | 构建镜像时需要联网（或经代理）；运行时不需要 |

## 5. 功能需求

级别：必须（M）、应当（S）、可以（C）。

| 编号 | 级别 | 需求 | SRS |
| --- | --- | --- | --- |
| FR-DP1 | M | **范围**：只做单机交付，Web 端与命令行进容器，桌面端不进；容器编排、扩缩容、灰度、多机部署不做（NG-04）；决定与备选方案写进 ADR 0034 | NG-04、A-04 |
| FR-DP2 | M | **一份多阶段 Dockerfile**（`deploy/Dockerfile`，构建上下文是仓库根目录）：目标 `web`、`cli`、`test`；基础镜像、uv、Node 的版本写全，不用 `latest`；Python 小版本与 `.python-version` 一致；Python 依赖一律 `uv sync --locked`，前端一律 `npm ci`；不出现 `pip install` | FR-DEPLOY-01 |
| FR-DP3 | M | **Web 镜像**（目标 `web`）：只装 `pitchside-api` 及其依赖（不装 PySide6、不装训练框架）；可选依赖组由构建参数 `PITCHSIDE_API_EXTRAS` 决定（默认 `onnx`）；前端构建结果由后端一并提供；监听 `0.0.0.0:8000`，单进程；非 root 运行；`HEALTHCHECK` 访问 `/api/v1/health` | FR-DEPLOY-01 |
| FR-DP4 | M | **与宿主机一致的运行环境**：装 `tzdata`，`TZ` 默认 `Asia/Shanghai`、可在 `.env` 里改（统计按本地日期，ADR 0033）；装 `fonts-noto-cjk`，`PITCHSIDE_FONT` 指向它，且这个路径本身就在 `common.draw.FONT_CANDIDATES` 里；`LANG=C.UTF-8` | FR-DEPLOY-02 |
| FR-DP5 | M | **工作区与镜像分离**：镜像里没有工作区，`PITCHSIDE_HOME=/workspace` 由挂载提供；`.dockerignore` 至少排除 `.gitignore`（含 `apps/web/.gitignore`）列出的全部内容、`.git` 和 `.env` | FR-DEPLOY-02 |
| FR-DP6 | M | **编排**（`compose.yaml`）：服务 `web`；工作区目录 `PITCHSIDE_WORKSPACE` 必须在 `.env` 里明确给出（不给就报错，避免“以为在用 A，实际在用 B”）；端口默认只绑宿主机 127.0.0.1（NG-03）；`restart: unless-stopped`；`init: true`；日志轮转；容器内账号的 UID、GID 可配（与宿主机目录的属主一致） | FR-DEPLOY-03 |
| FR-DP7 | M | **命令行镜像**（目标 `cli`）：入口是 `pitchside`；可选依赖组由 `PITCHSIDE_CLI_EXTRAS` 决定（默认 `onnx infer`）；带 OpenCV 需要的系统库；`docker compose run --rm cli <子命令>` 与 Web 端共用同一个工作区；`shm_size` 足够训练的数据加载 | FR-DEPLOY-04 |
| FR-DP8 | S | **GPU 训练**：`deploy/compose.gpu.yaml` 叠加在 `compose.yaml` 之上，`cli` 装 `train export onnx infer` 组并申请全部 GPU | FR-DEPLOY-04 |
| FR-DP9 | M | **可追溯**：构建参数 `PITCHSIDE_CODE_COMMIT` 写进镜像的环境变量与 OCI 标签；锁文件随镜像放在 `/opt/pitchside/uv.lock`，`PITCHSIDE_CODE_LOCK` 指向它；核心库的运行记录在设置了这两个变量时以它们为准（`code.git_commit`、`code.lock`），不再问工作区里的 git；镜像标签等于核心库版本号 | NFR-TRACE-01 |
| FR-DP10 | M | **镜像经过测试**：目标 `test` 在与运行镜像相同的基础环境里，以非 root 账号执行与持续集成 `apps` 任务相同的格式检查、静态检查与测试（含 Web 端一致性测试、需要非 root 才能运行的那一项） | FR-DEPLOY-05 |
| FR-DP11 | M | **冒烟测试**（`deploy/smoke.py`，只用标准库）：健康检查、页面、出错格式；有模型时上传一张图、取回画好的图、检查 `created_at` 的时区与预期一致；没有模型时检查检测接口返回 503 与 `{message, hint}` | FR-DEPLOY-05 |
| FR-DP12 | M | **持续集成**新增 `docker` 任务：构建 `test` 目标；构建 `web`、`cli` 镜像；初始化工作区、启动、等待健康、冒烟测试；备份与恢复演练 | FR-DEPLOY-05 |
| FR-DP13 | S | **备份与恢复**：`pitchside-api backup -o DIR` 在服务运行时也能做出一致的备份（数据库快照、图片、`manifest.json`、`SHA256SUMS`），备份目录不能在工作区里；`pitchside-api restore SRC` 默认只检查，加 `--yes` 才执行，只恢复到还没有 Web 端数据库的工作区，不覆盖、不删除任何已有文件 | FR-DEPLOY-06 |
| FR-DP14 | S | **离线交付**：`docker save` 镜像加 `SHA256SUMS`，在断网机器上 `docker load` 后按同样的步骤启动（写进 README） | FR-DEPLOY-06 |
| FR-DP15 | M | **Web 后端的可选组**：`pitchside-api` 声明自己的 `onnx` 组（转给核心库的同名组），使 `uv sync --package pitchside-api --extra onnx` 可用。用 `--package` 安装时，uv 的 `--extra` 只认目标包自己声明的组 | FR-DEPLOY-01 |

## 6. 与核心库、Web 端的接口

| 位置 | 改动 |
| --- | --- |
| `pitchside_ads.common.run` | 新增环境变量 `PITCHSIDE_CODE_COMMIT`、`PITCHSIDE_CODE_LOCK`：设置了就以它们为准记录代码版本（`dirty` 记为 null，镜像里无从得知）；没设置时行为不变。`run.json` 的 `code` 仍然只有 `git_commit`、`dirty`、`lock` 三个键 |
| `apps/api/pyproject.toml` | 新增可选依赖组 `onnx = ["pitchside-ads[onnx]"]` |
| `pitchside_api.backup` | 新模块：备份与恢复。只用 `pitchside_api.db`、`pitchside_api.storage` 的常量与已在白名单里的 `common.paths`、`common.errors`、`common.fileio` |
| `pitchside_api.app` | 新增子命令 `backup`、`restore`；接口与接口文档不变 |

## 7. 文件清单

| 文件 | 内容 |
| --- | --- |
| `deploy/Dockerfile` | 阶段 `uv`、`web-build`（Node 构建前端）、`base`（时区、字体、账号）、`py-build`、`api-build`、`cli-build`、`test`、`cli`、`web`（默认目标） |
| `.dockerignore` | 与 `.gitignore` 对应的排除项，外加 `.git`、`.env` |
| `compose.yaml` | 服务 `web`、`cli`（profile `cli`，只在 `run` 时用） |
| `deploy/compose.gpu.yaml` | GPU 叠加文件 |
| `deploy/env.example` | 全部可改项与说明；复制成仓库根目录的 `.env`（不进 git） |
| `deploy/smoke.py` | 冒烟测试 |
| `tests/test_deploy_files.py` | 部署文件的一致性测试（不需要 Docker） |
| `tests/common/test_code_version.py` | 运行记录读取构建时写入的代码版本 |
| `apps/api/tests/test_backup.py` | 备份与恢复 |

## 8. 运行时约定

镜像里的环境变量：

| 变量 | 值 | 用途 |
| --- | --- | --- |
| `PITCHSIDE_HOME` | `/workspace` | 工作区（ADR 0005）：由挂载提供，镜像里没有 |
| `TZ` | `Asia/Shanghai`（可覆盖） | 本地时间：历史记录、统计、运行编号 |
| `PITCHSIDE_FONT` | `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` | 中文标签的字体 |
| `PITCHSIDE_CODE_COMMIT` | 构建参数 | 镜像里代码的提交号 |
| `PITCHSIDE_CODE_LOCK` | `/opt/pitchside/uv.lock` | 镜像里依赖的锁文件 |
| `XDG_CACHE_HOME`、`XDG_CONFIG_HOME`、`YOLO_CONFIG_DIR`、`MPLCONFIGDIR` | `/tmp/pitchside-*` 下 | 第三方库自己的缓存与设置：任意 UID 都能写，不进工作区 |

`.env` 里的可改项（完整说明见 `deploy/env.example`）：`PITCHSIDE_VERSION`、`PITCHSIDE_WORKSPACE`、`PITCHSIDE_BACKUP_DIR`、`PITCHSIDE_BIND`、`PITCHSIDE_PORT`、`TZ`、`PITCHSIDE_UID`、`PITCHSIDE_GID`、
`PITCHSIDE_API_EXTRAS`、`PITCHSIDE_CLI_EXTRAS`、`PITCHSIDE_CODE_COMMIT`。

## 9. 非功能需求

| 编号 | 方面 | 要求 |
| --- | --- | --- |
| NFR-DP1 | 体积 | Web 镜像（含 onnx 组）◇ ≤ 800 MB；命令行镜像（默认组）◇ ≤ 1.2 GB；GPU 镜像不设上限，记录实测值 |
| NFR-DP2 | 启动 | `docker compose up -d` 之后 ◇ 60 秒内健康检查通过（不含首次构建） |
| NFR-DP3 | 构建缓存 | 只改代码、不改依赖时，重建不重新下载依赖（依赖层与代码层分开） |
| NFR-DP4 | 安全 | 运行镜像以非 root 账号运行；镜像里没有口令、密钥与工作区数据；端口默认只对本机开放 |
| NFR-DP5 | 可用 | 进程异常退出后自动重启；`docker compose down` 时批量任务线程正常收尾（`init: true` 转发信号） |
| NFR-DP6 | 一致 | 容器里的 Web 端与命令行逐框相同、逐像素相同（`--target test` 跑一致性测试） |

带 ◇ 的数字待实测后确认。

## 10. 测试要求

- 不需要 Docker 的测试放进根目录的 `uv run pytest`：`tests/test_deploy_files.py` 读 Dockerfile、`compose.yaml`、`.dockerignore`、`env.example`，
  逐条核对第 5 节里能静态检查的要求（版本固定、`--locked`、非 root、时区、字体、监听地址、端口只绑本机、`.dockerignore` 覆盖 `.gitignore` 等）。
  每条测试带“没有空转”的自检：先确认找到了要检查的那一段。
- 需要 Docker 的验证放在 `docker build --target test` 与 `deploy/smoke.py`，由持续集成的 `docker` 任务执行。
- 备份与恢复：服务运行中备份、备份内容与哈希、备份放进工作区被拒绝、已有数据库的工作区拒绝恢复、默认只检查、哈希不符拒绝、比程序新的表结构拒绝、恢复后历史记录可查。

## 11. 验收标准

| 编号 | 前提 | 操作 | 预期 |
| --- | --- | --- | --- |
| AC-1 | 新机器，只装了 Docker | 照 README“用 Docker 部署”一节：复制 `.env`、建目录、`docker compose run --rm cli init`、`docker compose up -d --build` | `docker compose ps` 显示 healthy；浏览器打开 http://127.0.0.1:8000 能用 |
| AC-2 | AC-1 之后 | 在另一台电脑访问服务器的 8000 端口 | 访问不到（端口只绑本机）；改 `PITCHSIDE_BIND=0.0.0.0` 后能访问，日志里有 NG-03 的警告 |
| AC-3 | 工作区里已有一个推理阈值齐全的模型 | `uv run python deploy/smoke.py --require-model --expect-tz Asia/Shanghai` | 全部通过；记录的 `created_at` 带 +08:00 |
| AC-4 | 同一个工作区 | 在容器里跑 `pitchside infer run` 与 Web 端检测同一张图 | 检测结果一致；`--target test` 里的一致性测试通过 |
| AC-5 | 构建时 `PITCHSIDE_CODE_COMMIT=$(git rev-parse --short HEAD)` | `docker compose run --rm cli init` 后查看那次运行的 `run.json` | `code.git_commit` 是构建时的提交号，`code.lock` 不为空 |
| AC-6 | 任意 | `docker build -f deploy/Dockerfile --target test .` | 格式检查、静态检查与测试全部通过；非 root 账号下没有被跳过的“需要非 root”测试 |
| AC-7 | 服务运行中 | `docker compose exec web pitchside-api backup -o /backups`；在新工作区 `pitchside-api restore … --yes` | 备份目录有 `manifest.json` 与 `SHA256SUMS`；恢复后新工作区里能查到全部历史记录与图片 |
| AC-8 | 服务运行中 | `docker compose kill -s SIGKILL web` | 几秒后自动重启并重新变为 healthy；历史记录不丢 |
| AC-9 | 断网机器 | `docker load` 离线包后按 AC-1 启动 | 与联网时相同 |
| AC-10 | 全部完成 | `ruff format --check`、`ruff check`、`pytest`；前端检查；持续集成四个任务 | 全部通过 |

## 12. 运维要点（写进 README，验收时抽查）

- 宿主机目录要先建好，属主与 `PITCHSIDE_UID`、`PITCHSIDE_GID` 一致；否则 Docker 会以 root 身份自动建目录，容器里的账号写不进去。
- SQLite 用了 WAL：工作区放在本机磁盘或命名卷上，不要放在 NFS、SMB 这类网络文件系统上。
- 备份用 `pitchside-api backup`，不要在服务运行时直接复制 `app.db`：WAL 里可能还有没合并的内容。
- 升级：`git pull` 后 `docker compose up -d --build`；数据库结构比程序新时 pitchside-api 拒绝启动（ADR 0033），回退镜像前先确认表结构版本。
- 国内构建慢：apt、npm 可以用构建参数 `APT_MIRROR`、`NPM_REGISTRY` 换源；Python 依赖**不要**换 `UV_DEFAULT_INDEX`
  （锁文件里记的是 pypi.org，换了源 `--locked` 会判定锁文件过期），改用 Docker 的代理构建参数 `HTTP_PROXY`、`HTTPS_PROXY`。

## 13. 实施计划：里程碑与编程智能体的使用

每个里程碑一次提交（或几次小提交），完成后打标签，检查必须全部通过。每次对话开头把 `AGENTS.md`、本文件、ADR 0034 和这个里程碑涉及的文件交给编程智能体。

| 里程碑 | 内容 | 怎么验收 |
| --- | --- | --- |
| M1 | FR-DP1：范围与决定；本文件；ADR 0034；SRS 第 4.11 节；FR-DP2～DP5、DP15：`pitchside-api` 的 onnx 组；`.dockerignore`；Dockerfile 的 `base`、`web-build`、`api-build`、`web`；部署文件一致性测试 | 范围评审通过；`docker build --target web` 成功；`docker run` 后健康检查通过；一致性测试通过 |
| M2 | FR-DP6：`compose.yaml`、`env.example` | AC-1、AC-2 |
| M3 | FR-DP7～DP9：`cli` 目标、GPU 叠加文件；运行记录读取构建时的代码版本 | AC-5；`docker compose run --rm cli data list <数据集>` |
| M4 | FR-DP10～DP12：`test` 目标、冒烟测试、持续集成 `docker` 任务 | AC-3、AC-6；持续集成变绿 |
| M5 | FR-DP13、DP14：备份与恢复、离线交付；AGENTS.md 第 32 条、README、架构说明、CHANGELOG；核心库版本 0.9.0 | 第 11 节全部通过 |

提示词模板（按里程碑替换括号里的内容）：

```text
你在本项目仓库里工作。先读 AGENTS.md、docs/requirements/D10-deploy.md 和 docs/adr/0034-single-host-containers.md。
这次只做里程碑（M1）：（复制该里程碑的内容和第 5 节对应的需求编号）。
要求：
1. 先列出要新增和修改的文件、每个镜像阶段装什么、对应的测试清单，等我确认后再写。
2. Python 依赖只用 uv sync --locked，前端只用 npm ci；不写 pip install，不手改 uv.lock。
3. 镜像里没有工作区；工作区由 PITCHSIDE_HOME=/workspace 的挂载提供。
4. 运行镜像以非 root 账号运行；pitchside-api 只开一个进程，不加 --workers。
5. 能静态检查的要求写进 tests/test_deploy_files.py，每条测试先确认找到了要检查的内容（没有空转）。
6. 每完成一部分就跑 uv run ruff format、uv run ruff check、uv run pytest，全部通过再继续。
```

评审清单（编程智能体实施时常见的偏差）：

| 偏差 | 典型表现 | 怎么发现 |
| --- | --- | --- |
| 镜像里装依赖不按锁文件 | `pip install -r requirements.txt`、`uv pip install`、`npm install` | 一致性测试；搜索 Dockerfile |
| 把工作区打进镜像 | `COPY . /app` 之后直接 `pitchside-api`，数据库写在镜像层里 | 重建镜像后历史没了；`.dockerignore` 测试 |
| 为“性能”加多进程 | `uvicorn --workers 4`、`gunicorn -w` | 模型加载 4 次，批量任务各跑各的；测试 |
| 以 root 运行 | 没有 `USER` | 部署文件测试 |
| 时区与字体没管 | 统计在早上 8 点前归到前一天；中文标签变成方块 | 冒烟测试的时区检查；一致性测试 |
| 端口对外开放 | `ports: ["8000:8000"]` | 部署文件测试；AC-2 |
| 备份直接复制正在写的数据库 | `cp var/api/app.db …` | 代码评审；恢复演练 |
| 恢复时覆盖或删除已有数据 | 先 `rm -rf var/api` 再解压 | 恢复测试 |

## 14. 待定事项

| 编号 | 问题 | 负责人 | 期限 |
| --- | --- | --- | --- |
| TBD-D1 | 镜像是否发布到镜像仓库（自建 Harbor、云厂商的镜像仓库等）、谁有推送权限 | 架构组 | 验收之前 |
| TBD-D2 | 是否提供带 HTTPS 的反向代理示例（Caddy 或 Nginx）；与 NG-03、MRS-12 一起决定 | 产品方 | 验收之前 |
| TBD-D3 | 备份保留多久、是否异地保存；与 TBD-W2（历史图片保留期限）一起决定 | 产品方 + 架构组 | 验收之前 |
| TBD-D4 | 研发与测试环境是否统一提供 Docker，还是只作为可选项 | 产品方 | 验收之前 |
