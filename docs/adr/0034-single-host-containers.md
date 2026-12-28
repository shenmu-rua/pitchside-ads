# 0034 单机容器化交付：一份多阶段 Dockerfile，工作区挂卷，Web 端单进程

- 状态：已采纳
- 关联阶段：D10（里程碑 M1～M6，`docs/requirements/D10-deploy.md`）

## 背景
Web 端要在服务器上长期运行，命令行要在不同电脑上复现同一个结果，两件事都卡在“装环境”：uv、Node、前端构建、`PITCHSIDE_HOME`、中文字体，
每台机器各装一遍，装出来的还不一样。SRS 的 NG-04 不做的是生产级模型服务（编排、扩缩容、灰度），
而“把能运行的软件装进一个确定的环境”正是交付的一部分。另外两件事决定了镜像不能随便写：统计按服务器本地日期汇总（ADR 0033），容器默认是 UTC；
中文标签按固定路径找字体（`common.draw`），精简镜像里一个都没有。

## 决定
- **范围**：只做单机。Web 端与命令行进容器，桌面端不进（界面、相机、Windows 工控机）。编排、扩缩容、灰度、多机部署不做（NG-04）。
- **一份 Dockerfile、多个目标**：`deploy/Dockerfile` 里的 `base` 阶段装时区数据、Noto CJK 字体、非 root 账号 `pitchside`，`web`、`cli`、`test` 都从它出发：
  三个镜像的运行环境只有一个来源，`test` 测到的就是运行时的环境。前端在 Node 阶段构建，只把 `dist/` 拷进 Web 镜像。
- **依赖只从锁文件来**：`uv sync --locked`（依赖层与代码层分两步，改代码不重下依赖；`--no-editable` 装进 `/opt/venv`，运行镜像不带源码目录）；
  前端 `npm ci`。Web 镜像用 `--package pitchside-api`，不带 PySide6；可选组由构建参数决定。为此 `pitchside-api` 声明了自己的 `onnx` 组。
- **镜像里没有工作区**：`PITCHSIDE_HOME=/workspace`，由挂载提供；`compose.yaml` 要求 `.env` 明确给出 `PITCHSIDE_WORKSPACE`，不设默认值（ADR 0005 的同一个道理）。
  `.dockerignore` 覆盖 `.gitignore`：不进 git 的东西也不进镜像，由测试核对。
- **Web 端单进程**：检测器、批量任务线程、SQLite 都在一个进程里，不加 `--workers`、不开多副本。容器里监听 0.0.0.0，
  但 `compose.yaml` 默认只把端口映射到宿主机 127.0.0.1，NG-03 的“默认只让本机访问”保持不变。
- **代码版本随镜像走**：容器里没有 `.git`，工作区里的 git（如果有）也不是正在运行的代码。构建参数 `PITCHSIDE_CODE_COMMIT` 与随镜像的 `uv.lock`
  写进环境变量，`common.run` 设置了它们就以它们为准。
- **备份是应用自己的命令**：`pitchside-api backup` 用 SQLite 的在线备份接口拍快照再拷图片，整份写进临时目录后改名；
  `pitchside-api restore` 只恢复到没有数据库的工作区，不覆盖、不删除（AGENTS.md 第 16、17 条）。

## 备选方案
- 每个镜像一份 Dockerfile：重复的时区、字体、账号三份，迟早不一致。
- 把工作区打进镜像，或者给 `PITCHSIDE_WORKSPACE` 一个默认目录：重建镜像就丢数据；默认目录让人以为在用 A、实际在用 B。
- 换 PyPI 镜像源（`UV_DEFAULT_INDEX`）加速构建：锁文件里记的是 pypi.org，换源后 `--locked` 判定锁文件过期；改用构建代理。
- 容器里用 `gunicorn -w 4`：模型加载 4 次、批量队列各管各的、SQLite 多进程写；Web 端的并发瓶颈本来就在串行的预测上。
- 桌面端用 X11 转发或 noVNC 进容器：相机、显卡、声音都要额外映射，现场的实施工程师维护不了。
- Kubernetes 与 Helm：超出单机范围（NG-04），课堂也没有集群。

## 后果
- 镜像里装了 Noto CJK 字体，Web 镜像因此大了上百 MB（以实测为准）；换来的是容器与 Linux 宿主机、持续集成画出的图逐像素相同。
- 基础镜像固定在 Debian bookworm：换到 trixie 时要改系统库的包名（例如 `libglib2.0-0` → `libglib2.0-0t64`），由 `--target test` 验证。
- Linux 上宿主机目录的属主要与容器里的 UID、GID 一致，部署文档必须写清楚；Docker Desktop 不受影响。
- SQLite 的 WAL 要求工作区在本机文件系统上，不能放 NFS、SMB。
- `PITCHSIDE_CODE_COMMIT` 要在构建时传入，忘了传时运行记录的提交号为空，和以前在独立工作区里运行一样，不会记错。
- `--target test` 需要在构建时下载开发依赖与 PySide6，比运行镜像慢得多，只在持续集成和发布前跑。
