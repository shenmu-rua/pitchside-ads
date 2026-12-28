# 变更日志

本文件记录每个版本对使用者可见的变化，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循[语义化版本](https://semver.org/lang/zh-CN/)。

## [0.9.0] - 未发布

D10：单机容器化交付。Web 后端 `pitchside-api` 0.2.0。

### 新增
- 镜像（`deploy/Dockerfile`，一份文件多个目标）：`web`（pitchside-api 加前端页面，单进程、非 root、健康检查）、`cli`（命令行 `pitchside`）、
  `test`（容器里以非 root 跑三道检查）；时区与中文字体在镜像里固定，结果与宿主机一致。
- `compose.yaml` 与 `deploy/env.example`：工作区目录必须明确给出；端口默认只绑宿主机 127.0.0.1；自动重启、信号转发、日志轮转。
  GPU 训练的叠加文件 `deploy/compose.gpu.yaml`。
- `pitchside-api backup`（服务运行时也能做出一致的备份：数据库快照、图片、清单与哈希）与 `pitchside-api restore`（默认只核对，只恢复到没有数据库的工作区）。
- 冒烟测试 `deploy/smoke.py`（只用标准库）；持续集成新增 `docker` 任务。
- 部署文件的一致性测试 `tests/test_deploy_files.py`；ADR 0034；AGENTS.md 第 32 条；任务需求 `docs/requirements/D10-deploy.md`。

- 运行记录：设置了 `PITCHSIDE_CODE_COMMIT`、`PITCHSIDE_CODE_LOCK` 时以它们为准记录代码版本（镜像里没有 `.git`，工作区里的 git 也不是正在运行的代码）。
- `pitchside-api` 的可选组 `onnx`（`uv sync --package pitchside-api --extra onnx`）。
- SRS v0.9.9：部署需求 FR-DEPLOY-01～06。

## [0.8.0] - 未发布

SRS 把 D9 对应的版本写作 1.0.0。核心库暂定 0.8.0：还没有真实模型的准确率与速度证据，补齐后再定 1.0.0。

### 新增
- D9 Web 端：
  - 后端 `apps/api`（命令 `pitchside-api`）：单图检测、批量检测（多张图或 zip、进度、坏图只记失败）、历史（筛选、分页、详情、取图）、
    按天或按周的统计、模型列表与切换、导出 CSV；接口文档 `/api/v1/openapi.json`，出错一律 `{message, hint}`。
  - 前端 `apps/web`（Vue 3 + TypeScript）：检测、批量、历史、统计、模型五个页面；类型由接口文档生成并在持续集成里核对。
  - 数据在 `var/api/`（SQLite 与按日期存放的图片），历史保存检测当时的模型、阈值与显示名；`pitchside reset` 不碰。
  - 与 `pitchside infer run` 的一致性测试（检测结果逐框相同，画好的图逐像素相同）；ADR 0033。
- 核心库 `common.fileio.atomic_write_bytes`。
- 持续集成配置 `.github/workflows/ci.yml`。
- 架构测试新增一条：Web 后端只导入列出的核心库模块；核心库不导入的名单加上 Web 框架。

## [0.7.0] - 未发布

### 新增
- D9 桌面端（`apps/desktop`，命令 `pitchside-desktop`）：选模型、后端、输入源，实时显示核心库画好的帧；告警（连续帧、冷却、红框、横幅、截图）；
  帧率与丢帧；网络流重连提示；保存检测结果；记住设置；与 `pitchside infer run` 逐帧一致。
- uv 工作区：根目录 `[tool.uv.workspace]`，应用放 `apps/`，共用 `uv.lock`；ADR 0031、0032。
- 区域 `var/`：应用私有运行数据，受保护、不清理、不进 git。

### 变更
- `run_pipeline` 新增可选参数 `stop`（外部停止信号）。
- 架构测试新增两条：核心库不导入任何应用和界面库；桌面端只导入列出的核心库模块。

## [0.6.0] - 未发布

### 新增
- D8 推理：
  - 帧与帧源表（image、folder、video、camera、rtsp）；预测器接受内存里的图像。
    网络流断线自动重连，打开与读取带超时；日志与帧的来源说明里去掉地址的账号口令。
  - 绘制模块：中文标签、统一配色、随尺寸缩放、标签避让、文字缓存。
  - 输出表（json、images、video、window）；推理配置 `configs/infer/`，阈值从模型说明读。
  - 串行推理循环与分段计时；有上限的队列；多线程流水线（结束标记、错误传递、线程里计时）。
  - `pitchside infer run [--threads/--serial]`；`pitchside registry list sources / outputs`。
  - 可选依赖组 `infer`（OpenCV）；ADR 0029、0030。

## [0.5.0] - 未发布

### 新增
- D7 模型导出与加速后端：
  - 模型说明的导出记录 `exports` 与训练运行的 `exports/`；导出器约定与表 `EXPORTERS`（`onnx`、`tensorrt`）。
  - YOLO 的前处理与后处理 `models/yolo_io.py`；预测器 `onnx`（onnxruntime，不需要 PyTorch）、`tensorrt`（核对编译时的显卡与版本）。
  - 导出后核对：原模型与导出模型预测同一批图并比较；`pitchside eval compare` 显示预测器。
  - `pitchside model export`、`pitchside model bench`；`pitchside model show` 列出导出记录；`pitchside registry list exporters`。
  - 可选依赖组 `export`、`onnx`、`tensorrt`；ADR 0027、0028。

## [0.4.0] - 未发布

### 新增
- D6 评估：
  - 统一的预测结果；预测器约定与表 `PREDICTORS`（`demo`、`ultralytics`）；训练器声明模型用哪个预测器，写进模型说明。
  - 按 COCO 定义计算的指标（匹配、AP、mAP50、mAP50-95、各类、按大小）与混淆矩阵；与 pycocotools 的对照测试。
  - 评估前的关口；评估流程（预测边算边写、可比较指纹）；只比较可比较的评估。
  - 来源追溯 `lineage` 与 `latest_run`；在图片上画框和中文标签 `common/draw.py`。
  - 错误分析（漏检与四种误检）与样例图；每类推理阈值写进模型说明，只能从训练所用数据集版本的验证集评估写回。
  - `pitchside eval run / compare / errors`、`pitchside runs show --lineage`、`pitchside runs latest`。
  - 开发依赖加入 pycocotools（只用于测试）；ADR 0024～0026。

### 变更
- 数据集版本的测试夹具 `dataset_version` 挪到 `tests/conftest.py`，训练和评估共用。

## [0.3.0] - 未发布

### 新增
- D5 训练与模型归档：
  - 区域表登记 `models/pretrained/`（受保护）与 `mlflow/`；`run.json` 新增 `overrides` 与 `mlflow_run`。
  - 训练配方（四段）、三层参数合并与覆盖记录、训练器约定与 `TRAINERS`（`demo`、`ultralytics`）、每轮指标 `metrics.csv`。
  - 训练流程：预检一次列全问题；用导出目录的硬链接副本训练；成功后写模型说明 `model.json`。
  - 本地 MLflow 记录；模型目录（列出、查找、别名、核对权重）。
  - 注册表可用 `requires` 声明可选依赖，`missing()` 查装没装；`fileio.link_tree`；`hash_file` 可选算法。
  - 可选依赖组 `train`（ultralytics、mlflow）。
  - `pitchside train check / run / rerun / ui`、`pitchside model list / show / alias`；`pitchside registry list` 显示依赖是否可用。
  - ADR 0020～0023。

## [0.2.2] - 未发布

### 新增
- D4 数据质检：
  - 区域表登记 `cache/`；文件哈希缓存 `HashCache`，原始指纹使用它。
  - 质检子包 `data/validate/`：只读快照、问题与报告、检查项表、执行器（先轻后重、聚合执行、共享读图）、检查结论缓存、清洗。
  - 检查项 boxes、classes、labels、readable、duplicates、coverage、yaml_valid。
  - 注册表第三版：附加信息、按配置挑选（停用须写原因）、聚合执行、隔离导入、对账。
  - 数据集配置新增 `checks`、`clean` 段；`fileio` 新增 `iter_jsonl`。
  - 数据集配置新增 `detect`：只检测一部分类别，不写就是全部；`split.max_background`：限制 train 里的背景图。
  - `pitchside data check [--light]`、`pitchside registry list / scaffold / check`。
  - ADR 0018、0019。

### 变更
- `pitchside data prepare` 的流程插入两道质检关口与清洗，处理逻辑的版本号升到 2，D3 生成的版本不会被复用。

## [0.2.1] - 未发布

### 新增
- D3 数据划分与版本：
  - 通用指纹 `common/fingerprint.py`（文件哈希、目录指纹、规范 JSON 哈希，带方案版本 fp1）。
  - 注册表第二版：参数写在函数签名里，`check_params` 按签名校验，`template` 从签名生成模板。
  - 划分结果 `Split` 与 `split.json`；划分方法 hash、random、group、stratified、preset（沿用自带的划分）；划分服务（计数、小类告警、冻结测试集）。
  - 导出 YOLO 训练格式并生成 `data.yaml`；分层指纹；数据集版本（自动复用与核对）；编排 `data/pipeline.py`。
  - `pitchside data prepare`、`pitchside data list`、`pitchside data verify [--deep]`。
  - ADR 0015、0016、0017。

### 变更
- 数据集配置新增可选的 `split` 段。

## [0.2.0] - 未发布

### 新增
- D2 数据转换：
  - 区域表登记 `configs/`、`data/raw/`（受保护）与 `data/processed/`（生成区）；`pitchside reset --dataset` 自动包含处理结果。
  - 通用注册表第一版 `common/registry.py`：名字检查、重名报两处位置、查不到时提示相近的名字；`import_all` 自动导入实现。
  - 统一表示 `Sample`、`Obj`、`Box`，装得下框、轮廓、旋转框与关键点；图片尺寸与 EXIF 方向；样本清单 `manifest.jsonl`；数据集配置 `configs/datasets/<名称>.yaml`。
  - 自动扫描：数据放进 `data/raw/<名称>/` 即可，里面怎么摆都可以；下载时已经分好 train、valid、test 的数据集可以直接读。
  - VOC、YOLO、COCO、LabelMe 读取器，VOC、YOLO、COCO 写出器，往返测试；YOLO 按配置里的 `task` 写检测、分割、旋转框、关键点。
  - `pitchside data new`、`pitchside data convert`；`fileio` 新增 `write_jsonl`、`link_or_copy`、`replace_dir`；依赖新增 Pillow。
  - ADR 0013、0014。

### 变更
- `pitchside init` 新建的条目多了 `configs/`、`data/raw/`、`data/processed/`。

## [0.1.0] - 未发布

### 新增
- D0 底层工具：
  - uv 管理的项目骨架（src 布局，Python 3.12）；命令入口 `pitchside`，支持 `-V/--version` 与 `python -m pitchside_ads`。
  - 统一错误输出与退出码（0 / 1 / 2 / 130）。
  - 工作区（标记文件 `pitchside-workspace.yaml`，`PITCHSIDE_HOME` 优先、否则从代码位置向上查找）与 `pitchside init`。
  - 名称规则与运行编号；原子写入、JSON Lines、带 BOM 的 CSV、严格 YAML。
  - 统一日志（终端走标准错误，`-v` / `-q`）；运行记录（`runs/<数据集>/<阶段>/<运行编号>/`）。
  - `pitchside runs list / show`；计时工具 `timer`、`timed`、`benchmark`。
  - 架构测试、AGENTS.md、ADR 0001～0011。
- D1 项目重置：
  - 区域表 `paths.AREAS` 与受保护路径；`pitchside init` 按区域表补齐工作区，新增平台元数据目录 `.pitchside/`。
  - `pitchside reset --dataset <名称> | --all`：默认 dry-run，加 `--yes` 才执行，执行时移入回收区，出错时回滚。
  - `pitchside trash list / restore / empty`：查看、恢复（合并，同名不覆盖）、永久删除较早的批次。
  - 操作历史 `.pitchside/history.jsonl`；第一个功能模块 `pitchside_ads.reset`，按职责分文件；ADR 0012。

### 变更
- `pitchside init` 新建的条目多了 `.pitchside/`；已有工作区再执行一次即可补齐。
- `pitchside runs list` 的表格输出改用公共的 `cli/table.py`，输出不变。
