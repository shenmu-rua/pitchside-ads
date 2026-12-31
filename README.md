# Pitchside Ads · 足球转播场边广告分析

**答辩演示**　[Windows 安装、离线回放和现场分析](docs/defense.md)。本机已备好运行环境时，在仓库根目录执行 `./scripts/defense.ps1 -Mode Check`，再执行 `./scripts/defense.ps1`。

目标仅限足球比赛边线及球门后方的固定广告牌与 LED 屏。球衣、看台横幅、转播贴图均不计入。栏面和标志模型已完成一次性测试，[Rust 桌面端](apps/desktop/README.md)已通过本机 API 联调两段比赛短片。后续接入了[品牌候选复核、曝光计时和情景估值](docs/football-brand-run.md)。[桌面补检复核](docs/football-vote-review.md)可按需开启。可按赛事切换[转播与杯赛图库](docs/football-broadcast-gallery.md)。已加入[库外提示过滤与比分条排除](docs/football-rejection-run.md)，可选用[跨帧复核与推理前遮挡](docs/football-temporal-run.md)及[自适应采样与 OCR 文字复核](docs/football-adaptive-ocr.md)。[跨比赛独立文字纠错](docs/football-cross-gallery.md)可减少错误提示，仍需人工复核。[录像内图形补充](docs/football-graphic.md)在新比赛出现误报，保持可选。[赛事文字过滤、图形模板与细栏补检](docs/football-shapes.md)已完成短片对照。[4K 远景与多配色图形验证](docs/football-distance.md)记录了实际漏检、模糊误认和桌面复核重算结果。提示仍需人工确认。可用[原片计时核对工具](docs/football-file-timing.md)检查采样和断档。[品牌跨场验证](docs/football-brand-calibration.md)尚未达到自动确认条件，[短片计时核查](docs/football-event-pilot.md)发现明显漏计，报价仅作演示。详见[测试结果和限制](docs/football-acceptance-run.md)及[扩展进度](docs/football-graduation.md)。

查看[课程逐项验收与毕设扩展边界](docs/engineering-audit.md)。仅验收合成流程可在独立环境运行 `uv sync --locked --extra tracking` 和 `uv run --no-sync python scripts/smoke.py`。

## 真实足球实验

| 输入与任务 | 训练入口 | 评估口径 |
| --- | --- | --- |
| 整帧可见栏面分割 | [football-board-sn](docs/soccernet-training.md) | [原图掩膜并集 IoU 与分场景记录](docs/soccernet-results.md) |
| 已裁好的栏内标志定位 | [football-logo-ee](docs/exposure-training.md) | 原生四角点 AP 和冻结阈值下的精确率、召回率 |

两者各自训练和评估。单类标志不区分品牌。原始数据、权重、报告和追踪库只在本地保存，Git 记录有版本号的配方、数据清单和实验结果。运行前按相应实验说明准备输入。通用界面的水平外接框结果不能代替专项评估。

## 本地启动

从旧版升级时，先停止本机服务并备份工作区。外部工作区的标记文件和元数据目录应分别改名为 `pitchside-workspace.yaml` 和 `.pitchside/`。启动脚本、权限配置和部署参数请按 [升级说明](docs/adr/0044-pitchside-names.md) 更新。

在仓库根目录使用 Python 3.12、uv 和 Node 22 LTS。桌面端单独使用 Rust stable 和 Cargo，首次构建见[桌面指南](apps/desktop/README.md)。Windows PowerShell 示例：

```powershell
uv sync --locked --all-packages --extra train --extra infer --extra onnx
uv run --no-sync pitchside init
uv run --no-sync pitchside registry doctor
uv run --no-sync pitchside registry list
uv run --no-sync python scripts/smoke.py
```

最后一条生成 40 张合成图片，执行按组划分、质检、版本发布、模拟训练、MLflow 回读、模型别名、验证集评估及离线推理。只用于检查流程。请保留 football-smoke 数据目录和 football-demo 别名给测试使用。模拟预测器会读取标签生成扰动结果，其指标不能用于论文。

分别在独立终端启动所需服务。依赖安装后使用 --no-sync 保留训练和推理可选组。

```powershell
uv run --no-sync pitchside train ui
npm --prefix apps/web ci
npm --prefix apps/web run build
uv run --no-sync pitchside-api --web apps/web/dist --alarm-class board
# 可选桌面调试端
./scripts/desktop.ps1 run
```

[MLflow](http://127.0.0.1:5000) · [本地 Web](http://127.0.0.1:8000) · [API 文档](http://127.0.0.1:8000/api/v1/docs)。服务默认在本机使用。未选定可用模型时页面显示空状态。

## 开发入口

| 目录 | 用途 |
| --- | --- |
| [configs](configs/) | football-board-sn 和 football-logo-ee 固定版本实验、通用模板与模拟配方 |
| [核心库](src/pitchside_ads/) | 数据、训练、归档、评估、导出、推理及 CLI |
| [足球扩展](src/pitchside_ads/football/) | 业务数据契约和插件发现，暂不包含算法 |
| [应用](apps/) | FastAPI、SQLite 迁移和备份、Vue 3 + TypeScript、[Rust 桌面端](apps/desktop/README.md) |
| [工程检查](.github/workflows/ci.yml) | 核心库、应用、前端接口同步与容器检查 |
| [部署](deploy/) | Dockerfile、CPU/GPU Compose 配置、健康检查和备份演练 |
| [开发说明](docs/football.md) | 来源、扩展约定、数据布局、验收边界 |
| [课题方案](赛事Logo露出统计/README.md) | 后续业务范围与实验设计 |

## 本地质量检查

```powershell
uv run --no-sync ruff format --check
uv run --no-sync ruff check
uv run --no-sync pytest -q
npm --prefix apps/web run typecheck
npm --prefix apps/web test
./scripts/desktop.ps1 check
npm --prefix apps/web run build
```

修改接口后在 apps/web 执行 npm run gen:api 并提交 openapi.json 和 src/api/schema.d.ts。该命令通过 uv 同步环境，后续训练前重新执行上面的完整 sync。部署按 [D10 要求](docs/requirements/D10-deploy.md) 和 [容器决策](docs/adr/0034-single-host-containers.md) 操作。

项目基于课程提供的通用视觉平台开发，来源和定制范围见[开发说明](docs/football.md)。[课程平台说明](docs/course-platform.md) 中的安全帽仅为教学示例。
