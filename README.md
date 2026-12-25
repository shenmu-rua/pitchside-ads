# 足球比赛场边广告栏检测 · 工程框架

当前版本用于后续开发。目标仅限足球比赛边线及球门后方的固定广告牌与 LED 屏。球衣、看台横幅、转播贴图均不计入。现有 Web 和桌面端用于调试平台，业务数据库、品牌识别、曝光时间轴和估值页面尚未实现。

查看[课程逐项验收与毕设扩展边界](docs/engineering-audit.md)。仅验收合成流程可在独立环境运行 `uv sync --locked --extra tracking` 和 `uv run --no-sync python scripts/smoke.py`。

## 本地启动

在仓库根目录使用 Python 3.12、uv 和 Node 22 LTS。桌面端单独使用 Rust stable 和 Cargo，首次构建见[桌面指南](apps/desktop/README.md)。Windows PowerShell 示例：

```powershell
uv sync --locked --all-packages --extra train --extra infer --extra onnx
uv run --no-sync odp init
uv run --no-sync odp registry doctor
uv run --no-sync odp registry list
uv run --no-sync python scripts/smoke.py
```

最后一条生成 40 张合成图片，执行按组划分、质检、版本发布、模拟训练、MLflow 回读、模型别名、验证集评估及离线推理。只用于检查流程。请保留 football-smoke 数据目录和 football-demo 别名给测试使用。模拟预测器会读取标签生成扰动结果，其指标不能用于论文。

分别在独立终端启动所需服务。依赖安装后使用 --no-sync 保留训练和推理可选组。

```powershell
uv run --no-sync odp train ui
npm --prefix apps/web ci
npm --prefix apps/web run build
uv run --no-sync odp-api --web apps/web/dist --alarm-class board
# 可选桌面调试端
./scripts/desktop.ps1 run
```

[MLflow](http://127.0.0.1:5000) · [本地 Web](http://127.0.0.1:8000) · [API 文档](http://127.0.0.1:8000/api/v1/docs)。服务默认在本机使用。未选定可用模型时页面显示空状态。

## 开发入口

| 目录 | 用途 |
| --- | --- |
| [configs](configs/) | football-board 分割、football-logo 旋转框、football-demo 冒烟测试 |
| [核心库](src/odplatform/) | 数据、训练、归档、评估、导出、推理及 CLI |
| [足球扩展](src/odplatform/football/) | 业务数据契约和插件发现，暂不包含算法 |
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

课程底座来自 ODPlatform，来源和定制范围见[开发说明](docs/football.md)。[课程原版说明](docs/course-platform.md) 中的安全帽仅为教学示例。
