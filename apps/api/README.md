# Pitchside Ads · Web 后端

Web 后端提供单图检测、批量检测、历史查询、统计和模型切换接口。
需求见 `docs/requirements/D9-web.md`，决定见 ADR 0031、0032、0033。

```bash
uv sync --package pitchside-api                 # 只装 Web 后端（不装 PySide6）；或 uv sync --all-packages
uv run pitchside-api                            # 只监听 127.0.0.1:8000；接口文档 /api/v1/docs
uv run pitchside-api --web apps/web/dist        # 同时提供前端页面（先在 apps/web 里 npm run build）
uv run pitchside-api --host 0.0.0.0             # 让内网其他电脑访问：Web 端没有登录，部署者自己决定
uv run pitchside-api --alarm-class head         # 告警类别（检测结果里有它就算违规），会记住
uv run pitchside-api openapi -o apps/web/openapi.json   # 只生成接口文档，不需要工作区
uv run pitchside-api backup -o /path/to/backups         # 备份数据库与图片（服务运行时也可以）；目录要在工作区以外
uv run pitchside-api restore /path/to/backups/pitchside-api-20261215-020000 [--yes]   # 恢复到还没有 Web 端数据的工作区
```

用 Docker 部署见根目录 README 的“用 Docker 部署”一节（D10，ADR 0034）。

用 ONNX 或 Ultralytics 后端时装对应的可选依赖，例如 `uv sync --package pitchside-api --extra onnx`。

## 和核心库的关系

后端不写检测逻辑：模型、阈值、预测、绘制全部来自核心库（`plan_inference`、`predict_frame`、`render_frame`），
所以同一张图和 `pitchside infer run` 的结果完全一致（`tests/test_consistency.py` 逐框、逐像素比较）。后端只做四件事：
检查和保存上传的图片、把图交给检测器、把结果记进数据库、回答查询。

## 数据

| 位置 | 内容 |
| --- | --- |
| `var/api/app.db` | SQLite：历史记录、批量任务、设置（当前模型、告警类别）；表结构有版本号 |
| `var/api/images/<日期>/<编号>.jpg|png` | 上传的原图（原样保存） |
| `var/api/images/<日期>/<编号>.rendered.jpg` | 核心库画好框的图 |
| `var/api/logs/api.log` | 警告、错误（含堆栈）与核心库的调试信息 |

`var/` 是受保护区域：`pitchside reset` 不碰它，也不进 git。历史图片会一直增长，保留多久还没定（TBD-W2）。

## 备份与恢复（D10）

- `pitchside-api backup -o DIR`：先用 SQLite 的在线备份接口给数据库拍快照，再复制 `images/`，整份写进临时目录后改名成 `DIR/pitchside-api-<时间>/`；
  里面有 `manifest.json` 与 `SHA256SUMS`。服务运行时直接复制 `app.db` 不安全（WAL 里可能还有没合并的内容），要用这个命令。
- `pitchside-api restore SRC`：核对哈希与表结构版本，只恢复到还没有 `var/api/app.db` 的工作区，不覆盖已有的数据库；不加 `--yes` 只核对。

## 上限

单张图片 10 MB、4000 万像素；一个批量任务最多 500 张，一次上传默认最多 1 GB（`--max-batch-mb`）；排队的批量任务最多 16 个。
只接受 JPEG、PNG。上传时的文件名只用于显示，文件一律按程序生成的编号保存。
