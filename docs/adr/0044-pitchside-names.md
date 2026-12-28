# 0044 · Pitchside 命名与已有工作区升级

已采纳。核心库、API、Web、桌面端和容器共用 Pitchside 名称。命令、工作区路径和环境变量一次切换，避免新旧服务同时写入不同目录。

## 运行入口

| 组件 | 包名 | 入口 |
| --- | --- | --- |
| Python 核心库 | `pitchside-ads` | `pitchside` 或 `python -m pitchside_ads` |
| 本机分析服务 | `pitchside-api` | `pitchside-api` 或 `python -m pitchside_api` |
| Web | `pitchside-web` | `npm --prefix apps/web run build` |
| 桌面端 | `pitchside-desktop` | `./scripts/desktop.ps1 run` |

## 升级步骤

1. 停止旧进程，备份工作区。仓库中的标记文件随 Git 更新。对外部工作区，把原标记文件改名为 `pitchside-workspace.yaml`，将原隐藏元数据目录整体改名为 `.pitchside/`，保留操作历史、回收区和输入归档。若新旧目录同时存在，先核对内容，避免覆盖。
2. 按 [README](../../README.md) 同步依赖并重新构建应用。把启动脚本和环境变量前缀切换为 `PITCHSIDE_`。本机工作区由 `PITCHSIDE_HOME` 指定，桌面端通过 `PITCHSIDE_API_PORT` 选择端口。容器参数见 [部署示例](../../deploy/env.example)，确认 `PITCHSIDE_WORKSPACE` 和 `PITCHSIDE_BACKUP_DIR` 仍指向原有数据。
3. 先在回环地址验证权限与连接。启用了角色鉴权的部署须同步迁移 `PITCHSIDE_FOOTBALL_AUTH_ENABLED` 和各角色密钥，确认无凭据请求会被拒绝。旧版保存的本机模型凭据绑定了原应用名称，需要在桌面设置中重新保存。密钥不得写入仓库。
4. 用 `pitchside registry doctor` 和 `pitchside-api --help` 检查安装。新实验使用 `pitchside.ref` 和 `pitchside.dataset_fp` 等标签。核验历史训练时根据原运行命令识别标签前缀，不改写归档。SQLite 应用编号与表结构保持不变。

历史源码包使用对应提交的打包脚本构建和核验。当前打包器会拒绝缺少核心库或 API 包的提交，避免生成不完整的交付文件。
