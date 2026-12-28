# 足球业务离线灾备

## 验收目标

数据库单独备份不能找回原视频、证据图片和已交付的报告。停服后，将同一资料根目录中的业务库、验收发布记录、媒体和核验包一并存档。使用独立的合成 SQLite、合成证据和模拟签认检验还原后的记录、摘要、文件数和发布版本。损坏、缺失、额外文件、越界、已有目标、活动写入和超限输入都不能触发覆盖。演练只说明恢复能力，不能证明素材权属、签认身份或真实视频模型的表现。

## 边界与操作

仅供本机离线管理，不提供网络路由。先停止分析和 API 服务，正常关闭 SQLite。出现活动任务或遗留 WAL、SHM、回滚日志时不能强制复制或删除日志，先由原业务服务按正常流程完成恢复并关闭。受保护资料目录为工作区内的 `var/football`。备份目录须在资料目录以外，优先不同物理磁盘。恢复使用另外的全新目录。不要把灾备副本作为对外报告分发，内部含完整原视频、复核意见、合同和发布记录。

```powershell
python -m pitchside_api.football_recovery backup var/football D:/offline/football-copy
python -m pitchside_api.football_recovery verify D:/offline/football-copy --manifest-sha256 $digest
python -m pitchside_api.football_recovery restore D:/offline/football-copy D:/trial/football --manifest-sha256 $digest
python -m pitchside_api.football_recovery restore D:/offline/football-copy D:/trial/football --manifest-sha256 $digest --apply
```

将首次操作返回的 `manifest_sha256` 通过独立可信渠道保存，之后用该值设置 `$digest`。校验不带独立摘要时只说明包内一致性。恢复默认仅执行只读检查，指定 `--apply` 才将验证通过的副本发布到新目录。恢复后核对摘要和业务内容，再单独安排切换。工具不会连接生产服务、修改原库或自动启动服务。模型和品牌图库由单独的可追溯发布流程保管，凭据由运维独立管理。

## S05 交付记录核对

创建、核验和恢复均逐条检查数据库中的 `exported` 审计记录。同一修订多次出包时，每次都须保留对应的目录和 ZIP，名称形如 `r1-1234567890abcdef`。任务、修订、目录名、压缩包名称、ZIP 摘要和 `SHA256SUMS` 文件摘要均须对应。正式命名的文件没有记录、一个包登记多次、整对目录和 ZIP 同时丢失时均拒绝继续。旧式无审计的 `r1.zip` 仍执行目录与压缩包的逐项比对，无法根据数据库判断其整套丢失。

Windows 用户的 `var/private/football-llm.dpapi` 与环境变量均不进入足球备份或源码交付。恢复到新工作区后须另行配置模型服务。不要把额外文件放入归档目录。

在独立环境安装 API 与 infer 依赖后执行 `uv run --no-sync pytest -q apps/api/tests/test_football_recovery.py apps/api/tests/test_football_jobs.py tests/test_package_football_source.py`。视频联验以合成 AVI 和模拟检测器生成两次真实后端导出，停服后备份到隔离目录，再重开恢复库并核对原片、采样索引、业务报告和两份交付包。该检查不衡量真实比赛检测精度。

输入输出路径均使用受控本机目录，拒绝网络路径、符号链接、目录联接、硬链接和交叉嵌套。只处理 `football.sqlite3`、`jobs/<32 位小写十六进制 ID>/source.*`、`frames.json`、`frames/` 和 `reports/`。流任务不包含原始视频文件。不导出环境变量或预设流地址。使用 SQLite 只读快照清除无用页，不沿用旧 WAL 或 SHM。没有材料权限时不要创建或复制副本。
