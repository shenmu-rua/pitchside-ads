# 本机足球分析队列

`pitchside_api.football_jobs.FootballJobs` 接收后端提供的 `var/football` 根目录。每个根目录限定一个进程、一个长驻实例。由 API 生命周期创建，停服时调用 `close()`。导入模块不会启动线程、读取模型、加载设备或连接网络。模型来源见 [模型配置](football-models.md)。

## 提交与运行

- 录像调用 `submit_file(file, filename="match.mp4", board="…")`。传入同步二进制文件对象，异步路由应在工作线程调用它。上传按最多 1 MiB 分块，流式登记 SHA-256。请求体上限还需在读取 multipart 前由接入层控制。原文件名只用于校验扩展名。支持独立 MP4、MOV、M4V、WebM、MKV、AVI。图片只接受 JPEG 和 PNG，复用 API 单图像素数与大小检查，单图不计时、不计价。
- 直播调用 `submit_stream("pitch", board="…")`。只接受本机运维配置中的别名。可将环境变量 `PITCHSIDE_FOOTBALL_STREAMS` 设置为 JSON 对象，键为小写字母或数字开头的短名，另允许下划线和短横线。值仅供服务使用，须为受信、无凭据、无查询和无片段的 RTSP、HTTP 或 HTTPS 直连地址。未配置时别名列表为空。地址不可含密钥、隐式访问令牌或个人信息。请求者不能提供直播地址或本地文件路径。
- 两种提交都接受固定模型编号 `board`、可选 `logo` 和 `brand`，设备 `device` 默认 `cpu`。任务可指定名称 `title`、比赛编号 `match_id`、比赛名 `match_name`、采样率 `sample_fps`、时长上限 `max_duration_ms`、完整规则对象 `rules` 和费率数组 `rates`。多路播出共用比赛编号时应提供一致的比赛名。每个任务分配单独的播出编号。模型选择在入队前固定，后台加载并在保存前再验证来源。缺少标志模型的结果只说明栏面定位，缺少图库的候选不自动归属品牌。
- `catalog()` 提供本机候选模型、允许的流别名与上限。默认最多一项运行、四项等待，正在上传也占用名额。队列满返回 429。录像默认 8 GiB，图片不超过 10 MiB，证据图默认 512 MiB。默认每秒 2 帧，最多每秒 30 帧，单次最长三小时。原生采样器还会按切镜和时间断档追加样本。直播沿用源时间戳，若时钟不可靠则终止分析。
- 达到 18,000 个样本、32,000 个标志候选或约 60 MiB 规范帧记录时，保留当前完整帧并以 `frame_limit` 结束。时长上限以 `duration_limit` 标记。两种情况下都标注覆盖不完整。单帧使整个清单超过 64 MiB，或原始观察、报告任一超过 56 MiB 时拒绝发布，须缩短片段后重试。证据图片达到预算后继续统计，明确登记未保存图片的帧数。离线恢复工具须支持 64 MiB 帧清单及 SQLite 单行。
- `stop(job_id)` 用于已经产生有效样本的直播。正常结束为 `operator_stop`，仅保留有时间边界的片段。未收到有效样本时可用 `cancel(job_id)`。排队和运行中的任务均可取消，取消不发布新证据和报告。已完成的修订不能通过取消删除。服务重启通过 `recover()` 将上次中断的排队、运行任务标为失败，不擅自重播或续接直播。

## 查询、复核与交付

- `list_jobs(limit=50, offset=0, status=None)` 返回总数 `total` 和 `items`，每页至多 100 项。索引及 `get(job_id)` 只保留任务标识、进度和少量统计。进度分为采样帧数、已处理毫秒和可选比例。直播没有声明帧数时不伪造百分比。
- `get(job_id, detail=True)` 额外返回配置、原始观察、首版和当前报告、审计及 `exports`。自动导出状态 `export_status` 可为 `none`、`preparing`、`ready` 或 `failed`。分析或复核已提交后独立生成本机报告。出包失败与重启中断均保留可复核的已完成修订，可用 `export(job_id)` 重试。
- `frames(job_id, limit=50, offset=0)` 每页至多 200 项。取证据时传真实 `frame_index`，例如 `evidence(job_id, frame_index, "mask")`。另支持 `original` 与 `overlay`。`source(job_id)` 仅供受限回放，直播无原文件。取文件前按登记值核验摘要。
- `revise(job_id, expected_revision=n, operator="…", reason="…", reviews=[…], rules=…, rates=…)` 从不可变的原始观察重算。未传或为 `None` 的字段保留上版值，已传字段为完整替换集合，空数组清除对应项目。每项复核指定 `candidate_id`、候选内的半开毫秒区间 `start_ms` 和 `end_ms`、`brand_id` 或 `null`，可指定 `asset_id` 和 `exclude`。操作员及原因默认沿用顶层字段。修订不能添加没有原始证据的候选。用 `history(job_id)` 查看版本信息，`report(job_id, revision)` 取历史报告。
- `export(job_id)` 在本机通过已登记的 `report-export` 阶段生成完整目录和相邻 ZIP。当前待签、退回或双方已确认的签认资料按原状态一并导出。过期或争议中不附上先前意见。导出期间若修订或验收序号变化，则取消此次发布。归档是当时的历史快照，不断言以后的签认状态。下载通过 `archive(job_id, archive)` 解析审计中登记的文件名并核验 SHA-256。报告摘要与归档 SHA-256 不可混用。
- 业务库为 `football.sqlite3`。独立任务目录 `jobs/<32 位小写十六进制编号>/` 下保留已登记原文件 `source.<后缀>`、`frames.json`、`frames/` 和 `reports/`。直播不持久化地址。部署时为整个业务根目录设置仅服务账号可访问的权限。停服后用受控离线恢复工具核验目录、证据和报告包。不要将该目录当作静态资源目录公开。

## 回归验证

在隔离工作区运行 `uv run --no-sync pytest apps/api/tests/test_football_inputs.py apps/api/tests/test_football_jobs.py tests/football/test_analysis.py`。使用合成图像、合成 AVI、模拟直播和模型替身，实际执行 SQLite、复核、签认和报告核验。测试不提供真实赛事的模型精度、直播稳定性或吞吐量结论。
