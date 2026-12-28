# 足球工作台本机接口

运行 `uv run --no-sync pitchside-api --alarm-class board` 后，只从同一台电脑直接访问 `http://127.0.0.1:8000/api/v1/football`。本机文档位于 `/api/v1/docs`。部署时每个工作区只启动一个服务进程，关闭后再做灾备。通用检测服务的当前模型与足球任务的固定验证引用相互独立。

| 方法与资源 | 最低角色 | 请求和结果 |
| --- | --- | --- |
| GET /catalog | read | 可用的验证记录、图库和直播别名，以及服务开关、用户角色和限制。候选列表不代表验收结论 |
| GET /jobs | read | limit、offset 和可选 status。列表仅返回摘要 |
| GET /llm-settings | admin | 当前工作区模型服务的 url、model、has_key、source，不返回密钥 |
| PUT /llm-settings | admin | url、model、可选 key。仅原地址允许省略 key。成功返回已保存的配置摘要 |
| POST /llm-settings/test | admin | 同保存请求，发送固定测试消息，返回 ok 和 message，不保存或发送业务数据 |
| DELETE /llm-settings | admin | 移除工作区配置，返回回退后的有效配置摘要 |
| POST /jobs | operate | multipart 仅含 file、options，后者为分析配置 JSON。返回 202 后轮询任务 |
| POST /streams | operate | JSON 与文件配置相同，另传 stream_id。只接受服务端已登记别名 |
| GET /jobs/{id} 或 /detail | read | 阶段进度或当前修订、限制、配置、导出记录与审计。导出可能晚于完成状态 |
| GET /jobs/{id}/frames | read | 每页最多 200 个样本，以 frame_index 定位原始帧。毫秒区间左闭右开 |
| GET /jobs/{id}/frames/{frame_index}/{kind} | read | original、overlay、mask。缺图或摘要变化时拒绝返回 |
| GET /jobs/{id}/playback | operate | [同源辅助回放](football-playback.md)。frame_index 与 time_ms 二选一，可加 max_width。JPEG 须连同 X-Playback-Meta 中的 JSON 精度、摘要和限制一起使用。临时图不能补计曝光或替换归档 |
| GET /jobs/{id}/source | admin | 已校验的本机原片或单图。直播没有源文件 |
| POST /jobs/{id}/stop 或 /cancel | operate | 前者结束有有效帧的直播并出报告，后者取消未完成任务 |
| GET /jobs/{id}/report 或 /revisions | read | 以 revision 查询单一报告或列出修订 |
| POST /jobs/{id}/analysis-report | admin | [预览本机摘要或生成分析草稿](football-services.md#模型分析草稿)。校验修订、签认事件和本次授权，不修改正式报告 |
| POST /jobs/{id}/revisions | operate | 提交 expected_revision、operator、reason 和完整的 reviews、rules、rates 中至少一项。未传字段沿用，空数组为明确清空 |
| POST /jobs/{id}/exports | admin | 核对 expected_revision 和 expected_seq 后出包。approve_assist 默认 false，只有本次显式为真且服务启用时才允许汇总排序 |
| GET /jobs/{id}/exports/{archive} | read | 仅下载该任务已登记且摘要匹配的 ZIP |
| GET /jobs/{id}/acceptance 或 /publication | read | 当前复核状态或已出具快照。后者可选 version |
| POST /jobs/{id}/terms、/publish、/resolve | operate | 出具人操作，传独立的验收身份。无完整配置时只允许无署名条款草稿 |
| POST /jobs/{id}/disputes、/decisions | operate | 当前一方提交争议、确认或退回意见 |
| POST /verify | read | 用本机记录核对已有发布快照并报告是否仍为当前版 |

文件分析配置至少提供 `board`，值为 catalog 中选定的完整验证编号。可选 `title`、`match_id`、`match_name`、`logo`、`brand`、`device`、`sample_fps`、`max_duration_ms`、`rules`、`rates`。不传设备使用 CPU，采样默认每秒两次，切镜可能增加样本。任务时长和容量上限、异常终态见[任务服务](football-jobs.md)。

访问密钥只传 X-API-Key，验收凭据只传 X-Football-Credential。密钥不得出现在查询串、正文、日志和项目文件中。两套凭据职责独立。未启用访问授权时，本机工作台拥有全部服务操作权限，仍须通过出具人与双方身份检查。当前意见仅对指定快照有效，确认不能使缺乏测量条件的结果变为达标。详见[签认与争议](football-acceptance.md)。

本机授权与外部辅助通过 PITCHSIDE_FOOTBALL_AUTH_ENABLED 和 PITCHSIDE_FOOTBALL_ASSIST_ENABLED 独立启用，均默认关闭。启用前分别配置 READ_KEY、OPERATE_KEY、ADMIN_KEY 或 ASSIST_URL、ASSIST_KEY，变量名前均加 PITCHSIDE_FOOTBALL_。本机角色至少设置一个，密钥须各不相同。不开启外部辅助时不会发送汇总。外部服务不可用时本机继续出具，外部服务不能修改数值。
