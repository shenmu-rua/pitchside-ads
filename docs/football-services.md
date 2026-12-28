# 足球 API 的本机授权和报告辅助

## 模型分析草稿

Windows 用户在仓库根目录运行 `./scripts/report-api.ps1`。打开桌面端「工具 → 报告模型设置」填写完整的公网 HTTPS 接口地址、模型 ID 和独立密钥。使用 `-Workspace` 可显式指定已有数据根目录，同时只能有一个 API 实例使用该目录。`-Check` 仅检查工作区标记与启动入口。

本机视觉推理如需 GPU，先运行 `./scripts/report-api.ps1 -Cuda -Check`。该选项优先使用代码仓库中已安装的可信 `cache/cu126` 训练依赖，缺少时检查当前虚拟环境。检查通过后用 `./scripts/report-api.ps1 -Cuda` 启动，在素材导入页选 GPU 及设备编号。脚本退出后恢复原有环境变量。此选项不影响外部报告模型。

「测试连接」通过服务端发出一次固定的 `Reply with exactly OK.` 请求，不带比赛数据，不写入配置。成功表示模型按 Chat Completions 格式返回了预期的 OK。测试和生成报告都可能按使用量收费。「保存配置」独立执行，保存后无须重启。再次打开设置只能读取地址、模型及密钥状态。接口地址必须完整匹配才可沿用密钥。测试或保存失败时不会清除上一次成功保存的内容。

配置文件 `var/private/football-llm.dpapi` 使用本机 API 进程的 Windows 用户身份加密，并绑定工作区位置。更换运行用户或迁移工作区后须重新配置。损坏时请重新输入整套配置或清除后重试。密钥不写入报告、足球备份或源码包。启用本机角色鉴权可限制使用者，默认关闭鉴权时本机原生调用方具有管理员权限。

已保存配置优先于环境变量。清除后，服务回到启动时的环境配置；两者都不存在时仅提供本机摘要。`./scripts/report-api.ps1 -WithLlm` 仍可用来临时设置进程环境变量。

也可以在启动 API 的 PowerShell 中直接使用下面的环境变量。地址应为完整的公网 HTTPS Chat Completions 接口地址，使用 443 端口，不含查询串。使用独立的 Bearer 密钥，通过隐藏输入提供，避免粘贴到聊天或命令历史中。

```powershell
$env:PITCHSIDE_FOOTBALL_LLM_ENABLED = "1"
$env:PITCHSIDE_FOOTBALL_LLM_URL = Read-Host "完整 HTTPS 接口地址，通常以 /v1/chat/completions 结尾"
$env:PITCHSIDE_FOOTBALL_LLM_MODEL = Read-Host "服务商提供的模型 ID"
$credential = Read-Host "模型 API 密钥" -AsSecureString
try {
    $env:PITCHSIDE_FOOTBALL_LLM_KEY = [System.Net.NetworkCredential]::new("", $credential).Password
    uv run --no-sync pitchside-api --alarm-class board
} finally {
    Remove-Item Env:PITCHSIDE_FOOTBALL_LLM_KEY -ErrorAction SilentlyContinue
    $credential.Dispose()
}
```

从另一个终端运行桌面程序。在已完成的录像或直播任务中进入「分析报告」。预览不会联网。确认后，服务端向所示模型发送固定提示词和五项统计，即观测时长、栏面可见时长、已识别品牌时长、未识别品牌时长（均为毫秒）和品牌数。两个识别时段可能重叠。品牌明细、录像、ID、费率、合同和核验图不会发送。调用可能计费，数据处理受所选服务商条款约束。要完全关闭，先清除工作区配置，如另有环境配置再取消设置 `PITCHSIDE_FOOTBALL_LLM_ENABLED` 并重启本机 API。

管理员调用 `POST /api/v1/football/jobs/{id}/analysis-report`。先提交 `expected_revision` 与 `expected_seq`，保持 `approve_llm=false`。返回 `mode=local`、`facts` 和 `text`。仅当 `ready=true` 时提供 `provider_host`、`model` 和 `approval_token`。确认后以同一版本传回令牌并将 `approve_llm` 设为 true。令牌用于校验预览内容，不能代替本机管理员鉴权。发生版本冲突时重新加载并预览。

模型成功时返回 `mode=llm`，正文由本机事实和定性分析组成。模型不可用、超时或回复格式不合规时保留本机摘要。模型调用限时 25 秒，与辅助排序共用单个在途名额。系统不会自动重发。请人工核对模型解读，尤其是未启用标志定位、品牌库或视频存在断档时的零记录。

## 验收登记

现有单机应用依靠监听地址限制访问。足球服务还需同时验证连接对端、目标主机和浏览器来源，并按身份限制操作。用内存请求和 FastAPI 默认测试客户端核对以下条件。

- 无配置时允许本机桌面调用全部本机功能。远端、伪造主机、跨站请求和代理转发头始终拒绝。
- 打开授权时，只有匹配环境变量的请求头才能取得对应权限，不能通过 URL、Cookie 或转发头授权。
- 每个角色都要验证允许和拒绝的操作。开关拼写有误、没有有效密钥、重复密钥或任一密钥无效时拒绝放行。响应、日志及状态查询不得泄露凭据。

## 接入

服务端使用 `authorize(request, required="read")`，也可挂载 `Depends(require_role("operate"))`。验证成功返回当前角色。权限不足、跨站、非本机调用返回 403，未提供或错误密钥返回 401，授权配置不可用时返回 503。复用 API 的 `ApiError` 处理器。需要在解析大文件前拦截时，应在请求体处理前调用授权函数。

| 环境变量 | 用途 |
| --- | --- |
| `PITCHSIDE_FOOTBALL_AUTH_ENABLED` | 未设置时关闭。接受 1/0、true/false、on/off、yes/no，忽略大小写 |
| `PITCHSIDE_FOOTBALL_READ_KEY` | read 只读任务和报告 |
| `PITCHSIDE_FOOTBALL_OPERATE_KEY` | operate 继承只读，可处理任务和复核 |
| `PITCHSIDE_FOOTBALL_ADMIN_KEY` | admin 继承操作，可执行备份、恢复等管理动作 |

启用后至少配置一个角色。已配置的密钥必须互异，长度 16 至 512 个可打印 ASCII 字符，不含空白或逗号。建议独立生成高熵密钥，使用服务进程环境注入。客户端只在请求头 `X-API-Key` 发送一次，不要放入 URL、配置文件、运行记录或日志。关闭鉴权时，本机同源请求取得 admin 权限。

服务继续绑定回环地址。浏览器的 Origin、Referer 与 Sec-Fetch-Site 如存在必须符合本机同源要求。原生客户端可省略这些浏览器请求头。拒绝代理转发头，不依赖它们识别对端。本模块不启动服务，也不自动改变已有路由，接入方须为每个受保护的操作明确指定权限。

## 独立的外部报告辅助

验收要求是默认无外部请求，启用时仍需本次操作明确同意。离线模拟 HTTPS 只接收五个汇总整数，拒绝重定向、无效响应、新增事实、自由文本和不完整排序。服务不可用、超时或输入异常时，保留本地摘要。授权开关和外部辅助开关独立。

| 环境变量 | 用途 |
| --- | --- |
| `PITCHSIDE_FOOTBALL_ASSIST_ENABLED` | 默认关闭，布尔取值与本机授权相同 |
| `PITCHSIDE_FOOTBALL_ASSIST_URL` | 运营者确认的 HTTPS 公网服务域名及路径，可显式指定 443 端口，无账号、查询参数或片段 |
| `PITCHSIDE_FOOTBALL_ASSIST_KEY` | 单独配置外部 Bearer 密钥，格式要求同本机密钥，禁止复用任何本机密钥 |

`service_status()` 只返回 `auth_enabled`、`auth_ready`、`assist_enabled`、`assist_ready` 四个布尔值。关闭时对应 ready 为假，无法识别的开关显示 enabled 为真、ready 为假。状态只检查本机配置，不发起 DNS 或网络探测。

接入方在明确授权的管理操作中调用 `assist_report(report, approved=True)`。普通报告流程使用默认 `approved=False`。每次调用均由当前报告和本次选择决定，结果不修改原报告。若要让用户确认，需明确说明将发送的五个汇总值。不要把外部密钥、地址、输入材料或辅助返回的原文写进记录。禁用调试请求转储。

仅发送一次 JSON POST，请求头带 `Authorization: Bearer <外部密钥>`。示例请求体使用虚构整数。

```json
{"facts":{"observed_ms":12000,"board_visible_ms":9000,"known_ms":8000,"unknown_ms":1000,"brand_count":2}}
```

返回必须是 HTTP 200 且 Content-Type 为 `application/json`。响应体不超过 2048 字节，UTF-8，无压缩，唯一字段为完整的事实 ID 排列。示例为合法顺序。

```json
{"order":["brand_count","observed_ms","known_ms","unknown_ms","board_visible_ms"]}
```

摘要由本地模板渲染。外部服务无法增加或删除事实，无法重写数值、品牌、路径、估值或说明。缺失、负数、非整数、超出 JSON 安全整数范围的时长，或缺少品牌数组，均不发送；本地只展现校验通过的已有字段。品牌数量取自原数组长度。不会发送视频、标识符、品牌明细、人工复核、原始证据、路径、价格或报告名称。

响应 `mode` 为 `local` 或 `external`，`reason` 为 `disabled`、`not_approved`、`unavailable`、`invalid`、`error` 或 `ok`，`order` 和 `lines` 分别为最终顺序和本地生成的文本。辅助调用最多等候 4 秒，一个进程仅允许一次在途请求，忙碌时直接返回本地摘要。连接前解析域名并检查全部地址，只连接已检查的公网地址。保留原始域名用于证书验证，禁用跳转、代理及自动重试。操作系统解析若阻塞可能晚于请求截止时间返回，过期后不发起连接。
