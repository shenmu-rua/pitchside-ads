# 足球播出验收记录

双方先约定合同编号、播出编号、目标品牌、甲乙双方各自的身份和名称，以及有效秒数或等效秒数的最低值。条件 `gte` 包含等于，`gt` 严格大于。每个任务只维护一套合同条款及其历史，改条款会让旧版失去当前效力。对其他合同或播出使用独立任务。

## 身份与信任边界

服务启动时读取以下六个环境变量。第三方出具人、甲方、乙方须分别保管各自凭据，使用三个不同账号和不同的随机密钥。建议各自产生至少 32 个随机字节，安全交付后仅将各自凭据文本的 UTF-8 SHA-256 十六进制摘要配置到服务端。轮换需重启服务。

| 权限 | 账号 | 凭据摘要 |
| --- | --- | --- |
| 出具人 | `PITCHSIDE_FOOTBALL_ACCEPTANCE_ISSUER_ID` | `PITCHSIDE_FOOTBALL_ACCEPTANCE_ISSUER_TOKEN_SHA256` |
| 甲方 | `PITCHSIDE_FOOTBALL_ACCEPTANCE_A_ID` | `PITCHSIDE_FOOTBALL_ACCEPTANCE_A_TOKEN_SHA256` |
| 乙方 | `PITCHSIDE_FOOTBALL_ACCEPTANCE_B_ID` | `PITCHSIDE_FOOTBALL_ACCEPTANCE_B_TOKEN_SHA256` |

禁止把密钥写进合同、理由、命令行、地址、前端配置或日志。调用层应禁止记录认证请求头和请求正文，并在受控本机边界内使用。未完整配置时 `ready=false`，仅可保存无署名草稿，不能覆盖已由出具人接手的记录。甲乙方账号须与配置完全匹配。输入账号先做 Unicode 兼容归一化及大小写比对以排除重复身份，认证时严格匹配原文。服务不读取通用授权开关。

这是本机工作流。凭据可区分账号，无法核实自然人身份、公司授权或排除账号共用。具备主机及数据库管理权限的人可以改写本机记录。摘要用于内容比对，不能证明生成者身份。本服务不提供合规电子签名或法律效力保证。

## 业务顺序

1. 用 `AcceptanceService(store).get(job_id)` 获取当前报告的 `revision` 和验收事件序号 `seq`。每次写入传回这两个数作为 `expected_revision`、`expected_seq`。冲突时刷新并重新核对。写入使用同一事务追加事件和业务库审计。
2. 出具人用 `save_terms` 留下条款。双方通过 `dispute` 登记争议，可关联原始候选。出具人通过 `resolve` 说明处置依据。选择 `corrected` 时须先通过既有复核功能产生较新报告修订，选择 `dismissed` 时仍须说明理由。争议未结期间暂停发布和签认。
3. 出具人 `publish` 后，双方分别核对同一版报告、限制和证据，再通过 `decide` 提交版本号、摘要和意见。退回必须写明原因。两方均明确确认时记录为 `accepted`。退回、争议、报告修订、条款变化均不能沿用先前意见。所有历史意见在原版本可查。
4. `result.met` 单独记录按约定时长计算的结果。缺少目标品牌、分析未校准、覆盖不全、存在未识别曝光或其他影响判断的限制时为 `null`。即使双方明确接受带限制的观察事实，也不据此判定履约达标。
5. `export(job_id, version=...)` 生成带摘要的 JSON 对象，默认取最新发布版。离线 `verify_export(bundle)` 检查结构、关联、指标和摘要。联机 `verify(bundle)` 还会与本库记录逐项比对并报告 `current`。仅有离线摘要无法排除整体伪造或确认版本仍为最新。

## 如何区分当前与历史

`revision` 是基础分析报告的修订号，`version` 是第三方发布版次，`seq` 是本任务验收事件序号。复核可增加 `revision`，不改验收序号。改合同条款只增加 `seq`，重新发布后才增加 `version`。签认校验这三个值以及发布版的 `sha256`。任一值过期均应重新加载。

假设双方确认了第 1 版，随后基础报告从修订 1 改为修订 2。此时 `history[0].state` 仍为 `accepted`，表示双方当时接受了第 1 版。顶层 `state` 和 `current.state` 都是 `stale`，说明这两份意见对修订 2 无效。再发布时 `current.version` 变为 2，`current.revision` 为 2，`current.decisions` 为空。第 1 版导出包仍可核对，联机核验返回 `current=false`。

存在争议时顶层 `state=disputed`。争议详情和最新限制见顶层 `disputes`、`limitations`，已发布快照保留当时的限制。界面判定是否可以签认应读取顶层 `state`、`ready` 和当前意见，只有 `pending` 且本方还没有意见时可以尝试，最终由服务端在同一事务内复核。

## 字段与调用示例

以下条款为虚构示例。双方各自的调用端只接收本方凭据，第三方出具人单独操作。调用层从受保护的认证通道取得当前请求的身份与凭据，禁止让浏览器持有完整凭据集合。

```python
terms = {
    "contract_id": "contract-1",
    "video_id": "broadcast-1",
    "brand_id": "brand-1",
    "party_a": {"id": "buyer", "name": "广告主"},
    "party_b": {"id": "seller", "name": "播出单位"},
    "metric": "equivalent_seconds",
    "minimum_seconds": "30.00",
    "condition": "gte",
}


# 用当事人实际看过的页面内容提交，冲突后重新核对。
def confirm_reviewed(service, viewed, actor, credential):
    published = viewed["current"]
    return service.decide(
        viewed["job_id"],
        expected_revision=viewed["revision"],
        expected_seq=viewed["seq"],
        actor=actor,
        credential=credential,
        version=published["version"],
        sha256=published["sha256"],
        decision="confirm",
    )
```

| 导出包字段 | 核验对象 |
| --- | --- |
| `job_id, revision, version, seq, status` | 绑定任务、报告修订、发布版次、导出时的事件序号与状态 |
| `snapshot` | 出具人、发布时间、合同、处置记录、完整配置、摘要、报告、证据索引、限制与计算结果 |
| `sha256, report_sha256` | 分别核对整个快照和快照中的基础报告 |
| `source_sha256, frames_sha256` | 原视频及逐帧事件清单的既有指纹。无原片的流任务可为 `null` |
| `decisions` | 每方的 `role, actor, decision, reason, at, version, revision, sha256` |
| `bundle_sha256` | 除该字段外整个导出对象的规范 JSON 摘要，包括意见及导出状态 |

摘要算法采用 UTF-8 编码的 JSON，键名排序、Unicode 直写、分隔符无空白、无尾部换行，禁止非有限浮点数。等效时长按分段质量分数精确求和后与门槛比较，显示秒数保留最多 36 位有效数字。旧报告只有区间等效毫秒时，按其十进制记录求和。原始观察保留在本机业务库，`snapshot.evidence.observations_sha256` 用于关联。完整用例见 `apps/api/tests/test_football_acceptance.py`。

## 保全与恢复

验收扩展同库建表，单独维护结构版本。使用既有 `FootballStore.backup` 和 `FootballStore.restore` 备份并恢复到新文件。恢复后重新构造 `AcceptanceService` 检查扩展结构。备份和报告包都含合同身份与复核记录，保管方应限制访问。原视频、逐帧清单、素材和模型需另行留存，包内的散列不能替代原件。
