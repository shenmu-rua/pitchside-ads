# 开发录像的复核回流

## 基线与验收

直接把复核中排除的候选变成训练负样本，会把同帧其他标志一并抹掉，也可能把保留比赛带入训练。这里只生成只读证据的独立副本和待标清单。验收要求同一帧多次复核只入池一次，每次排除均能追溯到报告修订和原始候选。预标只进建议字段，所有样本保持 unlabeled。授权、来源或图片不符时不得发布部分结果。

## 授权与输入

使用完整的[本机报告目录](football-report-export.md)，不能传压缩包。先由数据负责人根据整场比赛登记、来源许可和保留集隔离记录单独准备授权文件，不从输入报告自动推导许可。下列摘要占位符须替换为真实的 64 位小写 SHA-256。

```json
{
 "schema":"football-development-v1",
 "version":"development-03",
 "matches":{"a":"train","b":"val","c":"test"},
 "reserved_sha256":[],
 "recordings":[{
   "match_id":"a","video_id":"feed-a","use":"development",
   "approval":"rights-021","source_sha256":"录像摘要",
   "manifest_sha256":"独立保存的报告清单摘要"
 }]
}
```

同一比赛的不同播出必须共用 match_id。matches 按整个实验登记三份分区，recordings 只列允许开发的训练录像，每份录像只登记一个当前报告。reserved_sha256 用于已知保留来源或截图摘要，必须提供列表，缺少已知保留样本时可为空。名单核对不识别未如实登记的比赛，也不能证明许可合法性。对训练和保留集另做近重复检查。

```powershell
uv run --no-sync python -m pitchside_ads.cli.football_feedback --approval permits.json --target runs/review-03 report-a report-b
```

默认仅提取人工复核中 exclude=true 的原始帧。额外指定 `--all-frames` 时对已获授权录像提取全部观察，便于对尚未标注的图片做主动选图。源文件每个摘要、报告重算、帧标识、像素尺寸与文件摘要都要匹配。选中的帧缺图、未登记、重复来源、直播、单图、跨分区、缺少源文件指纹和摘要冲突会停止发布。再次执行必须选用新目录。

输出 `pool.json` 和 `images/`。相同 RGB 像素在同一场内去重，所有排除记录保留在 events 中，跨比赛重图拒收。可用的栏内标志四角和分数仅作为 proposals。另存 CLI 返回的 pool_sha256 以备下次读取核验。原始录像、外部地址和复核人员私人信息不会写入池。池版本独立于正式数据集版本，不会触发训练。误报是否减少须在冻结的独立验证比赛上比较相同类别与阈值的前后结果，不能从回流量推算。
