# 足球视频与单帧分析

## 基线和验收

基线为逐帧分割后人工整理结果，容易重复计算同帧多块牌面，或把断流和未执行的品牌检索当成有效观察。编排器在原始时间轴上单遍处理，每个播出版本独立建立轨迹。用合成图和可控预测器离线验收。

- 两帧各 500 毫秒，同一品牌各有两处标志。可见栏面和该品牌时长都应为 1000 毫秒。同帧多处的质量只取最优值。跨镜头或缺口须重开轨迹，缺口不计时。
- 无栏、缺标志模型、无图库、图库拒识和接受品牌可分别查到。候选第一名未被接受时不能形成该品牌的时间或金额。
- 单图保留检测结果和证据，起止均为零，无时间观察、费率和计价。原图、叠加图和掩膜同尺寸，文件摘要及帧清单摘要可复算。达到预算只保留数据，明确标记缺图。
- 流程取消、解码失败、预测器输出错误、时间冲突、目录已占用均不得发布新报告或改写旧帧。工程验证不评估真实比赛精度、商业价格或履约。

## 输入与结果

```python
from pitchside_ads.football.analysis import AnalysisConfig, run_analysis
from pitchside_ads.football.exposure import Rules

result = run_analysis(
    source=video_path,
    media_root=job_directory,
    video_id=broadcast_id,
    board=board_model,
    logo=logo_model,
    gallery=brand_matcher,
    rules=Rules(),
    rates=(),
    source_sha256=verified_source_sha256,
    config=AnalysisConfig(media={"sample_fps": 5.0}),
)
```

- `source` 可传本地录像 Path、受控 `stream_source` 或已校正方向的 Pillow 图片。图片由调用方可靠解码。也可改传 `reader`，由调用方打开和关闭 MediaReader。两者恰选一个。禁止把外部地址字符串当输入。来源摘要及模型归档由调用方提供，编排器不记录直播地址。
- 模型由服务预先加载，接受 `CalibratedPredictor` 的 `segment` 和可选 `obb` 接口。图库可选，使用 `brand-dino` 的 `match` 与 `evidence`。每个任务只加载一次。配置可传 AnalysisConfig 或同名字段的字典。`media`、`board_logos`、`quality`、`tracks` 字典分别交给对应的注册插件校验。已打开的 reader 自带媒体配置。
- `stop` 为线程 Event，主动取消抛 AnalysisCancelled。`on_progress` 接收关键字 `processed_frames`、`processed_ms`、`progress_ratio`。毫秒数为实际观察总长，比例根据已知的声明帧数估算，未知则为 null。调用方在成功发布后确认最终完成。
- `result.frames` 逐帧记录原始时钟、片段、尺寸、栏面并集、标志定位及拒绝原因、匹配、质量、轨迹和文件摘要。`observations` 可按 Candidate 和 Observation 的同名参数恢复，供复核重算。`report` 为注册的 exposure 阶段输出。`summary` 记录媒体统计、阶段、证据、限制和时长。四者可直接转成 JSON。
- `media_root` 是任务独占目录，不能已有 frames 子目录。以原分辨率保存 JPEG 原帧和叠加预览、二值 PNG 掩膜。JPEG 有损，源文件摘要须单独保留。`max_evidence_bytes` 默认 512 MiB，限制三类编码图片总字节数。零表示不保存图片。首组无法容纳后不再写入后续图片，三类路径及摘要均为空。真实写盘错误使任务失败。帧清单采用 canonical_json 的 UTF-8 字节 SHA-256。
- 每帧只给已裁正且通过几何检查的标志分配曝光候选。Candidate.score 按曝光规则取非负品牌分数，原始余弦保存在 match.score，负值或无分数时核算分数为零。标志检测置信度独立保存在标志的 score。只有 match.brand_id 参与品牌归属，best_id 保留用于复核。图库缺失时仍保留未归属候选。曝光的 unknown_ms 包含未归属候选，empty_board_ms 表示栏面可见但没有候选。缺模型时不能据此推断没有标志。另查 summary.unsearched_ms 和 unknown_brand_ms 区分未执行与检索拒识。
- 单图可有确认匹配，曝光报告保持为空。视频只在 board_pixels 大于零时累计有效观察的栏面时长。coverage_complete 只描述播出时间覆盖，evidence_complete 单独说明图像是否齐备。calibrated 默认为假，不能根据有权重或有匹配自行变更。断流、截断、估算时钟、缺失证据、未校准或其他限制须随结果展示。没有人工确认前不得将示例规则或参考估值解释为履约结论。
