# 比赛录像与受控直播的时间采样

## 验证条件

通用视频帧源按帧号和标称帧率估时。变帧率、切镜或重连会改变实际间距。本阶段用解码时间戳界定区间，连续视频逐帧检查明显切镜。先以合成录像和可控的断流替身核对帧序号、区间、缺口和退出原因，要求区间左闭右开、不重叠，缺口计入零秒，重连有界且不泄漏地址。后续在同源人工标注视频上比较 2、5、10 帧每秒的时长误差、事件召回、误报和处理耗时。默认参数用于工程试跑，不能据此证明切镜或曝光准确率。

## 接口

```python
from dataclasses import asdict
from pathlib import Path
from threading import Event

from pitchside_ads.football.media import open_media, stream_source

stop = Event()
source = Path("match.webm")
# 直播由运维服务持有 presets，任务只提交已登记的键
# source = stream_source("stadium", presets)
with open_media(source, sample_fps=5.0, stop=stop) as reader:
    for sample in reader:
        process(sample.image, sample.frame_index, sample.start_ms, sample.end_ms, sample.cut_id)
    metadata = asdict(reader.stats)
```

核心环境可发现 `media-sampler`。解码需要 infer 可选依赖和 OpenCV 的 FFmpeg 后端。仅接受本地 Path 或由 `stream_source(key, presets)` 构建的来源。应用只允许操作者选择预设键，不能把用户的 URL 或映射传进来。只接入公开路径、无凭据的 RTSP、HTTP 或 HTTPS 地址，拒绝用户信息、查询串、片段和控制字符。原生解码器诊断可能包含公开路径，禁止在路径中嵌入秘密。运维须限制出站网络与重定向目标。文件先核对常见自包含视频的容器标识，拦截播放列表和可识别的外部引用。容器筛查不能替代上传大小、资源配额与解码隔离。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| sample_fps | 5.0 | 时间网格的每秒采样数，额外保留镜头首帧 |
| max_gap_ms | 500 | 相邻解码时间戳超过此间隔即断段 |
| cut_threshold | 0.42 | 相邻缩略帧三个颜色通道的平均绝对差除以 255，达到阈值就分段 |
| max_duration_ms | 0 | 从第一张解码帧起允许的时间跨度，0 表示不限 |
| stream_clock | pts | 直播默认使用源时间戳。显式选择 arrival 才按单调时钟记录读帧完成时间 |
| timeout_ms | 5000 | 每次直播打开与读取的 FFmpeg 超时 |
| max_retries | 2 | 整个任务额外重试次数，0 表示一次也不重试 |
| retry_ms | 500 | 重试等待，停止信号可中断 |

## 时间与缺口

- 文件在每次成功读取后取 `CAP_PROP_POS_MSEC`，保留原始偏移，舍入到毫秒。拒绝缺失、非有限、负数、重复和倒退的源时间戳。直播使用每次连接的首帧作为该段的原点，`source_ms` 保留原始源时戳。重连后从上段末次观测加实际断档耗时开始，重连缺口只记入未监测时段。
- `stream_clock="arrival"` 的 `time_base` 为 `arrival_monotonic`，`clock_estimated` 为真，`source_ms` 为空。同毫秒内多帧合并并计数。网络抖动、解码缓冲与处理速度都可能影响估计，只供监测，不参加正式连续计时对照。
- `frame_index` 是从 0 起的成功解码序号，重连后继续计数。采样以分段首帧为锚点，取每个非空时间格的首个解码帧。按下一次采样、切镜或时长上限关闭区间，分辨率变化也开始新镜头。明显切镜和缺口使 `cut_id` 递增，`gap_before_ms` 记录缺口。快速摇摄、闪光、渐变和局部 LED 换画仍需复核。
- 断档、停止、重连耗尽只计至上次观测，不用上一帧补空白。没有正时长的末样本不输出，计入 `dropped_tails`。文件正常读尽时，用最近最多九个有效帧间隔的中位数估计末帧宽度。只有一帧时可用有效标称帧率推定，不能推定时报错。推定项标记 `end_estimated`，仍受时长上限约束。
- `declared_frames` 只用于进度参考。按成功解码帧数记 `decoded_frames`，文件读尽后核对 `declared_mismatch`。容器估计和实际帧数不一致时保留差异，不补帧，不凭该差异认定损坏或推断丢帧数。OpenCV 返回读取结束时无法始终区分正常结尾和截断，应结合源文件信息复核。

## 退出与资源

顺序读取，只保留当前解码帧、前一缩略图及尚未确定结束时间的采样帧。调用方须逐项消费，并在退出上下文后读取最终统计。停止由 `stop.set()` 发出，正在进行的网络打开或读取受后端超时约束。没有有效解码、源时间异常或配置错误会显式失败。成功读到部分直播后重试耗尽，保留已确认区间并标记断流。

`stop_reason` 包括 `eof`（录像读取结束）、`duration_limit`（到达时限）、`stopped`（停止）、`disconnected`（断流耗尽）、`closed`（调用方提前退出）和 `error`（失败）。`disconnects` 计有画面后失联的连接数，`retries` 计重试次数，`reconnects` 计重新取得画面的次数。未恢复的末端断流没有下一帧确认缺口长度，只记录异常与最后成功时间。
