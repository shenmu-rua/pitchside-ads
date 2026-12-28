# 同屏品牌短轨迹与曝光事件核对

## 目的和验收

同一品牌可同时出现在多处，LED 也可能切换内容。把相邻帧的所有框都计为独立事件会虚增频次，跨缺帧沿用品牌则会虚增时长。本阶段保留同屏证据，只关联相邻且同一镜头内已经确认的品牌。轨迹只供回溯，最终曝光区间仍由[曝光核算](football-exposure.md)按原始候选和复核结果计算。

合成验收要求同画面同一品牌只产生一个代表，切镜、断档或未知不续接。小规模随机事件与穷举的一对一配对数及总时间 IoU 必须相同。正式评价应按比赛隔离真值，比较同一来源在不同采样率下的事件精确率、召回率、每品牌时长和频次误差。默认空间与时间阈值未校准，不能替代真实比赛结果。

## 关联

```python
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.tracks import TrackCandidate

tracker = STAGES.get("brand-tracks")(min_iou=0.25)
candidate = TrackCandidate("c1", "A", (10, 20, 40, 20, 40, 30, 10, 30), 0.8)
rows = tracker(0, 200, 0, [candidate])
```

每个播出版本重新创建实例。依次传入毫秒起点、终点、镜头标识和该帧候选，空画面也要传空列表。时间区间左闭右开，不能重叠或倒序。只传入已通过筛选的候选，未知品牌用 `None`。质量取同一套未重复加权的测量结果。

每个品牌保留质量最大的一处，平分按候选 ID 升序取首项。输出包含全部同品牌 `candidate_ids`、获选 `candidate_id`、原帧四角点和质量。前一帧同品牌代表存在、镜头相同、前段结束等于本段开始且精确四边形 IoU 达到阈值时延续 `track_id`。各品牌按名称排序，从 1 起分配新编号。`association_iou` 为可比较时的空间 IoU，其他情况为空。实例仅记住上一帧的品牌代表。

同一品牌的两块牌质量交替时，获选位置可能跳变并重开轨迹。因此轨迹编号不能用作物理广告位 ID 或直接换算频次。未知、空帧、切镜和断档不补时，不使用未来帧推断当前品牌。

## 事件评估

```python
from pitchside_ads.football.tracks import Event, events_from_report

predicted = events_from_report(report)
truth = [Event("video", "A", 12000, 18000)]
evaluation = STAGES.get("event-eval")(min_iou=0.50)(predicted, truth)
```

`events_from_report` 从正式核算结果的 `brands[].intervals` 读取有效区间，保留切镜边界。也可直接传两组 Event。两组必须使用相同播出版本、时基、审核范围和最短时长规则。未纳入真值审核的范围应在评估前排除。

- 只在相同 `video_id` 和 `brand_id` 内配对。时间 IoU 为交集毫秒数除以并集毫秒数，刚好相接时为 0。只保留达到阈值的边，先最大化一对一匹配数，再最大化总时间 IoU。使用有理数比较和可重新分配既有配对的增广路径，避免先取最高 IoU 后漏配。
- 预测或真值重复时，每条事件独立参与频次和匹配。未匹配预测为误报，未匹配真值为漏报。各组时长分别按区间并集求和，避免重叠时长重复累计。不同品牌的累计时长可超过视频时长。
- 返回 `summary`、`groups`、`matches`、`unmatched_predicted` 和 `unmatched_truth`。下标从零开始，指向原输入。匹配记录包含时间 IoU 与起、止、时长的有符号误差，方向均为预测减真值。
- 每组时长与频次报告有符号误差和绝对误差。总体 `duration_mae_ms`、`count_mae` 在两侧出现过的所有视频与品牌组合上对绝对误差等权平均，避免正负抵消。精确率为 TP / (TP + FP)，召回率为 TP / (TP + FN)，F1 为 2TP / (2TP + FP + FN)。分母为零的指标为 `None`。
