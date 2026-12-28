"""短轨迹契约与按播出版本、品牌核对事件的纯计算函数。时间单位为毫秒。"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import isfinite

from pitchside_ads.common.errors import ConfigError


def _id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("视频、候选和品牌标识须为非空字符串")


def check_span(start: int, end: int) -> None:
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ConfigError("须提供非负整数毫秒的正时长区间")


@dataclass(frozen=True, slots=True)
class TrackCandidate:
    candidate_id: str
    brand_id: str | None
    quad: tuple[float, ...]
    quality: float

    def __post_init__(self):
        _id(self.candidate_id)
        if self.brand_id is not None:
            _id(self.brand_id)
        if type(self.quality) not in (float, int) or not 0 <= self.quality <= 1:
            raise ConfigError("候选质量须在 [0,1]")
        if (
            not isinstance(self.quad, (tuple, list))
            or len(self.quad) != 8
            or not all(type(v) in (float, int) and isfinite(v) for v in self.quad)
        ):
            raise ConfigError("须提供八个有限数表示原帧四角点")
        object.__setattr__(self, "quad", tuple(float(v) for v in self.quad))


@dataclass(frozen=True, slots=True)
class TrackPoint:
    start_ms: int
    end_ms: int
    cut_id: str | int
    brand_id: str
    track_id: int
    candidate_id: str
    candidate_ids: tuple[str, ...]
    quad: tuple[float, ...]
    quality: float
    association_iou: float | None


@dataclass(frozen=True, slots=True)
class Event:
    video_id: str
    brand_id: str
    start_ms: int
    end_ms: int

    def __post_init__(self):
        _id(self.video_id)
        _id(self.brand_id)
        check_span(self.start_ms, self.end_ms)


def events_from_report(report: dict) -> tuple[Event, ...]:
    """沿用核算后有效区间的边界，保留切镜分开的相邻事件。"""
    try:
        video = report["video_id"]
        _id(video)
        return tuple(
            Event(video, group["brand_id"], segment["start_ms"], segment["end_ms"])
            for group in report["brands"]
            for segment in group["intervals"]
        )
    except (KeyError, TypeError):
        raise ConfigError("缺少核算结果中的视频、品牌或有效区间") from None


type Indexed = dict[int, Event]
type Links = dict[int, dict[int, Fraction]]


def _edges(pred: Indexed, truth: Indexed, threshold: Fraction) -> Links:
    """按起点扫描，当前事件只与另一侧尚未结束的事件尝试配对。"""
    starts = sorted(
        (e.start_ms, side, i, e)
        for side, events in enumerate((pred, truth))
        for i, e in events.items()
    )
    active = ({}, {})
    ends = ([], [])
    links = defaultdict(dict)
    for start, side, i, e in starts:
        other = 1 - side
        while ends[other] and ends[other][0][0] <= start:
            _, j = heappop(ends[other])
            del active[other][j]
        for j, b in active[other].items():
            overlap = min(e.end_ms, b.end_ms) - start
            union = max(e.end_ms, b.end_ms) - min(e.start_ms, b.start_ms)
            iou = Fraction(overlap, union)
            if iou >= threshold:
                p, t = (i, j) if not side else (j, i)
                links[p][t] = iou
        active[side][i] = e
        heappush(ends[side], (e.end_ms, i))
    return links


def _match(links: Links) -> list[tuple[int, int, Fraction]]:
    """逐个加入预测，先最大化配对数，再最大化配对的总时间 IoU。"""
    owner = {}  # 真值下标 -> 当前预测下标
    for root in sorted(links):
        # 此前配对最优，不存在能严格提高总 IoU 的交替环。
        # 到达旧预测时，其原先的真值将改配给前驱，扣除该旧边的得分。
        gain = {root: Fraction(0)}
        prev = {}
        queue = deque([root])
        free = None
        while queue:
            p = queue.popleft()
            for t, score in links[p].items():
                candidate = gain[p] + score
                if t not in owner:
                    if free is None or candidate > free[0]:
                        free = candidate, p, t
                else:
                    old = owner[t]
                    candidate -= links[old][t]
                    if old not in gain or candidate > gain[old]:
                        gain[old] = candidate
                        prev[old] = p, t
                        queue.append(old)
        if free is not None:
            _, p, t = free
            owner[t] = p
        else:
            # 无法增加配对数时，允许新预测替换较差的旧配对，或保持不变。
            p = max(gain, key=gain.get)
        while p != root:
            p, t = prev[p]
            owner[t] = p
    return sorted((p, t, links[p][t]) for t, p in owner.items())


def _duration(events: Indexed) -> int:
    end = total = 0
    for e in sorted(events.values(), key=lambda x: x.start_ms):
        total += max(0, e.end_ms - max(end, e.start_ms))
        end = max(end, e.end_ms)
    return total


def _metrics(p: int, t: int, hits: int, p_ms: int, t_ms: int) -> dict:
    return {
        "predicted_count": p,
        "truth_count": t,
        "tp": hits,
        "fp": p - hits,
        "fn": t - hits,
        "precision": hits / p if p else None,
        "recall": hits / t if t else None,
        "f1": 2 * hits / (p + t) if p + t else None,
        "predicted_ms": p_ms,
        "truth_ms": t_ms,
        "duration_error_ms": p_ms - t_ms,
        "count_error": p - t,
    }


def evaluate_events(predicted: Iterable[Event], truth: Iterable[Event], *, min_iou: float) -> dict:
    if type(min_iou) not in (float, int) or not 0 < min_iou <= 1:
        raise ConfigError("事件 IoU 阈值须在 (0,1]")
    threshold = Fraction(str(min_iou))
    grouped = defaultdict(lambda: ({}, {}))
    unmatched = (set(), set())
    for side, events in enumerate((predicted, truth)):
        for i, event in enumerate(events):
            if not isinstance(event, Event):
                raise ConfigError("须逐项提供 Event 对象")
            grouped[event.video_id, event.brand_id][side][i] = event
            unmatched[side].add(i)
    groups, matches = [], []
    for (video_id, brand_id), (a, b) in sorted(grouped.items()):
        identity = {"video_id": video_id, "brand_id": brand_id}
        pairs = _match(_edges(a, b, threshold))
        for p, t, score in pairs:
            unmatched[0].remove(p)
            unmatched[1].remove(t)
            start = a[p].start_ms - b[t].start_ms
            end = a[p].end_ms - b[t].end_ms
            matches.append(
                {
                    **identity,
                    "predicted_index": p,
                    "truth_index": t,
                    "iou": float(score),
                    "start_error_ms": start,
                    "end_error_ms": end,
                    "duration_error_ms": end - start,
                }
            )
        metrics = _metrics(len(a), len(b), len(pairs), _duration(a), _duration(b))
        groups.append(
            {
                **identity,
                **metrics,
                "abs_duration_error_ms": abs(metrics["duration_error_ms"]),
                "abs_count_error": abs(metrics["count_error"]),
            }
        )
    n = len(groups)
    summary = _metrics(
        len(matches) + len(unmatched[0]),
        len(matches) + len(unmatched[1]),
        len(matches),
        sum(g["predicted_ms"] for g in groups),
        sum(g["truth_ms"] for g in groups),
    )
    summary.update(
        duration_mae_ms=sum(g["abs_duration_error_ms"] for g in groups) / n if n else None,
        count_mae=sum(g["abs_count_error"] for g in groups) / n if n else None,
        mean_iou=sum(m["iou"] for m in matches) / len(matches) if matches else None,
    )
    return {
        "schema": "football-event-eval-v1",
        "min_iou": min_iou,
        "summary": summary,
        "groups": groups,
        "matches": matches,
        "unmatched_predicted": sorted(unmatched[0]),
        "unmatched_truth": sorted(unmatched[1]),
    }
