"""同屏品牌短轨迹与已确认区间的事件级评价。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.tracks import (
    Event,
    TrackCandidate,
    TrackPoint,
    check_span,
    evaluate_events,
)


def _threshold(value: float) -> float:
    if type(value) not in (float, int) or not 0 < value <= 1:
        raise ConfigError("IoU 阈值须在 (0,1]")
    return float(value)


@STAGES.register(
    "brand-tracks",
    description="同屏品牌择优与镜头内短轨迹关联",
    requires=("cv2", "numpy"),
    extra="infer",
)
class BrandTracks:
    """一个实例只处理一个播出版本。按时间顺序传入每次观察，空画面也要调用。"""

    def __init__(self, *, min_iou: float = 0.25):
        self.min_iou = _threshold(min_iou)
        self._end = 0
        self._counter = 0
        self._last: dict[str, TrackPoint] = {}

    def __call__(
        self, start_ms: int, end_ms: int, cut_id: int | str, candidates: Iterable[TrackCandidate]
    ) -> tuple[TrackPoint, ...]:
        from pitchside_ads.eval.logo_obb import _quad, quad_iou

        check_span(start_ms, end_ms)
        if start_ms < self._end:
            raise ConfigError("轨迹观察不能倒序或重叠")
        if not (
            (type(cut_id) is int and cut_id >= 0) or (isinstance(cut_id, str) and cut_id.strip())
        ):
            raise ConfigError("镜头标识须为非负整数或非空字符串")
        grouped = defaultdict(list)
        ids = set()
        for item in candidates:
            if not isinstance(item, TrackCandidate) or item.candidate_id in ids:
                raise ConfigError("须逐项提供 TrackCandidate，同帧候选标识不能重复")
            ids.add(item.candidate_id)
            try:
                _quad(item.quad)
            except ImportError:
                raise ConfigError(
                    "短轨迹需要 NumPy 和 OpenCV", hint="uv sync --extra infer"
                ) from None
            if item.brand_id is not None:
                grouped[item.brand_id].append(item)

        # 只在整帧成功后替换状态。无栏、未知或漏采会自然中断关联。
        current = {}
        counter = self._counter
        for brand, items in sorted(grouped.items()):
            winner = min(items, key=lambda x: (-x.quality, x.candidate_id))
            old = self._last.get(brand)
            iou = None
            if old and old.end_ms == start_ms and old.cut_id == cut_id:
                iou = quad_iou(_quad(old.quad), _quad(winner.quad))
            if iou is not None and iou >= self.min_iou:
                track_id = old.track_id
            else:
                counter += 1
                track_id = counter
            current[brand] = TrackPoint(
                start_ms,
                end_ms,
                cut_id,
                brand,
                track_id,
                winner.candidate_id,
                tuple(sorted(c.candidate_id for c in items)),
                winner.quad,
                winner.quality,
                iou,
            )
        self._end, self._counter, self._last = end_ms, counter, current
        return tuple(current.values())


@STAGES.register("event-eval", description="按视频与品牌一对一核对事件、时长及频次误差")
class EventEvaluation:
    def __init__(self, *, min_iou: float = 0.5):
        self.min_iou = _threshold(min_iou)

    def __call__(self, predicted: Iterable[Event], truth: Iterable[Event]) -> dict:
        return evaluate_events(predicted, truth, min_iou=self.min_iou)
