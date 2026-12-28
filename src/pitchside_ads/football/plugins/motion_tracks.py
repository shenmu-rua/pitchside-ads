"""可选的逐目标匀速跟踪。只用于离线对照，原分析仍使用 brand-tracks。"""

from __future__ import annotations

from collections.abc import Iterable
from math import fsum

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES
from pitchside_ads.football.track_assignment import assign, threshold, validate_candidates
from pitchside_ads.football.tracks import TrackCandidate, TrackPoint, check_span


def _shift(old: TrackPoint, earlier: TrackPoint | None, start: int, motion: bool):
    elapsed = start - old.start_ms
    history = old.start_ms - earlier.start_ms if earlier else None
    dx = dy = 0.0
    mode = "static"
    if motion and earlier:
        # 以观测起点算时间差，平移上一帧四角，保留朝向、尺度和形状。
        ratio = elapsed / history
        dx, dy = ((fsum(old.quad[i::2]) - fsum(earlier.quad[i::2])) * ratio / 4 for i in (0, 1))
        mode = "velocity"
    elif motion:
        mode = "warmup"
    quad = tuple(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(old.quad))
    return quad, {
        "track_id": old.track_id,
        "candidate_id": old.candidate_id,
        "brand_id": old.brand_id,
        "mode": mode,
        "dx": dx,
        "dy": dy,
        "elapsed_ms": elapsed,
        "history_ms": history,
    }


@STAGES.register(
    "motion-tracks",
    description="按同品牌四角全局分配短轨迹，可选匀速预测，仅供跟踪对照",
    requires=("cv2", "numpy"),
    extra="infer",
)
class MotionTracks:
    """每个实例只处理一份播出。逐帧传入所有候选，包括空帧。"""

    def __init__(self, *, min_iou: float = 0.25, motion: bool = True):
        self.min_iou = threshold(min_iou)
        if type(motion) is not bool:
            raise ConfigError("motion 须为布尔值")
        self.motion = motion
        self._end = 0
        self._cut = None
        self._counter = 0
        self._last: tuple[TrackPoint, ...] = ()
        self._older: dict[int, TrackPoint] = {}
        self.last_predictions: tuple[dict, ...] = ()
        self.last_links: tuple[dict, ...] = ()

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
        valid = validate_candidates(candidates)
        current = [c for c in valid if c.brand_id is not None]
        reset = None
        if self._cut is None:
            reset = "first_frame"
        elif self._end != start_ms:
            reset = "gap"
        elif self._cut != cut_id:
            reset = "cut"
        brands = {c.brand_id for c in current}
        previous = () if reset else tuple(p for p in self._last if p.brand_id in brands)
        projected, predictions = [], []
        for old in previous:
            quad, detail = _shift(old, self._older.get(old.track_id), start_ms, self.motion)
            projected.append(quad)
            predictions.append(detail)
        pairs, best = assign(previous, current, self.min_iou, projected)
        chosen = {p.right: p for p in pairs}
        points, links = [], []
        counter = self._counter
        for j, item in enumerate(current):
            pair = chosen.get(j)
            if pair:
                old = previous[pair.left]
                tid = old.track_id
                raw = quad_iou(_quad(old.quad), _quad(item.quad))
                reason = "linked"
            else:
                counter += 1
                tid = counter
                raw = None
                if reset:
                    reason = reset
                elif j not in best:
                    reason = "no_same_brand"
                elif best[j] < self.min_iou:
                    reason = "below_threshold"
                else:
                    reason = "one_to_one"
            points.append(
                TrackPoint(
                    start_ms,
                    end_ms,
                    cut_id,
                    item.brand_id,
                    tid,
                    item.candidate_id,
                    (item.candidate_id,),
                    item.quad,
                    item.quality,
                    raw,
                )
            )
            links.append(
                {
                    "candidate_id": item.candidate_id,
                    "track_id": tid,
                    "reason": reason,
                    "previous_track_id": tid if pair else None,
                    "previous_candidate_id": previous[pair.left].candidate_id if pair else None,
                    "raw_iou": raw,
                    "assignment_iou": pair.iou if pair else None,
                    "best_iou": best.get(j),
                    "ambiguous": bool(pair and pair.ambiguous),
                }
            )
        # 只有整帧成功后才提交状态。空帧、未确认和不同品牌均不能借走原轨迹。
        self._last = tuple(sorted(points, key=lambda x: x.track_id))
        self._older = {p.track_id: p for p in previous}
        self._end, self._cut, self._counter = end_ms, cut_id, counter
        self.last_links, self.last_predictions = tuple(links), tuple(predictions)
        return tuple(points)
