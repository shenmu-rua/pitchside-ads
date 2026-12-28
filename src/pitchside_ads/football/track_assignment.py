"""空间四角分配。匹配器复用事件评估的增广路径，几何沿用 OBB 评估。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.tracks import Links, TrackCandidate, TrackPoint, _match


def threshold(value: float) -> float:
    if type(value) not in (float, int) or not 0 < value <= 1:
        raise ConfigError("四角 IoU 阈值须在 (0,1]")
    return float(value)


def validate_candidates(items: Iterable[TrackCandidate]) -> tuple[TrackCandidate, ...]:
    from pitchside_ads.eval.logo_obb import _quad

    values = tuple(items)
    seen = set()
    for item in values:
        if not isinstance(item, TrackCandidate) or item.candidate_id in seen:
            raise ConfigError("同帧须提供标识唯一的 TrackCandidate")
        seen.add(item.candidate_id)
        try:
            _quad(item.quad)
        except ImportError:
            raise ConfigError(
                "四角分配需要 NumPy 和 OpenCV", hint="uv sync --extra infer"
            ) from None
    return tuple(sorted(values, key=lambda x: x.candidate_id))


@dataclass(frozen=True, slots=True)
class Pair:
    left: int
    right: int
    iou: float
    ambiguous: bool


def _components(links: Links) -> Iterable[Links]:
    """互斥的小块分别核对同分情形，避免为无关品牌重复分配。"""
    rows = defaultdict(list)
    for i, edges in links.items():
        for j in edges:
            rows[j].append(i)
    seen = set()
    for root in links:
        if root in seen:
            continue
        queue = [root]
        part = {}
        while queue:
            i = queue.pop()
            if i in seen:
                continue
            seen.add(i)
            part[i] = links[i]
            for j in links[i]:
                queue.extend(rows.pop(j, ()))
        yield part


def _solve(links: Links) -> Iterable[Pair]:
    # 只有去掉选中边后仍有相同长度和总分的解，该边才存在全局同分歧义。
    # 保留原行列次序决定的固定分配。这里只标记歧义，绝不查阅跟踪结果或人工身份。
    for block in _components(links):
        chosen = _match(block)
        total = sum(s for _, _, s in chosen)
        for i, j, score in chosen:
            ambiguous = False
            if len(block) > 1 or len(block[i]) > 1:
                alternate = block.copy()
                alternate[i] = {col: s for col, s in block[i].items() if col != j}
                other = _match(alternate)
                ambiguous = len(other) == len(chosen) and sum(s for _, _, s in other) == total
            yield Pair(i, j, float(score), ambiguous)


def assign(
    left: Sequence[TrackPoint | TrackCandidate],
    right: Sequence[TrackCandidate],
    min_iou: float,
    projected: Sequence[tuple[float, ...]] | None = None,
) -> tuple[list[Pair], dict[int, float]]:
    """按调用方的稳定行列顺序，先最大化配对数，再最大化同品牌的四角 IoU 之和。"""
    from pitchside_ads.eval.logo_obb import _quad, quad_iou

    min_iou = threshold(min_iou)
    columns = defaultdict(list)
    for j, item in enumerate(right):
        if item.brand_id is not None:
            columns[item.brand_id].append((j, _quad(item.quad)))
    links = defaultdict(dict)
    best = {}
    for i, item in enumerate(left):
        quad = _quad(item.quad if projected is None else projected[i])
        for j, other in columns[item.brand_id]:
            score = quad_iou(quad, other)
            best[j] = max(score, best.get(j, 0.0))
            if score >= min_iou:
                links[i][j] = Fraction(str(score))
    return sorted(_solve(links), key=lambda p: p.right), best
