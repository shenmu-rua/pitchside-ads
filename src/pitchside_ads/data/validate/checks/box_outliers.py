"""只从训练分区拟合各类别的框形状和相对面积，输出待人工复核的排序。"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from heapq import nlargest
from statistics import median

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.validate.registry import Context, Exported, check
from pitchside_ads.data.validate.report import Issue


def _center_scale(values: list[float]) -> tuple[float, float]:
    center = median(values)
    # 至少容忍约 10% 的相对波动，避免同尺寸框较多时微小抖动被放大。
    return center, max(1.4826 * median(abs(x - center) for x in values), math.log(1.1))


@check(
    "box-outliers",
    description="显式启用，训练集按类别复核宽高比与相对面积",
    cost="light",
    gate="post",
    codes=("box_outlier", "box_reference_small"),
    opt_in=True,
)
class BoxOutliers:
    """使用对数宽高比和对数面积占比的中位数绝对偏差。"""

    def __init__(self, *, min_count: int = 12, min_score: float = 4.0, top_k: int = 30) -> None:
        if (
            min_count < 3
            or not 1 <= top_k <= 1000
            or not math.isfinite(min_score)
            or min_score <= 0
        ):
            raise ConfigError("参考框至少 3 个，异常分数下限须为正有限值，候选数须为 1 到 1000")
        self.min_count = min_count
        self.min_score = min_score
        self.top_k = top_k

    def inspect(self, exported: Exported, ctx: Context) -> Iterator[Issue]:
        records = defaultdict(list)
        for sample in ctx.snapshot.iter_samples():
            if exported.split.assignment.get(sample.id) != "train":
                continue
            for i, o in enumerate(sample.objects):
                w, h = o.box.width, o.box.height
                if min(w, h) > 0 and not (o.difficult or o.crowd):
                    records[o.cls].append(
                        (
                            sample.id,
                            i,
                            math.log(w / h),
                            math.log(w * h / (sample.width * sample.height)),
                        )
                    )
        candidates = []
        for cls, items in sorted(records.items()):
            if len(items) < self.min_count:
                yield Issue(
                    "box-outliers",
                    "box_reference_small",
                    "info",
                    f"{cls} 仅 {len(items)} 个有效训练框，少于 {self.min_count}，未拟合",
                )
                continue
            ratio, rs = _center_scale([r for _, _, r, _ in items])
            area, a_s = _center_scale([a for _, _, _, a in items])
            for name, i, r, a in items:
                score = max(abs(r - ratio) / rs, abs(a - area) / a_s)
                if score >= self.min_score:
                    candidates.append((score, name, i, cls, r, a))
        for score, name, i, cls, r, a in nlargest(self.top_k, candidates):
            text = f"{cls} 异常分数 {score:.2f}，宽高比 {math.exp(r):.3f}，占全图 {math.exp(a):.3%}"
            yield Issue("box-outliers", "box_outlier", "warning", text, name, i)
