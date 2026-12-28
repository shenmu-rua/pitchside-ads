"""boxes：框是否越界、宽高是否为零或过小。轻检查，只看样本清单里的坐标和图片尺寸。"""

from __future__ import annotations

from collections.abc import Iterator

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.validate.registry import Context, check
from pitchside_ads.data.validate.report import Issue


@check(
    "boxes",
    description="框越界、宽高为零或过小",
    cost="light",
    gate="pre",
    codes=("out_of_bounds", "degenerate", "too_small"),
)
class Boxes:
    """检查每个框。

    Args:
        min_size: 宽或高小于这个像素数的框算“过小”。
    """

    def __init__(self, *, min_size: float = 2.0) -> None:
        self.min_size = min_size

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """检查一个样本的全部框。宽高为零是错误（丢弃目标）；越界是警告（裁剪框）；过小是警告（丢弃目标）。"""
        for i, obj in enumerate(sample.objects):
            box, n = obj.box, i + 1
            if box.width <= 0 or box.height <= 0:
                message = f"第 {n} 个框宽或高为 0（{box.width:g}×{box.height:g}）"
                yield Issue("boxes", "degenerate", "error", message, sample.id, i, "drop_object")
                continue
            over = max(-box.x1, -box.y1, box.x2 - sample.width, box.y2 - sample.height)
            if over > 0:
                message = f"第 {n} 个框超出图片 {over:g} 像素"
                yield Issue("boxes", "out_of_bounds", "warning", message, sample.id, i, "clip_box")
            if box.width < self.min_size or box.height < self.min_size:
                message = (
                    f"第 {n} 个框只有 {box.width:g}×{box.height:g} 像素（小于 {self.min_size:g}）"
                )
                yield Issue("boxes", "too_small", "warning", message, sample.id, i, "drop_object")
