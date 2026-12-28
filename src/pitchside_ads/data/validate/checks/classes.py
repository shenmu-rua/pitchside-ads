"""classes：目标的类别是否在类别表里。轻检查。"""

from __future__ import annotations

from collections.abc import Iterator

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.validate.registry import Context, check
from pitchside_ads.data.validate.report import Issue


@check(
    "classes", description="类别必须在类别表里", cost="light", gate="pre", codes=("unknown_class",)
)
class Classes:
    """检查每个目标的类别。类别不在表里，导出时没法编号，是错误。"""

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """检查一个样本的全部目标。"""
        for i, obj in enumerate(sample.objects):
            if obj.cls not in ctx.classes:
                message = f"第 {i + 1} 个目标的类别“{obj.cls}”不在类别表里"
                yield Issue(
                    "classes", "unknown_class", "error", message, sample.id, i, "drop_object"
                )
