"""coverage：每一份是否覆盖了类别表里的全部类别。后置、轻检查。

某一份里一个 head 都没有：验证集上就算不出 head 的指标，测试集上就评估不了模型找 head 的能力。
一张图都没有的份（比例为 0，或者组太少）不在这里检查，划分服务已经告警。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

from pitchside_ads.data.core.model import PARTS
from pitchside_ads.data.validate.registry import Context, Exported, check
from pitchside_ads.data.validate.report import Issue


@check(
    "coverage",
    description="每一份都要覆盖全部类别",
    cost="light",
    gate="post",
    codes=("missing_class",),
)
class Coverage:
    """统计每一份里出现过的类别。"""

    def inspect(self, exported: Exported, ctx: Context) -> Iterator[Issue]:
        """某一份缺少某个类别：错误。"""
        seen: dict[str, set[str]] = defaultdict(set)
        for sample in ctx.snapshot.iter_samples():
            part = exported.split.assignment.get(sample.id)
            if part is not None:
                seen[part].add("")  # 记下这一份有图
                seen[part].update(o.cls for o in sample.objects)
        for part in PARTS:
            if part not in seen:
                continue
            for cls in ctx.classes:
                if cls not in seen[part]:
                    yield Issue("coverage", "missing_class", "error", f"{part} 里一个 {cls} 都没有")
