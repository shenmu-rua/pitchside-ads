"""labels：样本有没有标注。轻检查。

“未标注”的图如果留在训练集里，导出时没有标签文件，训练框架会把它当成“图里没有目标”的负样本，
模型就学到了“这里没有人”。所以提示丢弃它，除非确认它真的没有目标（那应当标成“无目标”）。
"""

from __future__ import annotations

from collections.abc import Iterator

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.validate.registry import Context, check
from pitchside_ads.data.validate.report import Issue


@check("labels", description="还没有标注的样本", cost="light", gate="pre", codes=("unlabeled",))
class Labels:
    """检查样本的标注状态。"""

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """未标注的样本：警告，建议丢弃。"""
        if sample.status == "unlabeled":
            message = "还没有标注：留在训练集里会被当成“图里没有目标”"
            yield Issue("labels", "unlabeled", "warning", message, sample.id, None, "drop_sample")
