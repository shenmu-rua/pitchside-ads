"""duplicates：内容完全相同的图片。重检查：要算每个文件的内容哈希。前置、后置两道关口都查。

同一张图出现两次（复制粘贴、重复导出），训练时它的权重翻倍；如果两份分别进了训练集和测试集，
测试集就泄漏了。按内容哈希比较：文件名不同、内容一样也能发现。

- 前置关口：后出现的重复图报警告，建议丢弃（保留按样本身份排在前面的那一个）；
- 后置关口：重复图如果没被清洗掉、又被分进了不同的份，就是测试集泄漏，报错误。
"""

from __future__ import annotations

from collections.abc import Iterator

from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.validate.registry import Context, Exported, ImageData, check
from pitchside_ads.data.validate.report import Issue


@check(
    "duplicates",
    description="内容完全相同的图片；跨划分的重复是测试集泄漏",
    cost="heavy",
    gate="both",
    codes=("duplicate", "cross_split_duplicate"),
)
class Duplicates:
    """记下每张图的内容哈希，后出现的重复图报告警告，建议丢弃。"""

    def __init__(self) -> None:
        self.first: dict[str, str] = {}  # 内容哈希 → 第一次出现的样本

    def visit(self, sample: Sample, ctx: Context, image: ImageData) -> Iterator[Issue]:
        """看这张图的内容以前有没有出现过。"""
        digest = image.hash()
        if digest in self.first:
            message = f"与 {self.first[digest]} 内容完全相同"
            yield Issue(
                "duplicates", "duplicate", "warning", message, sample.id, None, "drop_sample"
            )
        else:
            self.first[digest] = sample.id

    def inspect(self, exported: Exported, ctx: Context) -> Iterator[Issue]:
        """后置：内容相同的图分在了不同的份里，就是测试集泄漏。"""
        parts: dict[str, tuple[str, str]] = {}  # 内容哈希 → (第一次见到的样本, 它所在的份)
        for sample in ctx.snapshot.iter_samples():
            part = exported.split.assignment.get(sample.id)
            if part is None:
                continue
            digest = ImageData(ctx.snapshot.image_path(sample), ctx.cache).hash()
            first = parts.setdefault(digest, (sample.id, part))
            if first[1] != part:
                message = f"与 {first[1]} 里的 {first[0]} 内容相同：测试集泄漏"
                yield Issue("duplicates", "cross_split_duplicate", "error", message, sample.id)
