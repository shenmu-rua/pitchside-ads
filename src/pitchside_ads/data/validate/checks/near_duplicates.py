"""跨划分近似重复复核，内容完全相同的图继续由 duplicates 负责。"""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.frame_quality import SimilarFrames, signature
from pitchside_ads.data.core.model import PARTS
from pitchside_ads.data.validate.registry import Context, Exported, ImageData, check
from pitchside_ads.data.validate.report import Issue


@check(
    "near-duplicates",
    description="显式启用，跨划分近似重复画面对数与样例",
    cost="heavy",
    gate="post",
    codes=("cross_split_near", "near_pair_count"),
    opt_in=True,
)
class NearDuplicates:
    """避免保存完整像素。每对只算一次，按全量计数，限制明细报告长度。"""

    def __init__(
        self, *, max_hamming: int = 6, max_color_mae: float = 9.0, max_examples: int = 50
    ) -> None:
        if not 1 <= max_examples <= 1000:
            raise ConfigError("相似对样例数须为 1 到 1000")
        self.max_examples = max_examples
        self.hamming = max_hamming
        self.color = max_color_mae
        SimilarFrames(max_hamming, max_color_mae)

    def inspect(self, exported: Exported, ctx: Context) -> Iterator[Issue]:
        indexes = {p: SimilarFrames(self.hamming, self.color) for p in PARTS}
        digests = {}
        pairs = 0
        for sample in ctx.snapshot.iter_samples():
            part = exported.split.assignment.get(sample.id)
            if part is None:
                continue
            image = ImageData(ctx.snapshot.image_path(sample), ctx.cache)
            with Image.open(BytesIO(image.bytes())) as raw:
                sig = signature(raw)
            digest = image.hash()
            for other, index in indexes.items():
                if other == part:
                    continue
                for previous, dist, mae in index.find(sig):
                    if digest == digests[previous]:
                        continue
                    pairs += 1
                    if pairs <= self.max_examples:
                        message = f"{part} 与 {other} 的 {previous} 相似，哈希距离 {dist}/128，颜色平均绝对差 {mae:.2f}"
                        yield Issue(
                            "near-duplicates", "cross_split_near", "warning", message, sample.id
                        )
            digests[sample.id] = digest
            indexes[part].add(sample.id, sig)
        yield Issue(
            "near-duplicates",
            "near_pair_count",
            "info",
            f"跨划分近似重复 {pairs} 对，列出 {min(self.max_examples, pairs)} 对，完全相同另计",
        )
