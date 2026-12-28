"""单图清晰度与亮度复核，按配置明确启用。"""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO

from PIL import Image

from pitchside_ads.data.core.frame_quality import Thresholds, measure
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.validate.registry import Context, ImageData, check
from pitchside_ads.data.validate.report import Issue


@check(
    "image-quality",
    description="显式启用，清晰度、过暗与过亮复核",
    cost="heavy",
    gate="pre",
    codes=("blurry", "too_dark", "too_bright", "quality_decode"),
    cacheable=True,
    opt_in=True,
)
class ImageQuality:
    """同一文件的同一参数可安全使用平台的内容缓存。"""

    def __init__(
        self,
        *,
        min_sharpness: float = 20.0,
        min_brightness: float = 25.0,
        max_brightness: float = 235.0,
    ) -> None:
        self.limits = Thresholds(min_sharpness, min_brightness, max_brightness)

    def visit(self, sample: Sample, ctx: Context, image: ImageData) -> Iterator[Issue]:
        try:
            with Image.open(BytesIO(image.bytes())) as frame:
                q = measure(frame)
        except (OSError, ValueError, SyntaxError, ImportError):
            yield Issue(
                "image-quality",
                "quality_decode",
                "error",
                "图片无法解码，请先检查文件完整性",
                sample.id,
            )
            return
        text = {
            "blurry": f"清晰度 {q.sharpness:.2f} 低于 {self.limits.min_sharpness:g}",
            "too_dark": f"平均亮度 {q.brightness:.2f} 低于 {self.limits.min_brightness:g}",
            "too_bright": f"平均亮度 {q.brightness:.2f} 高于 {self.limits.max_brightness:g}",
        }
        for code in self.limits.flags(q):
            yield Issue(
                "image-quality", code, "warning", text[code], sample.id, None, "drop_sample"
            )
