"""readable：图片能不能完整解码。重检查：要读出整张图并解码。结论只取决于文件内容，可以缓存。

文件被截断、下载到一半、根本不是图片，读尺寸时（只读文件头）往往发现不了，训练到一半才崩。
这里真的解码一遍：Pillow 的 load() 会读完全部像素，截断的文件会报错。
"""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO

from PIL import Image

from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import Context, ImageData, check
from odplatform.data.validate.report import Issue


@check(
    "readable",
    description="图片能完整解码",
    cost="heavy",
    gate="pre",
    codes=("unreadable",),
    cacheable=True,
)
class Readable:
    """逐张解码图片。打不开或解码失败是错误，建议丢弃这个样本。"""

    def visit(self, sample: Sample, ctx: Context, image: ImageData) -> Iterator[Issue]:
        """解码一张图片。"""
        try:
            with Image.open(BytesIO(image.bytes())) as decoded:
                decoded.load()  # 读完全部像素：截断的文件在这里才会暴露
        except (OSError, SyntaxError, ValueError) as exc:  # Pillow 对坏文件会抛出这几种错误
            yield Issue(
                "readable",
                "unreadable",
                "error",
                f"无法解码：{exc}",
                sample.id,
                None,
                "drop_sample",
            )
