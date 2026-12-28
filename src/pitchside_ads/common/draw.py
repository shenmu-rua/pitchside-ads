"""在图片上画框和文字：错误样例图、以后的推理结果图都用它。

中文标签需要中文字体。Pillow 自带的默认字体没有中文，会画成方框，所以按常见的位置找一个系统字体
（Windows 的微软雅黑、macOS 的苹方、Linux 的 Noto CJK 或文泉驿），也可以用环境变量 PITCHSIDE_FONT 指定。
都找不到时退回默认字体，由调用者决定标签写什么（比如改用英文类别名）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ENV_FONT = "PITCHSIDE_FONT"
FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
)


@dataclass(frozen=True)
class DrawBox:
    """要画的一个框：坐标（显示方向的绝对像素）、标签、颜色。"""

    box: tuple[float, float, float, float]
    label: str
    color: str = "red"


def find_font() -> Path | None:
    """找一个能显示中文的字体：先看环境变量 PITCHSIDE_FONT，再按常见位置找；找不到时返回 None。"""
    candidates = [os.environ.get(ENV_FONT, ""), *FONT_CANDIDATES]
    return next((Path(c) for c in candidates if c and Path(c).is_file()), None)


def draw_boxes(
    image: Path, boxes: list[DrawBox], out: Path, *, font_size: int = 14, min_side: int = 480
) -> None:
    """把框和标签画在图片上，另存为 out。

    图片先按 EXIF 转成显示方向，和坐标一致。小图先放大到短边至少 min_side 像素，标签才不会挤成一团；
    标签放在框的上方，放不下就放到框里；超出右边界时往左挪。
    """
    with Image.open(image) as raw:
        canvas = ImageOps.exif_transpose(raw).convert("RGB")
    scale = max(1.0, min_side / min(canvas.size))
    if scale > 1:
        canvas = canvas.resize((round(canvas.width * scale), round(canvas.height * scale)))
    path = find_font()
    font = ImageFont.truetype(str(path), font_size) if path else ImageFont.load_default()
    pen = ImageDraw.Draw(canvas)
    width = max(1, round(min(canvas.size) / 200))
    for item in boxes:
        x1, y1, x2, y2 = (v * scale for v in item.box)
        pen.rectangle((x1, y1, x2, y2), outline=item.color, width=width)
        left, top, right, bottom = pen.textbbox((0, 0), item.label, font=font)
        w, h = right - left + 4, bottom - top + 4
        tx = min(max(0.0, x1), max(0.0, canvas.width - w))
        ty = y1 - h if y1 - h >= 0 else y1
        pen.rectangle((tx, ty, tx + w, ty + h), fill=item.color)
        pen.text((tx + 2 - left, ty + 2 - top), item.label, fill="white", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)
