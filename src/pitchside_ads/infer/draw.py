"""绘制：把预测画到图上（ADR 0029）。预测只产出统一格式的结果，画成什么样是这里的事。

框架自带的绘制用 OpenCV 写字，OpenCV 内置的字体没有中文，“未戴安全帽”会变成一串问号；人多的时候标签互相遮挡；
每次运行颜色都不一样。把“预测”和“绘制”分开之后，绘制可以专心做好几件事：

- 中文标签：用 Pillow 加载中文字体写字，文字取自数据集配置的 display_names；没有中文字体时退回类别名，不画方框；
- 颜色只有一个来源：类别按类别表的顺序取固定的颜色，保存的图、视频、以后的桌面端都一样；
- 随图片尺寸缩放：线宽和字号按图片大小计算，4K 画面和 640 画面都清楚；
- 标签避让：先试框的上方，放不下或者和已经放好的标签重叠，就换到下方、框内，再不行就往下错开；
- 文字渲染缓存：同样的标签只渲染一次，实时画面里每秒几十帧，不用每帧重新排版文字。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from pitchside_ads.common.draw import find_font
from pitchside_ads.models.prediction import Detection

PALETTE = (
    "#E5484D",
    "#3E63DD",
    "#30A46C",
    "#F76B15",
    "#8E4EC6",
    "#12A594",
    "#D6409F",
    "#978365",
    "#0090FF",
    "#5B5BD6",
)
BASE_SIDE = 640  # 640 像素的图上：线宽 2、字号 14；更大的图按比例放大

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Placement:
    """一个预测框的标签放在哪：标签框 (x1, y1, x2, y2) 与文字。"""

    detection: Detection
    label: Box
    text: str


class Renderer:
    """把预测画到图上。一个 Renderer 对应一个模型（一张类别表），可以连续画很多帧。

    Args:
        classes: 类别表，顺序决定颜色。
        display_names: 类别 → 显示名（数据集配置里的 display_names）；没写的用类别名。
    """

    def __init__(self, classes: Sequence[str], display_names: dict[str, str] | None = None) -> None:
        self.font_path = find_font()
        names = display_names or {}
        # 没有中文字体时用类别名：宁可显示 head，也不要显示一串方框
        self.names = {c: (names.get(c, c) if self.font_path else c) for c in classes}
        self.colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(classes)}
        self._fonts: dict[int, ImageFont.ImageFont] = {}
        self._labels: dict[tuple[str, int, str], Image.Image] = {}
        self.renders = 0  # 实际渲染过几次标签文字（缓存命中时不增加）

    def sizes(self, image_size: tuple[int, int]) -> tuple[int, int]:
        """这张图上的线宽和字号。"""
        scale = max(image_size) / BASE_SIDE
        return max(1, round(2 * scale)), max(10, round(14 * scale))

    def layout(
        self, image_size: tuple[int, int], detections: Sequence[Detection]
    ) -> list[Placement]:
        """为每个预测框安排标签的位置，互相不重叠（放不开时尽量少重叠）。置信度高的先挑位置。"""
        width, height = image_size
        _, font_size = self.sizes(image_size)
        font = self._font(font_size)
        placed: list[Placement] = []
        for det in sorted(detections, key=lambda d: -d.score):
            text = f"{self.names.get(det.cls, det.cls)} {det.score:.2f}"
            left, top, right, bottom = font.getbbox(text)
            w, h = right - left + 6, bottom - top + 6
            x = min(max(0.0, det.x1), max(0.0, width - w))
            candidates = [det.y1 - h, det.y2, det.y1]  # 框的上方、下方、框内的顶部
            candidates += [det.y2 + h * k for k in range(1, 6)]  # 都不行就往下错开
            best = None
            for y in candidates:
                box = (x, y, x + w, y + h)
                if y < 0 or y + h > height:
                    continue
                if not any(_overlap(box, p.label) for p in placed):
                    best = box
                    break
                best = best or box
            placed.append(
                Placement(det, best or (x, max(0.0, det.y1), x + w, max(0.0, det.y1) + h), text)
            )
        return placed

    def draw(self, image: Image.Image, detections: Sequence[Detection]) -> Image.Image:
        """画好框和标签，返回新的图像（原图不变）。"""
        canvas = image.convert("RGB").copy()
        pen = ImageDraw.Draw(canvas)
        line, font_size = self.sizes(canvas.size)
        placements = self.layout(canvas.size, detections)
        for p in placements:
            pen.rectangle(
                p.detection.box, outline=self.colors.get(p.detection.cls, PALETTE[0]), width=line
            )
        for p in placements:
            label = self._label(p.text, font_size, self.colors.get(p.detection.cls, PALETTE[0]))
            canvas.paste(label, (round(p.label[0]), round(p.label[1])))
        return canvas

    def _font(self, size: int) -> ImageFont.ImageFont:
        if size not in self._fonts:
            self._fonts[size] = (
                ImageFont.truetype(str(self.font_path), size)
                if self.font_path
                else ImageFont.load_default()
            )
        return self._fonts[size]

    def _label(self, text: str, size: int, color: str) -> Image.Image:
        """渲染一个标签（底色加白字），同样的文字、字号、颜色只渲染一次。"""
        key = (text, size, color)
        if key not in self._labels:
            font = self._font(size)
            left, top, right, bottom = font.getbbox(text)
            label = Image.new("RGB", (right - left + 6, bottom - top + 6), color)
            ImageDraw.Draw(label).text((3 - left, 3 - top), text, fill="white", font=font)
            self._labels[key] = label
            self.renders += 1
        return self._labels[key]


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
