"""demo 预测器：不加载任何模型，模拟一个会犯错的模型（ADR 0026）。

它读图片旁边的标注文件（YOLO 格式：.../images/a.jpg 对应 .../labels/a.txt），再加上确定的“错误”：
漏掉一部分目标、框偏一点、偶尔认错类别、偶尔多出一个重复框或背景误报，还有一些低置信度的杂框。
这样没有显卡、没装框架的电脑上，评估、错误分析、阈值选择也能走通，而且每一种错误都有。
同样的图片和种子，预测结果完全相同。它的指标没有任何意义，只用来走通流程。
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from PIL import Image, ImageOps

from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS


def label_path(image: Path) -> Path | None:
    """图片对应的 YOLO 标注文件：把路径里最后一个 images 换成 labels，扩展名换成 .txt。

    图片不在 images/ 目录下时没有对应的标注，返回 None：这时只模拟背景误报和低置信度的杂框。
    """
    parts = list(Path(image).parts)
    if "images" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")


@PREDICTORS.register(
    "demo",
    simulated=True,
    description="不加载模型：按图片旁边的标注加上错误，模拟一个会犯错的模型（测试、没有显卡时用）",
)
class DemoPredictor:
    """演示用的预测器。

    Args:
        model: 模型（平台传入），用它的类别表。
        conf: 置信度阈值，低于它的框不输出。
        seed: 随机种子。
        miss: 每个目标被漏掉的概率。
        swap: 认错类别的概率。
        background: 每张图多出一个背景误报的概率。
    """

    def __init__(
        self,
        model: ModelEntry,
        *,
        conf: float = 0.25,
        seed: int = 0,
        miss: float = 0.15,
        swap: float = 0.1,
        background: float = 0.3,
    ) -> None:
        self.classes = list(model.card.classes)
        self.conf, self.seed = conf, seed
        self.miss, self.swap, self.background = miss, swap, background

    def predict(self, images: list[Path | Image.Image]) -> list[list[Detection]]:
        """每张图一个预测列表。"""
        return [
            self._one(image if isinstance(image, Image.Image) else Path(image)) for image in images
        ]

    def _one(self, image: Path | Image.Image) -> list[Detection]:
        if isinstance(
            image, Image.Image
        ):  # 内存里的图像（比如视频的一帧）旁边没有标注：只有误报和杂框
            rng = random.Random(f"{self.seed}:{hashlib.md5(image.tobytes()).hexdigest()}")
            width, height = image.size
            label = None
        else:
            rng = random.Random(f"{self.seed}:{image.name}")
            with Image.open(image) as raw:
                width, height = ImageOps.exif_transpose(raw).size  # 和标注一样按显示方向
            label = label_path(image)
        found: list[Detection] = []
        lines = label.read_text(encoding="utf-8").splitlines() if label and label.is_file() else []
        for line in lines:
            k, x1, y1, w, h = _label_box(line, width, height)
            if rng.random() < self.miss:
                continue  # 漏检
            cls = self.classes[int(k)]
            if rng.random() < self.swap and len(self.classes) > 1:
                cls = rng.choice([c for c in self.classes if c != cls])  # 认错类别
            dx, dy = rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.08, 0.08) * h  # 框偏一点
            found.append(
                self._box(cls, rng.uniform(0.55, 0.97), x1 + dx, y1 + dy, w, h, width, height)
            )
            if rng.random() < 0.05:  # 偶尔多出一个重复框
                found.append(
                    self._box(cls, rng.uniform(0.3, 0.5), x1 - dx, y1 - dy, w, h, width, height)
                )
        if rng.random() < self.background:  # 背景误报
            w, h = rng.uniform(0.05, 0.2) * width, rng.uniform(0.05, 0.2) * height
            found.append(
                self._box(
                    rng.choice(self.classes),
                    rng.uniform(0.3, 0.7),
                    rng.uniform(0, width - w),
                    rng.uniform(0, height - h),
                    w,
                    h,
                    width,
                    height,
                )
            )
        for _ in range(2):  # 低置信度的杂框：画精确率-召回率曲线时会用到
            w, h = rng.uniform(0.05, 0.2) * width, rng.uniform(0.05, 0.2) * height
            found.append(
                self._box(
                    rng.choice(self.classes),
                    rng.uniform(0.001, 0.2),
                    rng.uniform(0, width - w),
                    rng.uniform(0, height - h),
                    w,
                    h,
                    width,
                    height,
                )
            )
        return sorted((d for d in found if d.score >= self.conf), key=lambda d: -d.score)

    @staticmethod
    def _box(
        cls: str, score: float, x1: float, y1: float, w: float, h: float, width: int, height: int
    ) -> Detection:
        """裁剪到图内的框。"""
        x1, y1 = max(0.0, x1), max(0.0, y1)
        return Detection(cls, score, x1, y1, min(float(width), x1 + w), min(float(height), y1 + h))


def _label_box(line: str, width: int, height: int) -> tuple[int, float, float, float, float]:
    """仅供模拟评估，轮廓和旋转框转换为外接水平框。"""
    cls, *fields = line.split()
    coords = list(map(float, fields))
    if len(coords) == 4:
        cx, cy, w, h = coords
        left, top = cx - w / 2, cy - h / 2
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[::2], coords[1::2]
        left, top = min(xs), min(ys)
        w, h = max(xs) - left, max(ys) - top
    else:
        raise ValueError("模拟评估需要 YOLO 水平框或多边形标签")
    return int(cls), left * width, top * height, w * width, h * height
