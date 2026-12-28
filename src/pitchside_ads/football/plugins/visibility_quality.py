"""从原帧测量可见面积、位置和清晰度。权重预览与曝光复算使用同一组规则。"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, hypot, isfinite, prod, sqrt
from typing import TYPE_CHECKING

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.exposure import Rules
from pitchside_ads.football.registry import STAGES

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class VisibilityQuality:
    area_ratio: float
    position: float
    clarity: float
    coverage: float
    quad_px: float
    visible_px: float
    edge_rms: float
    support_pixels: int
    insufficient_support: bool
    other_brands: int
    weights: dict[str, float]
    quality: float
    parameters: dict[str, float | int | str]
    version: str = "visibility-quality-v1"
    calibrated: bool = False


def _edges(image: Image.Image, mask: np.ndarray, q: np.ndarray) -> tuple[int, float]:
    """只使用九个像素中心均落在可见标志内部的 Sobel 邻域。"""
    import cv2
    import numpy as np

    left, top = (max(0, floor(v)) for v in q.min(axis=0))
    right, bottom = (min(n, ceil(v)) for n, v in zip(image.size, q.max(axis=0), strict=True))
    if right - left < 3 or bottom - top < 3:
        return 0, 0.0
    x = np.arange(left, right) + 0.5
    y = np.arange(top, bottom)[:, None] + 0.5
    inside = mask[top:bottom, left:right].copy()
    if cv2.contourArea(q, oriented=True) < 0:
        q = q[::-1]
    for i, (x1, y1) in enumerate(q.astype(np.float64)):
        x0, y0 = q[i - 1]
        inside &= (x1 - x0) * (y - y0) >= (y1 - y0) * (x - x0)
    support = cv2.erode(
        inside.astype(np.uint8), None, borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    count = int(support.sum())
    if not count:
        return 0, 0.0
    gray = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)[support]
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)[support]
    return count, sqrt(float(np.mean(gx * gx + gy * gy, dtype=np.float64)))


@STAGES.register(
    "visibility-quality",
    description="可见标志面积、中心度、清晰度与同屏干扰试算（未校准）",
    requires=("cv2", "numpy"),
    extra="infer",
)
class VisibilityMeasure:
    def __init__(self, *, full_edge_rms: float = 32.0, min_support: int = 1) -> None:
        if (
            type(full_edge_rms) not in (int, float)
            or not isfinite(full_edge_rms)
            or full_edge_rms <= 0
        ):
            raise ConfigError("满分梯度须为正有限数")
        if type(min_support) is not int or min_support < 1:
            raise ConfigError("最少支持像素数须为正整数")
        self.full_edge_rms = float(full_edge_rms)
        self.min_support = min_support

    def __call__(
        self,
        image: Image.Image,
        mask: np.ndarray,
        quad: tuple[float, ...],
        *,
        rules: Rules,
        other_brands: int = 0,
    ) -> VisibilityQuality:
        try:
            import cv2
            import numpy as np
        except ImportError:
            raise ConfigError(
                "质量测量需要 OpenCV 和 NumPy", hint="uv sync --extra infer"
            ) from None

        from pitchside_ads.eval.logo_obb import _quad
        from pitchside_ads.football.plugins.board_logos import _coverage

        if not isinstance(image, Image.Image) or image.mode != "RGB" or min(image.size) < 1:
            raise ConfigError("质量测量需要非空 Pillow RGB 原帧")
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != bool
            or mask.shape != (image.height, image.width)
        ):
            raise ConfigError("可见掩膜须为与原帧同高宽的二维 bool 数组")
        if not isinstance(rules, Rules) or type(other_brands) is not int or other_brands < 0:
            raise ConfigError("须指定曝光规则和非负整数形式的其他品牌数")
        q = _quad(quad)
        quad_px = cv2.contourArea(q)
        coverage = _coverage(mask, q, quad_px)
        visible_px = min(quad_px * coverage, float(image.width * image.height))
        area_ratio = visible_px / (image.width * image.height)
        moments = cv2.moments(q)
        if not moments["m00"]:
            raise ConfigError("标志四边形面积过小，无法计算质心")
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        position = max(
            0.0, 1 - hypot(2 * cx / image.width - 1, 2 * cy / image.height - 1) / sqrt(2)
        )

        count, edge_rms = _edges(image, mask, q)
        insufficient = count < self.min_support
        clarity = 0.0 if insufficient else min(1.0, edge_rms / self.full_edge_rms)

        # 保留供 Candidate 使用的原始三项。只做情景预览，正式核算按复核后品牌集合重算。
        base = Fraction(str(rules.position_floor))
        values = {
            "area": min(1, Fraction(str(area_ratio)) / Fraction(str(rules.full_area_ratio))),
            "position": base + (1 - base) * Fraction(str(position)),
            "clarity": Fraction(str(clarity)),
            "clutter": 1 / (1 + Fraction(str(rules.clutter_penalty)) * other_brands),
        }
        return VisibilityQuality(
            area_ratio=area_ratio,
            position=position,
            clarity=clarity,
            coverage=coverage,
            quad_px=quad_px,
            visible_px=visible_px,
            edge_rms=edge_rms,
            support_pixels=count,
            insufficient_support=insufficient,
            other_brands=other_brands,
            weights={k: float(v) for k, v in values.items()},
            quality=float(prod(values.values())),
            parameters={
                "rules_version": rules.version,
                "full_edge_rms": self.full_edge_rms,
                "min_support": self.min_support,
                "full_area_ratio": rules.full_area_ratio,
                "position_floor": rules.position_floor,
                "clutter_penalty": rules.clutter_penalty,
            },
        )
