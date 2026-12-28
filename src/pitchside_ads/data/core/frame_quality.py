"""足球抽帧和数据质检共用的像素测量。只依赖 Pillow，不保存原始帧。"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageOps, ImageStat

from pitchside_ads.common.errors import ConfigError


@dataclass(frozen=True, slots=True)
class FrameQuality:
    """清晰度和平均亮度在显示方向上计算。"""

    sharpness: float
    brightness: float


@dataclass(frozen=True, slots=True)
class Thresholds:
    min_sharpness: float
    min_brightness: float
    max_brightness: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.min_sharpness)
            or self.min_sharpness < 0
            or not 0 <= self.min_brightness < self.max_brightness <= 255
        ):
            raise ConfigError("清晰度下限须为非负有限值，亮度上下限须在 0 到 255 内且递增")

    def flags(self, q: FrameQuality) -> tuple[str, ...]:
        flags = []
        if q.sharpness < self.min_sharpness:
            flags.append("blurry")
        if q.brightness < self.min_brightness:
            flags.append("too_dark")
        if q.brightness > self.max_brightness:
            flags.append("too_bright")
        return tuple(flags)


def measure(image: Image.Image) -> FrameQuality:
    """最大边限制到 640。四邻域拉普拉斯响应缩放至 8 位，去边后还原方差尺度。"""
    gray = ImageOps.exif_transpose(image).convert("L")
    gray.thumbnail((640, 640), Image.Resampling.LANCZOS)
    width, height = gray.size
    brightness = ImageStat.Stat(gray).mean[0]
    if min(gray.size) < 3:
        return FrameQuality(0.0, brightness)
    laplace = gray.filter(
        ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=8, offset=128)
    )
    variance = ImageStat.Stat(laplace.crop((1, 1, width - 1, height - 1))).var[0]
    return FrameQuality(max(0.0, variance * 64), brightness)


@dataclass(frozen=True, slots=True)
class Signature:
    """128 位 dHash 以及 8×8 RGB 缩略图，后者防止纯色画面都被判成相同。"""

    bits: int
    colors: bytes


def signature(image: Image.Image) -> Signature:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    small = rgb.resize((9, 9), Image.Resampling.LANCZOS).convert("L").tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            i = 9 * y + x
            bits = bits << 2 | (small[i] > small[i + 1]) << 1 | (small[i] > small[i + 9])
    return Signature(bits, rgb.resize((8, 8), Image.Resampling.BOX).tobytes())


def pixel_difference(a: bytes, b: bytes) -> float:
    """相同尺寸、通道的缩略图之间的平均绝对差。"""
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


class SimilarFrames:
    """半径 r 内的 dHash 至少共享 r+1 段中的一段，先按段索引再核对完整距离。"""

    def __init__(self, max_hamming: int, max_color_mae: float) -> None:
        if (
            type(max_hamming) is not int
            or not 0 <= max_hamming <= 12
            or not 0 <= max_color_mae <= 255
        ):
            raise ConfigError("128 位感知哈希的距离上限须为 0 到 12，平均颜色差上限须为 0 到 255")
        self.radius = max_hamming
        self.mae = max_color_mae
        self.keys: dict[tuple[int, int], list[str]] = defaultdict(list)
        self.signatures: dict[str, Signature] = {}

    def _keys(self, bits: int) -> Iterator[tuple[int, int]]:
        n = self.radius + 1
        for i in range(n):
            lo, hi = i * 128 // n, (i + 1) * 128 // n
            yield i, (bits >> lo) & ((1 << (hi - lo)) - 1)

    def add(self, name: str, frame: Signature) -> None:
        if name in self.signatures:
            raise ValueError(f"帧身份重复：{name}")
        self.signatures[name] = frame
        for key in self._keys(frame.bits):
            self.keys[key].append(name)

    def find(self, frame: Signature) -> Iterator[tuple[str, int, float]]:
        seen = set()
        for key in self._keys(frame.bits):
            for name in self.keys.get(key, ()):
                if name in seen:
                    continue
                seen.add(name)
                ref = self.signatures[name]
                distance = (ref.bits ^ frame.bits).bit_count()
                if distance <= self.radius:
                    mae = pixel_difference(ref.colors, frame.colors)
                    if mae <= self.mae:
                        yield name, distance, mae
