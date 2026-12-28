"""仅训练使用的局部阴影与眩光。调用者保留原仿射随机流和语义掩膜。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import hash_file

if TYPE_CHECKING:
    import numpy as np

PROTOCOL = "board-local-exposure-v1"
_STRIP = 64


def local_exposure(
    image: np.ndarray,
    *,
    seed: int,
    index: int,
    epoch: int,
    box: tuple[int, int, int, int],
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """只处理有效画幅的 RGB。index、epoch 从零计数，valid 是额外的像素有效性布尔图。

    返回图像及采样类型。未触发时复用只读缓存。禁止将广告栏真值作为 valid。
    """
    import cv2
    import numpy as np

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[-1] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("需要非空 uint8 RGB 图像")
    left, top, right, bottom = box
    if (
        any(type(v) is not int for v in box)
        or not 0 <= left < right <= image.shape[1]
        or not 0 <= top < bottom <= image.shape[0]
    ):
        raise ValueError("有效画幅坐标须为图像内部的非空整数矩形")
    if valid is not None and (
        not isinstance(valid, np.ndarray)
        or valid.dtype != np.bool_
        or valid.shape != image.shape[:2]
    ):
        raise ValueError("额外有效性掩膜须为同尺寸的单通道布尔图")
    if any(type(v) is not int or not 0 <= v < 2**32 for v in (seed, index, epoch)):
        raise ValueError("种子、帧序号与轮次须为非负 32 位整数")

    # 使用原始序号，禁止从原有 rng 派生或消耗随机数。
    rng = np.random.default_rng([13, seed, index, epoch])
    if rng.random() >= 1 / 3:
        return image, "skipped"
    h, w = bottom - top, right - left
    u, v = rng.uniform(0.2, 0.8, 2)
    angle = rng.uniform(-np.pi, np.pi)
    width = rng.uniform(0.03, 0.12) * w
    xx = (np.arange(w, dtype=np.float32) - float(u) * w) * np.float32(np.cos(angle))
    yy = (np.arange(h, dtype=np.float32) - float(v) * h) * np.float32(np.sin(angle))
    t = np.arange(256, dtype=np.float32) / 255
    if rng.random() < 0.5:
        effect = "shadow"
        levels = 255 * rng.uniform(0.50, 0.80) * np.power(t, rng.uniform(1.15, 1.60))
    else:
        effect = "glare"
        veil = rng.uniform(0.30, 0.60)
        levels = 255 * (veil + (1 - veil) * np.power(t, rng.uniform(0.75, 1.0)))
    lut = np.rint(levels).clip(0, 255).astype(np.uint8)

    # 每次只生成一条浮点权重带，命中有效像素后才复制缓存。其余区域保持原值。
    out = image
    for y in range(0, h, _STRIP):
        rows = slice(top + y, top + min(y + _STRIP, h))
        roi = rows, slice(left, right)
        a = xx[None, :] + yy[y : y + _STRIP, None]
        a /= width
        a += 0.5
        np.clip(a, 0.0, 1.0, out=a)
        if valid is not None:
            a *= valid[roi]
        if not a.any():
            continue
        if out is image:
            out = image.copy(order="C")
        src = image[roi]
        if a.min() == 1.0:
            cv2.LUT(src, lut, dst=out[roi])
            continue
        transition = 3 - 2 * a
        a *= a
        a *= transition
        cv2.blendLinear(src, cv2.LUT(src, lut), 1 - a, a, dst=out[roi])
    return out, effect


class LocalExposure:
    """每次训练独立计数。每个原始序号每轮只允许出现一次。"""

    def __init__(self, args: dict, boxes: list[tuple[int, int, int, int]]):
        self.seed = args["seed"]
        self.imgsz = args["imgsz"]
        self.epochs = args["epochs"]
        self.boxes = tuple(boxes)
        self.counts = {"shadow": 0, "glare": 0, "skipped": 0}
        self.seen: set[tuple[int, int]] = set()
        self.source_sha256 = hash_file(Path(__file__))
        if not boxes:
            raise ConfigError("局部光照缺少训练图有效画幅")

    def __call__(self, image: np.ndarray, index: int, epoch: int) -> np.ndarray:
        key = epoch, index
        if not 0 <= epoch < self.epochs or not 0 <= index < len(self.boxes) or key in self.seen:
            raise ConfigError("局部光照的轮次或帧序号越界、重复")
        result, effect = local_exposure(
            image, seed=self.seed, index=index, epoch=epoch, box=self.boxes[index]
        )
        self.counts[effect] += 1
        self.seen.add(key)
        return result

    def evidence(self) -> dict:
        if len(self.seen) != self.epochs * len(self.boxes):
            raise ConfigError("未逐轮覆盖全部局部光照训练帧")
        if hash_file(Path(__file__)) != self.source_sha256:
            raise ConfigError("局部光照源码在训练过程中发生了变化")
        return {
            "protocol": PROTOCOL,
            "source_sha256": self.source_sha256,
            "seed": self.seed,
            "imgsz": self.imgsz,
            "samples": len(self.seen),
            **self.counts,
        }
