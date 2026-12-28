"""可见广告栏语义分割的 CPU 数据缓存与成对增强。只读锁定版本的训练副本。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.core.errors import AnnotationError, ImageReadError
from pitchside_ads.data.core.image import IMAGE_SUFFIXES
from pitchside_ads.data.core.model import check_sample_id

if TYPE_CHECKING:
    import numpy as np

    from pitchside_ads.train.registry import TrainJob


def _libraries():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ConfigError("广告栏数据处理需要 OpenCV 和 NumPy，请安装 train 依赖组") from exc
    return cv2, np


def _paths(folder: Path, sid: str) -> tuple[Path, Path]:
    try:
        if not isinstance(sid, str) or ":" in sid or "\x00" in sid:
            raise ValueError
        rel = Path(check_sample_id(sid))
        if rel.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError
    except ValueError as exc:
        raise AnnotationError(f"训练副本样本路径不合法：{sid!r}") from exc
    image = folder / "images" / rel
    label = folder / "labels" / rel.with_suffix(".txt")
    for path, kind in ((image, "images"), (label, "labels")):
        if not path.resolve().is_relative_to(folder.resolve() / kind):
            raise AnnotationError(f"样本路径超出分区目录：{path}")
    return image, label


def _visible_mask(path: Path, height: int, width: int) -> np.ndarray:
    """原图上逐行栅格化。单行内的往返桥保留孔洞，各行重叠部分取并集。"""
    cv2, np = _libraries()
    try:
        rows = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise AnnotationError(f"读不到栏面标注 {path}：{exc}") from exc
    mask = np.zeros((height, width), dtype=np.uint8)
    for line, text in enumerate(rows, start=1):
        parts = text.split()
        if not parts:  # 空文件表示确认没有目标，缺文件则报错
            continue
        where = f"{path} 第 {line} 行"
        if parts[0] != "0" or len(parts) < 7 or len(parts) % 2 != 1:
            raise AnnotationError(f"{where} 需要类别 0 和至少三对轮廓坐标")
        try:
            points = np.asarray(parts[1:], dtype=np.float64).reshape(-1, 2)
        except ValueError as exc:
            raise AnnotationError(f"{where} 轮廓坐标不是数字") from exc
        if not np.isfinite(points).all() or points.min() < 0 or points.max() > 1:
            raise AnnotationError(f"{where} 坐标必须是 [0, 1] 内的有限数")
        xy = np.rint(points * (width, height)).clip(0, (width - 1, height - 1)).astype(np.int32)
        if cv2.contourArea(xy) == 0:
            raise AnnotationError(f"{where} 轮廓在原图上面积为零")
        cv2.fillPoly(mask, [xy], 1)
    return mask


def _resize(
    image: np.ndarray, mask: np.ndarray, imgsz: int, *, content_boxes=None
) -> tuple[np.ndarray, np.ndarray]:
    cv2, np = _libraries()
    h, w = mask.shape
    scale = imgsz / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    dw, dh = -size[0] % 32, -size[1] % 32
    pad = dh // 2, dh - dh // 2, dw // 2, dw - dw // 2
    rgb = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    target = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST_EXACT)
    rgb = cv2.copyMakeBorder(rgb, *pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    target = cv2.copyMakeBorder(target, *pad, cv2.BORDER_CONSTANT, value=0)
    if content_boxes is not None:
        content_boxes.append((pad[2], pad[0], pad[2] + size[0], pad[0] + size[1]))
    return np.ascontiguousarray(rgb), np.ascontiguousarray(target)


def load_frames(
    job: TrainJob,
    part: str,
    imgsz: int,
    *,
    content_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """按划分中的样本顺序缓存 uint8 RGB 和 0/1 掩膜，长边缩放后对齐至 32 倍数。"""
    if part not in ("train", "val"):
        raise ConfigError("广告栏语义分割只允许 train 和 val 分区")
    if type(imgsz) is not int or imgsz <= 0:
        raise ConfigError("imgsz 必须是正整数")
    if job.task != "segment" or job.classes != ("board",):
        raise ConfigError("广告栏语义分割要求 segment 任务且唯一类别为 board")
    ids = job.version.split().ids(part)
    if not ids:
        raise ConfigError(f"{part} 分区没有样本")
    _, np = _libraries()
    folder = job.data_yaml.parent / part
    frames = []
    for sid in ids:
        image, label = _paths(folder, sid)
        try:
            with Image.open(image) as source:
                rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
        # 训练框架会在 Pillow 无法识别图片时尝试可选解码器，该模块也可能缺失。
        except (OSError, ValueError, ImportError) as exc:
            raise ImageReadError(f"无法读取训练图片 {image}：{exc}") from exc
        target = _visible_mask(label, *rgb.shape[:2])
        frames.append(_resize(rgb, target, imgsz, content_boxes=content_boxes))
    return frames


def augment(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, *, degrees: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """共用一次仿射变换，只对 RGB 做光照和色彩扰动。缓存数组始终只读。"""
    cv2, np = _libraries()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng 必须是 numpy.random.Generator")
    if (
        not isinstance(image, np.ndarray)
        or not isinstance(mask, np.ndarray)
        or mask.ndim != 2
        or image.shape != (*mask.shape, 3)
        or not mask.size
        or image.dtype != np.uint8
        or mask.dtype != np.uint8
        or mask.max() > 1
    ):
        raise ValueError("需要同尺寸 uint8 RGB 图像与 0/1 单通道掩膜")
    if type(degrees) not in (float, int) or not 0 <= degrees <= 180:
        raise ValueError("旋转幅度须在 0 至 180 度之间")
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D(
        ((w - 1) / 2, (h - 1) / 2), rng.uniform(-degrees, degrees), rng.uniform(0.8, 1.2)
    )
    matrix[:, 2] += rng.uniform(-0.08, 0.08, 2) * (w, h)
    if rng.random() < 0.5:
        matrix[0] *= -1
        matrix[0, 2] += w - 1

    # 用逐通道查找表避免整图浮点副本。亮度 ±18，反差 ±15%，通道增益 ±6%。
    levels = (np.arange(256)[:, None] - 128) * rng.uniform(0.85, 1.15)
    levels = (levels + 128 + rng.uniform(-18, 18)) * rng.uniform(0.94, 1.06, 3)
    lut = np.rint(levels).clip(0, 255).astype(np.uint8).reshape(256, 1, 3)
    adjusted = cv2.LUT(image, lut)
    rgb = cv2.warpAffine(
        adjusted, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)
    )
    target = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(target)
