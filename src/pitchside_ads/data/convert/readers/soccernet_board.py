"""SoccerNet-Banner 公开版。调色板索引 1 为栏面，2 为球网，3 为遮挡。"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData

logger = logging.getLogger(__name__)


@READERS.register(
    "soccernet_board",
    description="SoccerNet-Banner：将可见栏面索引掩膜转为原图轮廓",
    requires=("cv2", "numpy"),
    extra="infer",
)
def read_boards(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取分区内成对 PNG。缺少掩膜时拒绝将未标注图片计入负样本。"""
    if READERS.missing("soccernet_board"):
        raise ConfigError("读取 SoccerNet-Banner 需要 OpenCV 和 NumPy，请安装 infer 依赖组")
    if missing_label != "unlabeled":
        raise ConfigError("SoccerNet-Banner 须逐图提供索引掩膜，请设置 missing_label: unlabeled")
    images, labels = src / "images", src / "labels"
    names = {p.relative_to(images) for p in images.rglob("*.png")}
    masks = {p.relative_to(labels) for p in labels.rglob("*.png")}
    if not names or names != masks:
        raise AnnotationError(
            f"图片与掩膜须非空且成对，缺标 {len(names - masks)}，缺图 {len(masks - names)}"
        )
    samples = []
    for name in sorted(names):
        if len(name.parts) != 2 or name.parts[0] not in {"train", "valid", "test"}:
            raise AnnotationError(f"{name} 必须位于 train、valid 或 test 分区下")
        info = read_image_info(images / name)
        try:
            with Image.open(labels / name) as im:
                if (
                    im.format != "PNG"
                    or im.size != (info.width, info.height)
                    or im.mode != "P"
                    or im.getextrema()[1] > 3
                ):
                    raise AnnotationError(f"{name} 需要同尺寸的 0–3 索引色 PNG 掩膜")
                objects = _objects(im, name)
        except (OSError, ImportError) as exc:
            raise AnnotationError(f"{name} 掩膜读取失败：{exc}") from exc
        samples.append(
            Sample(
                name.as_posix(),
                info.width,
                info.height,
                "labeled" if objects else "no_objects",
                objects,
            )
        )
    return SourceData(images, samples)


def _objects(im: Image.Image, name: Path) -> tuple[Obj, ...]:
    import cv2
    import numpy as np

    mask = (np.asarray(im) == 1).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ()
    visible = int(np.count_nonzero(mask))
    restored = np.zeros_like(mask)
    objects = []
    for i, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0:
            continue
        points = contours[i][:, 0, :]
        if cv2.contourArea(contours[i]) == 0:
            # 只有孤点和零面积细线允许丢失。其余像素须逐点往返一致。
            mask[points[:, 1], points[:, 0]] = 0
            continue
        # YOLO 一行只支持一个环。沿最近的栏面像素往返一次，保留反向内环的遮挡。
        while child >= 0:
            hole = contours[child][:, 0, :]
            # 选择整圈的最短连线。只固定内环首点会在邻近凹边时穿过遮挡区。
            start, end = _nearest(points, hole)
            hole = np.roll(hole, -end, axis=0)
            points = np.concatenate((points[: start + 1], hole, hole[:1], points[start:]))
            child = hierarchy[0][child][0]
        polygon = cv2.approxPolyDP(points, 0, True)
        cv2.fillPoly(restored, [polygon], 1)
        x, y, w, h = cv2.boundingRect(polygon)
        objects.append(
            Obj("board", Box(x, y, x + w - 1, y + h - 1), polygons=(tuple(polygon.ravel()),))
        )
    if not objects or not np.array_equal(restored, mask):
        raise AnnotationError(f"{name} 栏面无法无误地转换为可见轮廓，请复核原始标注")
    missed = visible - int(np.count_nonzero(restored))
    if missed:
        logger.warning("%s 存在无法表示为多边形的退化栏面，共 %d 像素", name, missed)
    return tuple(objects)


def _nearest(points, hole) -> tuple[int, int]:
    """分块计算最近点，在距离相等时沿用整矩阵按行取第一个的次序。"""
    import numpy as np

    rows = max(1, 262144 // len(hole))

    def best(offset: int) -> tuple[int, int, int]:
        delta = points[offset : offset + rows, None, :] - hole[None, :, :]
        distances = np.square(delta, dtype=np.int64).sum(axis=2)
        row, col = np.unravel_index(distances.argmin(), distances.shape)
        return int(distances[row, col]), offset + int(row), int(col)

    _, start, end = min(best(offset) for offset in range(0, len(points), rows))
    return start, end
