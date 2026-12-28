"""LabelMe 读取器（只读）。

图片和同名的 JSON 一一对应，放在一起或者分开放都可以，由 scan.py 自动找出来并配对。shapes 里是各个形状：

- rectangle：两个对角点，顺序不定，取最小、最大值得到左上和右下；
- polygon：轮廓原样保留，框取它的外接矩形；rotation（四个角的旋转框）按轮廓处理；
- 其余形状（圆、线、点）不是目标标注，跳过并提醒一次。

LabelMe 是标注工具自己的格式，训练框架不需要，所以只有读取器，没有写出器。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import check_format, pair, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import align_to_display, read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData

logger = logging.getLogger(__name__)

OUTLINES = ("polygon", "rotation")  # 按轮廓读的形状


@READERS.register("labelme", description="LabelMe：每张图一个 JSON，读矩形和多边形")
def read_labelme(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取一份 LabelMe 标注的数据，返回统一表示的样本（按样本身份排序）和图片所在的目录。

    Args:
        src: 数据目录，里面怎么摆都可以。
        missing_label: 没有 JSON 的图片算 "unlabeled" 还是 "no_objects"。

    Raises:
        AnnotationError: 没有图片、标注全都对不上，或者某个 JSON 的内容不对。
        ImageReadError: 某张图片打不开。
    """
    found = scan(src)
    labels, orphans = pair(found, [p for p in found.others if p.suffix.lower() == ".json"])
    check_format(found, "labelme", labels, orphans)
    samples, skipped = [], 0
    for sample_id, path in found.images.items():
        info = read_image_info(path)
        label = labels.get(sample_id)
        if label is None:
            samples.append(Sample(sample_id, info.width, info.height, missing_label))
            continue
        where = found.where(label)
        data = found.read_json(label)
        if not isinstance(data, dict) or "shapes" not in data:
            raise AnnotationError(
                f"{where}：不是 LabelMe 的标注", hint="LabelMe 的 JSON 里有 shapes"
            )
        # 没有写 shape_type 的是老版本，那时只会画多边形
        kinds = [shape.get("shape_type", "polygon") for shape in data["shapes"]]
        objects = tuple(
            _obj(shape, kind, where)
            for shape, kind in zip(data["shapes"], kinds, strict=True)
            if kind == "rectangle" or kind in OUTLINES
        )
        skipped += len(kinds) - len(objects)
        width, height = data.get("imageWidth"), data.get("imageHeight")
        declared = (width, height) if width and height else None
        objects = align_to_display(objects, declared, info, where)
        status = "labeled" if objects else "no_objects"
        samples.append(Sample(sample_id, info.width, info.height, status, objects))
    if skipped:
        logger.warning("跳过了 %d 个既不是矩形也不是多边形的形状", skipped)
    if orphans:
        logger.warning(
            "有 %d 个标注找不到对应的图片，已跳过，例如：%s", len(orphans), found.where(orphans[0])
        )
    return source_data(found, samples)


def _obj(shape: dict[str, Any], kind: str, where: str) -> Obj:
    """把一个形状换成统一表示的目标。"""
    label = str(shape.get("label") or "").strip()
    if not label:
        raise AnnotationError(f"{where}：有一个形状没有写类别名", hint="检查 shapes 里的 label")
    try:
        points = [(float(x), float(y)) for x, y in shape["points"]]
        enough = len(points) == 2 if kind == "rectangle" else len(points) >= 3
        if not enough:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise AnnotationError(
            f"{where}：“{label}”的 points 不对",
            hint="矩形是两个对角点，多边形至少 3 个点，写成 [[x1, y1], [x2, y2], …]",
        ) from None
    xs, ys = [x for x, _ in points], [y for _, y in points]
    outline = () if kind == "rectangle" else (tuple(v for p in points for v in p),)
    return Obj(label, Box(min(xs), min(ys), max(xs), max(ys)), polygons=outline)
