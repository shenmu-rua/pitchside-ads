"""Pascal VOC 读取器。

每张图一个同名的 XML。不要求固定的目录结构，图片和标注由 scan.py 自动找出来并配对。
VOC 的像素坐标从 1 起算，xmax、ymax 包含在框内；换算成统一表示（从 0 起算的角点坐标）时：

    x1 = xmin - 1,  y1 = ymin - 1,  x2 = xmax,  y2 = ymax
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import check_format, pair, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import align_to_display, read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData

logger = logging.getLogger(__name__)


@READERS.register("voc", description="Pascal VOC：每张图一个 XML，像素坐标从 1 起算")
def read_voc(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取一份 VOC 格式的数据，返回统一表示的样本（按样本身份排序）和图片所在的目录。

    Args:
        src: 数据目录，里面怎么摆都可以。
        missing_label: 没有标注文件的图片算 "unlabeled" 还是 "no_objects"。

    Raises:
        AnnotationError: 没有图片、标注全都对不上，或者某个 XML 写得不对。
        ImageReadError: 某张图片打不开。
    """
    found = scan(src)
    labels, orphans = pair(found, [p for p in found.others if p.suffix.lower() == ".xml"])
    check_format(found, "voc", labels, orphans)
    samples = []
    for sample_id, path in found.images.items():
        info = read_image_info(path)
        xml = labels.get(sample_id)
        if xml is None:  # 没有标注文件：按配置解释，不默认当成“没有目标”
            samples.append(Sample(sample_id, info.width, info.height, missing_label))
            continue
        where = found.where(xml)
        declared, objects = _parse(xml, where)
        objects = align_to_display(objects, declared, info, where)
        status = "labeled" if objects else "no_objects"
        samples.append(Sample(sample_id, info.width, info.height, status, objects))
    if orphans:
        logger.warning(
            "有 %d 个标注找不到对应的图片，已跳过，例如：%s", len(orphans), found.where(orphans[0])
        )
    return source_data(found, samples)


def _parse(xml: Path, where: str) -> tuple[tuple[int, int] | None, tuple[Obj, ...]]:
    """解析一个 VOC 的 XML，返回（声明的图片尺寸，目标）。"""
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError as exc:
        raise AnnotationError(
            f"{where}：XML 格式错误（{exc}）", hint="用文本编辑器打开检查，或者重新导出"
        ) from None
    declared = None
    size = root.find("size")
    if size is not None:
        width, height = _int(size.findtext("width")), _int(size.findtext("height"))
        if width and height:  # 有的工具会写 0，当作没有声明
            declared = (width, height)
    objects = []
    for node in root.iter("object"):
        name = (node.findtext("name") or "").strip()
        box = node.find("bndbox")
        try:
            xmin, ymin, xmax, ymax = (
                float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")
            )
        except (AttributeError, TypeError, ValueError):  # 没有 bndbox、缺少某个坐标、坐标不是数字
            raise AnnotationError(
                f"{where}：目标“{name}”的 bndbox 缺少坐标或坐标不是数字",
                hint="每个 bndbox 都要有 xmin、ymin、xmax、ymax",
            ) from None
        if not name:
            raise AnnotationError(
                f"{where}：有一个目标没有写类别名", hint="检查 <object> 里的 <name>"
            )
        box_ = Box(xmin - 1, ymin - 1, xmax, ymax)  # 从 1 起算换成从 0 起算
        objects.append(Obj(name, box_, difficult=_int(node.findtext("difficult")) == 1))
    return declared, tuple(objects)


def _int(text: str | None) -> int:
    """把 XML 里的文字转成整数；空的或不是数字时为 0。"""
    try:
        return int(float(text)) if text else 0
    except ValueError:
        return 0
