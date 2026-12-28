"""Pascal VOC 写出器：图片放进 JPEGImages/，每张图一个 XML 放进 Annotations/。

统一表示从 0 起算，VOC 从 1 起算：xmin = x1 + 1，ymin = y1 + 1，xmax = x2，ymax = y2。
VOC 没有地方放 crowd 标记，写出时丢弃并告诉用户；未标注的图片不写 XML（读回时按 missing_label 解释）。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from pitchside_ads.common.fileio import atomic_write_text, link_or_copy
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.model import Sample


@WRITERS.register("voc", description="Pascal VOC：每张图一个 XML，像素坐标从 1 起算")
def write_voc(
    samples: list[Sample],
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """把样本写成 VOC 格式，返回写出时丢弃了哪些信息的说明。

    Args:
        samples: 统一表示的样本。
        out: 输出目录（应当是空的）。
        classes: 类别表。VOC 直接写类别名，这里不需要编号。
        images: 原始图片所在的目录，样本 s 的图片是 images / s.id。
        task: 任务类型。VOC 的 XML 只写得下框，哪种任务都一样写。
    """
    dropped = lost = 0
    for sample in samples:
        link_or_copy(images / sample.id, out / "JPEGImages" / sample.id)
        if sample.status == "unlabeled":  # 未标注：不写 XML
            continue
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = Path(sample.id).name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(sample.width)  # 写显示方向的尺寸，框也在显示方向上
        ET.SubElement(size, "height").text = str(sample.height)
        ET.SubElement(size, "depth").text = "3"
        for obj in sample.objects:
            dropped += obj.crowd
            lost += bool(obj.polygons or obj.keypoints)
            node = ET.SubElement(root, "object")
            ET.SubElement(node, "name").text = obj.cls
            ET.SubElement(node, "difficult").text = "1" if obj.difficult else "0"
            box = ET.SubElement(node, "bndbox")
            # 从 0 起算换成从 1 起算
            values = (obj.box.x1 + 1, obj.box.y1 + 1, obj.box.x2, obj.box.y2)
            for key, value in zip(("xmin", "ymin", "xmax", "ymax"), values, strict=True):
                ET.SubElement(box, key).text = _number(value)
        ET.indent(root)
        xml = Path(sample.id).with_suffix(".xml")
        atomic_write_text(out / "Annotations" / xml, ET.tostring(root, encoding="unicode") + "\n")
    notes = [f"VOC 不保存 crowd（COCO 的 iscrowd）标记，已丢弃 {dropped} 处"] if dropped else []
    if lost:
        notes.append(f"VOC 只写得下框，{lost} 个目标的轮廓或关键点没有写出")
    return notes


def _number(value: float) -> str:
    """坐标写成最短的形式：813.0 写成 813，812.25 原样。"""
    return f"{value:.2f}".rstrip("0").rstrip(".")
