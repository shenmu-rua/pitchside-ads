"""CSV 导出保留三种标注状态和难例标记，不能表示的轮廓与关键点列入说明。"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

from pitchside_ads.common.fileio import atomic_write_text, link_or_copy
from pitchside_ads.data.convert.exchange import CSV_COLUMNS, check_export
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Sample


def _safe(cell: str) -> str:
    if cell.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")) or any(
        ord(c) < 32 for c in cell
    ):
        raise AnnotationError("CSV 文本列存在公式前缀或控制字符，请先改名")
    return cell


@WRITERS.register("csv", description="CSV：一行一个绝对像素框，保留 difficult、crowd")
def write_csv_boxes(
    samples: list[Sample],
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """写一张带 BOM 的表。没有标注的图片不写行，空类别是显式负样本。"""
    check_export(samples, classes)
    buf = StringIO(newline="")
    table = csv.writer(buf, lineterminator="\n")
    extended = any(o.difficult or o.crowd for s in samples for o in s.objects)
    table.writerow((*CSV_COLUMNS, "difficult", "crowd") if extended else CSV_COLUMNS)
    lost = 0
    for s in samples:
        if s.status == "no_objects":
            table.writerow([_safe(s.id), "", "", "", "", ""] + (["", ""] if extended else []))
        for o in s.objects:
            flags = [int(o.difficult), int(o.crowd)] if extended else []
            table.writerow([_safe(s.id), _safe(o.cls), *o.box.to_list(), *flags])
            lost += bool(o.polygons or o.keypoints)
    atomic_write_text(out / "boxes.csv", "\ufeff" + buf.getvalue())
    for s in samples:
        link_or_copy(images / s.id, out / "images" / s.id)
    return [f"CSV 只保存水平框，{lost} 个目标的轮廓或关键点没有写出"] if lost else []
