"""DOTA 四角，能完全表达的目标原样写出。"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.fileio import atomic_write_text, link_or_copy, write_json
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.convert.exchange import (
    DOTA_BOX_INDEX,
    box_from_vertices,
    check_export,
    corners,
)
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Sample


@WRITERS.register("dota", description="DOTA：保留透视四角次序和 difficult，附带原水平框索引")
def write_dota(
    samples: list[Sample],
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """拒绝非四角轮廓和含空白的类别。没有四角的水平框附单独索引以支持精确读回。"""
    check_export(samples, classes)
    seen, meta = set(), {}
    dropped = 0
    for sample in samples:
        key = Path(sample.id).with_suffix(".txt")
        if key.as_posix().casefold() in seen:
            raise AnnotationError(f"{sample.id}：DOTA 同一路径有重复的图片主文件名")
        seen.add(key.as_posix().casefold())
        link_or_copy(images / sample.id, out / "images" / sample.id)
        if sample.status == "unlabeled":
            continue
        rows, lines = [], []
        for i, o in enumerate(sample.objects):
            if any(c.isspace() for c in o.cls) or len(o.polygons) > 1:
                raise AnnotationError(f"{sample.id}：DOTA 不支持含空白的类别或多轮廓")
            points = o.polygons[0] if o.polygons else corners(o.box)
            if box_from_vertices(points, sample.id) != o.box:
                raise AnnotationError(f"{sample.id}：四角外接框与标注框不一致")
            if not o.polygons:
                rows.append(i)
            dropped += bool(o.crowd or o.keypoints)
            lines.append(" ".join(f"{x:.2f}" for x in points) + f" {o.cls} {int(o.difficult)}\n")
        text = "".join(lines)
        if rows:
            meta[sample.id] = {"label": fingerprint_of(text), "rows": rows}
        atomic_write_text(out / "labelTxt" / key, text)
    if meta:
        write_json(out / DOTA_BOX_INDEX, meta)
    return [f"DOTA 未写出 {dropped} 个目标的 crowd 或关键点"] if dropped else []
