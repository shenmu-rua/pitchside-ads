"""一行一个水平框的 UTF-8 CSV 读取器，可选 difficult、crowd。"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

from pitchside_ads.data.convert.exchange import CSV_COLUMNS, ImageIndex, coordinate
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import Scan, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData


def _table(found: Scan, path: Path, names: ImageIndex, records: dict[str, list[Obj]]) -> bool:
    rows = csv.reader(StringIO(found.read_text(path), newline=""), strict=True)
    try:
        header = next(rows, [])
        if not set(CSV_COLUMNS).issubset(header):
            if {"image", "label"}.intersection(header):
                raise AnnotationError(f"{found.where(path)}：缺少必要列 {CSV_COLUMNS}")
            return False
        if len(set(header)) != len(header):
            raise AnnotationError(f"{found.where(path)}：CSV 列名重复")
        for fields in rows:
            if not fields:
                continue
            where = f"{found.where(path)} 第 {rows.line_num} 行"
            if len(fields) != len(header):
                raise AnnotationError(f"{where}：列数与表头不符")
            row = dict(zip(header, fields, strict=True))
            name = names.resolve(row["image"], where)
            values = [row[key] for key in CSV_COLUMNS[2:]]
            flags = [row.get(key, "0") for key in ("difficult", "crowd")]
            if not row["label"]:
                if name in records or any(values) or any(v not in ("", "0") for v in flags):
                    raise AnnotationError(f"{where}：无目标行与已有记录或坐标冲突")
                records[name] = []
                continue
            if name in records and not records[name]:
                raise AnnotationError(f"{where}：有框记录与无目标行冲突")
            if not row["label"].strip() or any(v not in ("0", "1") for v in flags):
                raise AnnotationError(f"{where}：类别不能为空，标记只能取 0 或 1")
            box = Box.from_list([coordinate(v, where) for v in values])
            if min(box.width, box.height) <= 0:
                raise AnnotationError(f"{where}：坐标次序错误或框退化")
            records.setdefault(name, []).append(
                Obj(row["label"], box, difficult=flags[0] == "1", crowd=flags[1] == "1")
            )
    except csv.Error as exc:
        raise AnnotationError(
            f"{found.where(path)} 第 {rows.line_num} 行：CSV 格式错误 {exc}"
        ) from None
    return True


@READERS.register("csv", description="CSV：一行一个像素框，空类别表示确认无目标")
def read_csv_boxes(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取各表，按图片身份合并。同一图的每个目标占一行。"""
    found = scan(src)
    index = ImageIndex(found)
    records: dict[str, list[Obj]] = {}
    count = sum(
        _table(found, p, index, records) for p in found.others if p.suffix.lower() == ".csv"
    )
    if not count:
        raise AnnotationError(f"没有找到包含列 {CSV_COLUMNS} 的 CSV 表")
    samples = []
    for name, path in found.images.items():
        info = read_image_info(path)
        objects = tuple(records.get(name, ()))
        status = ("labeled" if objects else "no_objects") if name in records else missing_label
        samples.append(Sample(name, info.width, info.height, status, objects))
    return source_data(found, samples)
