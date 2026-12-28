"""DOTA 的每个目标按原顺序保留四角，难例只接受可逆的 0/1。"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.convert.exchange import (
    DOTA_BOX_INDEX,
    box_from_vertices,
    coordinate,
    corners,
)
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import Scan, check_format, pair, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import read_image_info
from pitchside_ads.data.core.model import Obj, Sample, SourceData


def _labels(found: Scan) -> dict[str, Path]:
    # labelTxt 是 DOTA 常见的角色目录，先映射成平台的 labels 再按原有规则配对。
    paths = {}
    for path in found.others:
        if path.suffix.lower() != ".txt":
            continue
        parts = path.relative_to(found.src).parts
        key = found.src.joinpath(*("labels" if x.lower() == "labeltxt" else x for x in parts))
        if key in paths:
            raise AnnotationError(f"{found.where(path)}：同一位置有两份 DOTA 标注")
        paths[key] = path
    labels, orphans = pair(found, list(paths))
    if orphans:
        raise AnnotationError(f"{found.where(paths[orphans[0]])}：没有唯一对应的 DOTA 图片")
    check_format(found, "dota", labels, orphans)
    return {k: paths[v] for k, v in labels.items()}


def _objects(text: str, where: str) -> list[Obj]:
    objects = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or (not objects and line.lower().startswith(("imagesource:", "gsd:"))):
            continue
        values = line.split()
        loc = f"{where} 第 {n} 行"
        if len(values) != 10 or values[-1] not in ("0", "1"):
            raise AnnotationError(
                f"{loc}：DOTA 需四角、类别、难例 0 或 1，未映射的忽略标记必须先裁决"
            )
        v = tuple(coordinate(t, loc) for t in values[:8])
        objects.append(
            Obj(values[8], box_from_vertices(v, loc), difficult=values[-1] == "1", polygons=(v,))
        )
    return objects


def _restore_boxes(objects: list[Obj], text: str, meta: object, name: str) -> None:
    # 仅还原本平台从水平框生成的四角。外部 DOTA 即使四边平行于坐标轴，也保留原有四点。
    if not isinstance(meta, dict) or meta.get("label") != fingerprint_of(text):
        raise AnnotationError(f"{name}：DOTA 框索引过期或损坏")
    rows = meta.get("rows")
    if not isinstance(rows, list) or not rows:
        raise AnnotationError(f"{name}：DOTA 框索引无有效行")
    for i in rows:
        if (
            type(i) is not int
            or i < 0
            or i >= len(objects)
            or objects[i].polygons != (corners(objects[i].box),)
        ):
            raise AnnotationError(f"{name}：DOTA 框索引与四角不匹配")
        objects[i] = replace(objects[i], polygons=())


@READERS.register("dota", description="DOTA：绝对像素四角、类别、难例 0/1")
def read_dota(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """每图一个文本，允许 imagesource 和 gsd 文件头，空文本为确认无目标。"""
    found = scan(src)
    stems = Counter(Path(k).with_suffix("").as_posix().casefold() for k in found.images)
    if any(n > 1 for n in stems.values()):
        raise AnnotationError("DOTA 同一路径有重复的图片主文件名")
    labels = _labels(found)
    index = src / DOTA_BOX_INDEX
    meta = found.read_json(index) if index in found.others else {}
    if not isinstance(meta, dict) or set(meta) - labels.keys():
        raise AnnotationError("DOTA 框索引含有不存在的图片或缺失标注")
    samples = []
    for name, path in found.images.items():
        info = read_image_info(path)
        if name not in labels:
            samples.append(Sample(name, info.width, info.height, missing_label))
            continue
        text = found.read_text(labels[name])
        objects = _objects(text, found.where(labels[name]))
        if name in meta:
            _restore_boxes(objects, text, meta[name], name)
        samples.append(
            Sample(
                name,
                info.width,
                info.height,
                "labeled" if objects else "no_objects",
                tuple(objects),
            )
        )
    return source_data(found, samples)
