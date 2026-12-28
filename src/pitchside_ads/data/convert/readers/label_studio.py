"""Label Studio 原始 JSON 导出。只读取本地人工标注，逐图公开裁决依据。"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.convert.exchange import ImageIndex, box_from_vertices, coordinate
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import Scan, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import ImageInfo, align_to_display, read_image_info
from pitchside_ads.data.core.model import Obj, Sample, SourceData

SELECTION = "label-studio-selection.json"


@dataclass(frozen=True)
class StudioSource(SourceData):
    """可显式保存来源。回传的样本仍使用通用 Sample 结构，避免影响其它格式。"""

    decisions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def save_decisions(self, path: Path) -> None:
        """只保存人员编号、时间、结果指纹和裁决，不复制人员详情或图片地址。"""
        write_json(
            path,
            {"schema": 1, "choices": self.decisions, "fingerprint": fingerprint_of(self.decisions)},
        )


def _id(value: object, where: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str | int) or not str(value).strip():
        raise AnnotationError(f"{where}：需要有效的标注或人员编号")
    return str(value)


def _selection(found: Scan) -> dict[str, str]:
    path = found.src / SELECTION
    if path not in found.others:
        return {}

    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(dict(items)) != len(items):
            raise AnnotationError(f"{SELECTION}：同一图片有重复裁决")
        return dict(items)

    try:
        data = json.loads(found.read_text(path), object_pairs_hook=unique)
    except json.JSONDecodeError as exc:
        raise AnnotationError(f"{SELECTION} 第 {exc.lineno} 行：JSON 格式错误") from None
    if not isinstance(data, dict) or set(data) - found.images.keys():
        raise AnnotationError(f"{SELECTION} 需要样本身份到人工标注编号的映射，不能含未知图片")
    return {k: _id(v, SELECTION) for k, v in data.items()}


def _image(raw: object, where: str) -> str:
    if not isinstance(raw, str):
        raise AnnotationError(f"{where}：需要 data.image")
    if raw.startswith("/data/local-files/?"):
        query = parse_qs(raw.split("?", 1)[1]).get("d", [])
        if len(query) != 1:
            raise AnnotationError(f"{where}：需要唯一的本地图片路径")
        return query[0]
    if raw.startswith("/data/upload/"):
        return unquote(raw.rsplit("/", 1)[-1])
    return raw


def _records(found: Scan) -> dict[str, dict[str, dict]]:
    names = ImageIndex(found)
    records: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in found.others:
        if path.suffix.lower() != ".json" or path.name == SELECTION:
            continue
        tasks = found.read_json(path)
        if not isinstance(tasks, list):
            continue
        for n, task in enumerate(tasks, 1):
            where = f"{found.where(path)} 第 {n} 项"
            if (
                not isinstance(task, dict)
                or not isinstance(task.get("data"), dict)
                or not isinstance(task.get("annotations"), list)
            ):
                raise AnnotationError(f"{where}：需要任务列表和人工 annotations 数组")
            name = names.resolve(_image(task["data"].get("image"), where), where)
            items = records[name]
            for ann in task["annotations"]:
                if not isinstance(ann, dict) or any(
                    type(ann.get(k, False)) is not bool for k in ("was_cancelled", "ground_truth")
                ):
                    raise AnnotationError(f"{where}：人工标注或布尔标记无效")
                if ann.get("was_cancelled"):
                    continue
                key = _id(ann.get("id"), where)
                if key in items:
                    raise AnnotationError(f"{name}：重复的人工标注编号 {key}")
                items[key] = ann
    if not records:
        raise AnnotationError("缺少 Label Studio 原始 JSON 任务列表")
    return records


def _choose(items: dict[str, dict], name: str, selected: str | None) -> tuple[str, str]:
    if selected is not None:
        if selected not in items:
            raise AnnotationError(f"{name}：指定的人工标注 {selected} 不存在或已取消")
        return selected, "explicit"
    truth = [k for k, a in items.items() if a.get("ground_truth")]
    if len(truth) == 1:
        return truth[0], "ground_truth"
    if len(items) == 1:
        return next(iter(items)), "only"
    raise AnnotationError(f"{name}：多份人工标注有歧义，请在 {SELECTION} 指定编号 {sorted(items)}")


def _actor(ann: dict, name: str) -> dict[str, Any]:
    who = ann.get("completed_by")
    if isinstance(who, dict):
        who = who.get("id")
    meta = {
        "completed_by": _id(who, name),
        "created_at": ann.get("created_at"),
        "updated_at": ann.get("updated_at"),
    }
    for key in ("created_at", "updated_at"):
        value = meta[key]
        if value is None:
            if key == "created_at":
                raise AnnotationError(f"{name}：人工标注缺少 created_at")
            continue
        try:
            if (
                not isinstance(value, str)
                or "T" not in value
                or datetime.fromisoformat(value).tzinfo is None
            ):
                raise ValueError
        except ValueError:
            raise AnnotationError(f"{name}：{key} 需要含时区的 ISO 日期时间") from None
    return meta


def _shape(item: dict, info: ImageInfo, where: str) -> Obj:
    if not isinstance(item, dict) or not isinstance(item.get("value"), dict):
        raise AnnotationError(f"{where}：缺少标注形状")
    w, h = item.get("original_width"), item.get("original_height")
    if (
        type(w) is not int
        or type(h) is not int
        or (w, h) not in ((info.width, info.height), (info.raw_width, info.raw_height))
        or item.get("image_rotation", 0) != 0
    ):
        raise AnnotationError(f"{where}：标注尺寸不符或存在未还原的整图旋转")
    kind, value = item.get("type"), item["value"]
    if kind not in ("rectanglelabels", "polygonlabels"):
        raise AnnotationError(f"{where}：仅支持矩形与四角标注")
    labels = value.get(kind)
    if (
        not isinstance(labels, list)
        or len(labels) != 1
        or not isinstance(labels[0], str)
        or not labels[0].strip()
    ):
        raise AnnotationError(f"{where}：每个形状应有且仅有一个类别")
    keep = True
    if kind == "polygonlabels":
        points = value.get("points")
        if (
            not isinstance(points, list)
            or len(points) != 4
            or any(not isinstance(p, list) or len(p) != 2 for p in points)
        ):
            raise AnnotationError(f"{where}：需要四个角点")
        vertices = tuple(
            coordinate(z, where) * d / 100 for p in points for z, d in zip(p, (w, h), strict=True)
        )
    else:
        x, y, a, b = [
            coordinate(value.get(k), where) * d / 100
            for k, d in (("x", w), ("y", h), ("width", w), ("height", h))
        ]
        if min(a, b) <= 0:
            raise AnnotationError(f"{where}：矩形宽高必须是正数")
        angle = math.radians(coordinate(value.get("rotation", 0), where) % 360)
        c, s = math.cos(angle), math.sin(angle)
        # 以左上角为旋转中心，屏幕坐标 y 向下。先恢复像素比例再旋转。
        vertices = (
            x,
            y,
            x + a * c,
            y + a * s,
            x + a * c - b * s,
            y + a * s + b * c,
            x - b * s,
            y + b * c,
        )
        keep = bool(angle)
    obj = Obj(labels[0], box_from_vertices(vertices, where), polygons=(vertices,) if keep else ())
    return align_to_display((obj,), (w, h), info, where)[0]


@READERS.register("label_studio", description="Label Studio：人工标注、唯一真值或按编号显式裁决")
def read_label_studio(src: Path, *, missing_label: str = "unlabeled") -> StudioSource:
    """拒绝把预标、取消或未提交的任务当成负样本。只有人工提交空结果才表示无目标。"""
    if missing_label != "unlabeled":
        raise AnnotationError("Label Studio 要求 missing_label 为 unlabeled")
    found = scan(src)
    selected = _selection(found)
    records = _records(found)
    samples, decisions = [], {}
    for name, path in found.images.items():
        info = read_image_info(path)
        items = records.get(name, {})
        if not items and name not in selected:
            samples.append(Sample(name, info.width, info.height, "unlabeled"))
            decisions[name] = {"reason": "no_submission"}
            continue
        key, reason = _choose(items, name, selected.get(name))
        ann = items[key]
        result = ann.get("result")
        if not isinstance(result, list):
            raise AnnotationError(f"{name}：提交缺少人工 result 数组")
        objects = tuple(_shape(x, info, name) for x in result)
        decisions[name] = {
            **_actor(ann, name),
            "candidates": sorted(items),
            "annotation_id": key,
            "reason": reason,
            "result_fingerprint": fingerprint_of(result),
        }
        samples.append(
            Sample(name, info.width, info.height, "labeled" if objects else "no_objects", objects)
        )
    data = source_data(found, samples)
    return StudioSource(data.images, data.samples, data.files, decisions)
