"""COCO 写出器：图片放进 images/，标注写成一个 annotations.json。

类别编号从 1 开始，顺序取自类别表；bbox 写成 [x1, y1, 宽, 高]；有轮廓写进 segmentation，有关键点写进 keypoints。
COCO 没有地方放 difficult 标记，写出时丢弃并告诉用户。
未标注的图片不列进 images（读回时按 missing_label 解释），但图片照样放进 images/ 目录。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pitchside_ads.common.fileio import link_or_copy, write_json
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Obj, Sample


@WRITERS.register("coco", description="COCO：一个 JSON 管很多张图，bbox 为左上角加宽高")
def write_coco(
    samples: list[Sample],
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """把样本写成 COCO 格式，返回写出时丢弃了哪些信息的说明。

    Args:
        samples: 统一表示的样本。
        out: 输出目录（应当是空的）。
        classes: 类别表，决定类别编号（第一个类别编号为 1）。
        images: 原始图片所在的目录。
        task: 任务类型。COCO 同时写得下框、轮廓和关键点，有什么写什么，哪种任务都一样。

    Raises:
        AnnotationError: 有目标的类别不在类别表里，没法给它编号。
    """
    category_id = {name: i for i, name in enumerate(classes, start=1)}
    data: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for name, i in category_id.items()],
    }
    dropped = 0
    for sample in samples:
        link_or_copy(images / sample.id, out / "images" / sample.id)
        if sample.status == "unlabeled":
            continue
        image_id = len(data["images"]) + 1
        data["images"].append(
            {"id": image_id, "file_name": sample.id, "width": sample.width, "height": sample.height}
        )
        for obj in sample.objects:
            if obj.cls not in category_id:
                raise AnnotationError(
                    f"样本 {sample.id} 的类别“{obj.cls}”不在类别表里",
                    hint="在数据集配置的 classes 里加上它，或者修正标注",
                )
            dropped += obj.difficult
            ids = {"id": len(data["annotations"]) + 1, "image_id": image_id}
            data["annotations"].append(ids | _annotation(obj, category_id[obj.cls]))
    write_json(out / "annotations.json", data)
    return [f"COCO 不保存 difficult（VOC 的难例）标记，已丢弃 {dropped} 处"] if dropped else []


def _annotation(obj: Obj, category_id: int) -> dict[str, Any]:
    """一个目标在 annotations 里的内容（编号除外）。轮廓、关键点只在有的时候才写。"""
    box = obj.box
    ann: dict[str, Any] = {
        "category_id": category_id,
        "bbox": [box.x1, box.y1, box.width, box.height],
        "area": round(box.width * box.height, 2),
        "iscrowd": int(obj.crowd),
    }
    if obj.polygons:
        ann["segmentation"] = [list(p) for p in obj.polygons]
    if obj.keypoints:
        ann["keypoints"] = [v for point in obj.keypoints for v in point]
        ann["num_keypoints"] = sum(v > 0 for _, _, v in obj.keypoints)
    return ann
