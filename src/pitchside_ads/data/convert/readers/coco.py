"""COCO 读取器。

一个 JSON 管很多张图，可以有几个 JSON（例如 train、valid 各一个）。不要求固定的目录结构：JSON 由 scan.py 找出来，
里面写的 file_name 按样本身份去找图片，找不到再看文件名。bbox 是 [左上 x, 左上 y, 宽, 高]，从 0 起算：

    x1 = x,  y1 = y,  x2 = x + 宽,  y2 = y + 高

segmentation 里的多边形读成轮廓，keypoints 读成关键点；用 RLE 编码的分割（一般是 iscrowd）只保留框。
COCO 把图片逐一列在 images 里：列出了但没有任何标注的图片是“无目标”；没列出的图片按 missing_label 解释。
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import Scan, identity, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import align_to_display, read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData

logger = logging.getLogger(__name__)

FIELDS = ("images", "annotations", "categories")  # 三项都有的 JSON 才是要读的标注


@READERS.register("coco", description="COCO：一个 JSON 管很多张图，bbox 为左上角加宽高")
def read_coco(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取一份 COCO 格式的数据，返回统一表示的样本（按样本身份排序）和图片所在的目录。

    Args:
        src: 数据目录，里面怎么摆都可以。
        missing_label: 目录里有、标注里没列出的图片算 "unlabeled" 还是 "no_objects"。

    Raises:
        AnnotationError: 没有 COCO 标注、列出的图片一张都找不到，或者标注的内容不对。
        ImageReadError: 某张图片打不开。
    """
    found = scan(src)
    listed = _listed(found)
    samples = []
    for sample_id, path in found.images.items():
        info = read_image_info(path)
        if sample_id not in listed:  # 目录里有，标注里没列出：按配置解释
            samples.append(Sample(sample_id, info.width, info.height, missing_label))
            continue
        declared, objects, where = listed[sample_id]
        objects = align_to_display(objects, declared, info, f"{where} 里的 {sample_id}")
        status = "labeled" if objects else "no_objects"
        samples.append(Sample(sample_id, info.width, info.height, status, objects))
    return source_data(found, samples)


def _listed(found: Scan) -> dict[str, tuple[tuple[int, int] | None, tuple[Obj, ...], str]]:
    """读出全部 COCO 标注，返回 样本身份 → （声明的尺寸, 目标, 来自哪个文件）。"""
    names = Counter(Path(i).name for i in found.images)
    by_name = {Path(i).name: i for i in found.images}
    listed: dict[str, tuple[tuple[int, int] | None, tuple[Obj, ...], str]] = {}
    files, missing = 0, []
    for path in found.others:
        if path.suffix.lower() != ".json":
            continue
        data = found.read_json(path)
        if not isinstance(data, dict) or any(key not in data for key in FIELDS):
            continue  # 别的 JSON，例如只有图片说明的 captions_*.json
        files += 1
        where = found.where(path)
        folder = path.parent.relative_to(found.src)
        for file_name, declared, objects in _images(data, where):
            sample_id = identity(folder / file_name)
            if sample_id not in found.images and names[Path(file_name).name] == 1:
                sample_id = by_name[Path(file_name).name]  # 位置对不上，但这个文件名独一无二
            if sample_id not in found.images:
                missing.append(f"{where} 里的 {file_name}")
            elif sample_id in listed:
                raise AnnotationError(
                    f"图片 {sample_id} 有两份标注：{listed[sample_id][2]}、{where}",
                    hint="只能用一份：把不用的 JSON 移到别处，例如只做检测就只留 instances_*.json",
                )
            else:
                listed[sample_id] = (declared, objects, where)
    if not files:
        raise AnnotationError(
            f"{found.src} 下没有 COCO 标注",
            hint="COCO 的标注是一个 JSON，里面有 images、annotations、categories 三项",
        )
    if missing and not listed:
        raise AnnotationError(
            f"标注里列出的 {len(missing)} 张图片一张都找不到，例如：{missing[0]}",
            hint="标注和图片是不是同一份数据",
        )
    if missing:
        logger.warning(
            "有 %d 张图片只在标注里、找不到文件，已跳过，例如：%s", len(missing), missing[0]
        )
    return listed


def _images(
    data: dict[str, Any], where: str
) -> list[tuple[str, tuple[int, int] | None, tuple[Obj, ...]]]:
    """一个 COCO 文件里的全部图片：（文件名, 声明的尺寸, 目标）。"""
    try:
        categories = {c["id"]: c["name"] for c in data["categories"]}
        # 先按图片分好组：标注有几十万条时，每张图都去整个列表里找一遍会非常慢
        by_image: dict[Any, list[dict[str, Any]]] = {}
        for ann in data["annotations"]:
            by_image.setdefault(ann["image_id"], []).append(ann)
        return [
            (
                image["file_name"].replace("\\", "/"),  # Windows 上导出的文件常写成反斜杠
                (image["width"], image["height"])
                if image.get("width") and image.get("height")
                else None,
                tuple(_obj(a, categories, where) for a in by_image.get(image["id"], [])),
            )
            for image in data["images"]
        ]
    except (KeyError, TypeError) as exc:
        raise AnnotationError(
            f"{where}：缺少必需的字段 {exc}",
            hint="每张图要有 id、file_name，每条标注要有 image_id、category_id、bbox",
        ) from None


def _obj(ann: dict[str, Any], categories: dict[Any, str], where: str) -> Obj:
    """把一条 COCO 标注换成统一表示的目标。"""
    if ann.get("category_id") not in categories:
        raise AnnotationError(
            f"{where}：标注 {ann.get('id')} 的类别编号 {ann.get('category_id')} 不在 categories 里",
            hint="检查 categories 是否完整",
        )
    try:
        x, y, w, h = (float(v) for v in ann["bbox"])
    except (KeyError, TypeError, ValueError):
        raise AnnotationError(
            f"{where}：标注 {ann.get('id')} 的 bbox 不是 4 个数字", hint="bbox 写成 [x, y, 宽, 高]"
        ) from None
    outline = ann.get("segmentation")
    points = ann.get("keypoints") or []
    try:
        return Obj(
            categories[ann["category_id"]],
            Box(x, y, x + w, y + h),
            crowd=bool(ann.get("iscrowd", 0)),
            # 多边形是列表的列表；RLE 是一个字典，不是轮廓
            polygons=tuple(tuple(p) for p in outline) if isinstance(outline, list) else (),
            keypoints=tuple(zip(points[::3], points[1::3], points[2::3], strict=True))
            if any(points[2::3])  # 一个点都没有标，和没有关键点是一回事
            else (),
        )
    except (TypeError, ValueError) as exc:
        raise AnnotationError(
            f"{where}：标注 {ann.get('id')} 的 segmentation 或 keypoints 不对（{exc}）",
            hint="segmentation 的每个多边形至少 3 个点，keypoints 每个点 3 个数",
        ) from None
