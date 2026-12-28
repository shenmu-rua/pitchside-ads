"""YOLO 读取器。

每张图一个同名的 txt；类别名写在 classes.txt、*.names（一行一个）或者 data.yaml 的 names 里。
不要求固定的目录结构，图片和标注由 scan.py 自动找出来并配对。

每行是“类别编号 中心x 中心y 宽 高”，后四个数都是相对图片宽高的比例。YOLO 不记录图片尺寸，按显示方向理解：

    x1 = (cx - w/2) × W,  y1 = (cy - h/2) × H,  x2 = (cx + w/2) × W,  y2 = (cy + h/2) × H

另外两种写法也认识：

- 分割和旋转框：“类别编号 x1 y1 x2 y2 …”，轮廓原样保留，框取它的外接矩形；旋转框就是 4 个点的轮廓。
- 关键点：框后面接着每个点的 x y [v]。只看个数分不清它和轮廓，所以以 data.yaml 里的 kpt_shape 为准。

空的 txt 表示“确认没有目标”；没有 txt 的图片按 missing_label 解释。
"""

from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from typing import Any

from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.convert.scan import Scan, check_format, pair, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.image import ImageInfo, read_image_info
from pitchside_ads.data.core.model import Box, Obj, Sample, SourceData

logger = logging.getLogger(__name__)

CLASSES = "classes.txt"  # 类别名，一行一个，行号就是编号


@READERS.register("yolo", description="YOLO：每张图一个 txt，中心点加宽高的比例")
def read_yolo(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读取一份 YOLO 格式的数据，返回统一表示的样本（按样本身份排序）和图片所在的目录。

    Args:
        src: 数据目录，里面怎么摆都可以。
        missing_label: 没有 txt 的图片算 "unlabeled" 还是 "no_objects"。

    Raises:
        AnnotationError: 没有图片、没有类别表、标注全都对不上，或者某个 txt 写得不对。
        ImageReadError: 某张图片打不开。
    """
    found = scan(src)
    tables, shape = _class_tables(found), _keypoint_shape(found)
    labels, orphans = pair(found, [p for p in found.others if _is_label(p)])
    orphans = [p for p in orphans if _has_boxes(p)]  # train.txt 这类图片清单不算标注
    check_format(found, "yolo", labels, orphans)
    samples = []
    for sample_id, path in found.images.items():
        info = read_image_info(path)
        txt = labels.get(sample_id)
        if txt is None:
            samples.append(Sample(sample_id, info.width, info.height, missing_label))
            continue
        names = _names_for(txt, tables, found)
        objects = tuple(
            _obj(line, names, info, shape, f"{found.where(txt)} 第 {n} 行")
            for n, line in enumerate(found.read_text(txt).splitlines(), start=1)
            if line.strip()
        )
        status = "labeled" if objects else "no_objects"
        samples.append(Sample(sample_id, info.width, info.height, status, objects))
    if orphans:
        logger.warning(
            "有 %d 个标注找不到对应的图片，已跳过，例如：%s", len(orphans), found.where(orphans[0])
        )
    return source_data(found, samples)


def _is_label(path: Path) -> bool:
    """可能是标注：txt，并且不是类别表、说明文件。"""
    name = path.name.lower()
    return path.suffix.lower() == ".txt" and name != CLASSES and not name.startswith("readme")


def _has_boxes(path: Path) -> bool:
    """内容像不像标注：第一行是 5 个以上的数字。"""
    fields = path.read_text(encoding="utf-8", errors="ignore").split("\n", 1)[0].split()
    try:
        return len([float(f) for f in fields]) >= 5
    except ValueError:
        return False


def _class_tables(found: Scan) -> dict[Path, list[str]]:
    """找出全部类别表，返回 所在目录 → 类别名。认识 classes.txt、*.names 和 data.yaml 里的 names。"""
    tables: dict[Path, list[str]] = {}
    for path in found.others:
        if path.name.lower() == CLASSES or path.suffix.lower() == ".names":
            names = [line.strip() for line in found.read_text(path).splitlines() if line.strip()]
            _add_table(tables, path, names, found)
    for path, data in _descriptions(found).items():
        names = data["names"]
        if isinstance(names, dict):  # {0: helmet, 1: head} 的写法
            if sorted(names) != list(range(len(names))):  # 缺一个编号，后面的类别就全错位了
                raise AnnotationError(
                    f"{found.where(path)}：names 的编号不是从 0 开始连续的", hint="补上缺少的编号"
                )
            names = [names[i] for i in range(len(names))]
        if not isinstance(names, list):
            raise AnnotationError(
                f"{found.where(path)}：names 应为列表", hint="写成 names: [helmet, head]"
            )
        _add_table(tables, path, [str(n) for n in names], found)
    if not tables:
        raise AnnotationError(
            f"{found.src} 下没有类别表（classes.txt 或 data.yaml）",
            hint="YOLO 的 txt 里只有类别编号，类别名要写在 classes.txt 或 data.yaml 的 names 里",
        )
    return tables


def _add_table(tables: dict[Path, list[str]], path: Path, names: list[str], found: Scan) -> None:
    """登记一张类别表。同一个文件夹里有两张、内容又不一样时报错：选错了，类别会整个对调，却不报错。"""
    if tables.setdefault(path.parent, names) != names:
        raise AnnotationError(
            f"{found.where(path)} 和同一个文件夹里的另一张类别表不一致："
            f"{'、'.join(names)} / {'、'.join(tables[path.parent])}",
            hint="只留一张正确的：classes.txt、*.names、data.yaml 的 names",
        )


def _descriptions(found: Scan) -> dict[Path, dict[str, Any]]:
    """描述数据集的 YAML（例如 data.yaml）：里面有 names。别的 YAML 与我们无关，不去解析。"""
    result = {}
    for path in found.others:
        if path.suffix.lower() not in (".yaml", ".yml"):
            continue
        if "names:" in path.read_text(encoding="utf-8", errors="ignore"):
            found.read_text(path)  # 先确认是 UTF-8
            data = read_yaml(path)
            if data.get("names"):
                result[path] = data
    return result


def _names_for(txt: Path, tables: dict[Path, list[str]], found: Scan) -> list[str]:
    """这个标注用哪张类别表：从它所在的目录往上找最近的一张；都没有时，全部类别表必须一致。"""
    for folder in txt.parents:
        if folder in tables:
            return tables[folder]
        if folder == found.src:
            break
    if len({tuple(t) for t in tables.values()}) > 1:
        raise AnnotationError(
            f"{found.where(txt)}：有几张不同的类别表，不知道该用哪一张",
            hint="每份数据的文件夹里各放一张",
        )
    return next(iter(tables.values()))


def _keypoint_shape(found: Scan) -> tuple[int, int] | None:
    """data.yaml 里的 kpt_shape：（关键点个数，每个点几个数）；没有时说明不是关键点数据。"""
    values = [d["kpt_shape"] for d in _descriptions(found).values() if d.get("kpt_shape")]
    shapes = {tuple(v) if isinstance(v, list) else (v,) for v in values}
    if not shapes:
        return None
    if len(shapes) > 1 or not all(len(s) == 2 and s[0] > 0 and s[1] in (2, 3) for s in shapes):
        raise AnnotationError(
            f"kpt_shape 不对：{sorted(shapes)}", hint="写成 [个数, 2] 或 [个数, 3]，并且只有一种"
        )
    return shapes.pop()


def _obj(
    line: str, names: list[str], info: ImageInfo, shape: tuple[int, int] | None, where: str
) -> Obj:
    """把一行换成统一表示的目标。4 个坐标是框；有 kpt_shape 时是框加关键点；其余是轮廓。"""
    fields = line.split()
    try:
        index = int(fields[0])
        values = [float(v) for v in fields[1:]]
        if not all(isfinite(v) for v in values):
            raise ValueError
    except ValueError:
        raise AnnotationError(
            f"{where}：类别编号应为整数，其余应为数字：{line.strip()[:40]}",
            hint="每行写成“类别编号 中心x 中心y 宽 高”，后四个数是相对图片宽高的比例",
        ) from None
    extra = shape[0] * shape[1] if shape else 0
    is_outline = not shape and len(values) >= 6 and len(values) % 2 == 0
    if len(values) not in (4, 4 + extra) and not is_outline:
        expected = f"5 或 {5 + extra} 个数（kpt_shape 是 {list(shape)}）" if shape else "5 个数"
        raise AnnotationError(
            f"{where}：应为 {expected}，实际有 {len(fields)} 个：{line.strip()[:40]}",
            hint="关键点标注要在 data.yaml 里写 kpt_shape，例如 [17, 3]；分割标注是编号加成对的 x y",
        )
    if not 0 <= index < len(names):
        raise AnnotationError(
            f"{where}：类别编号 {index} 超出类别表的范围（共 {len(names)} 类）",
            hint="检查类别表（classes.txt、*.names 或 data.yaml 的 names）",
        )
    width, height = info.width, info.height
    if is_outline:
        if max(values) >= 2:  # 轮廓的坐标是比例，不会到 2；关键点的可见标记正好是 2
            raise AnnotationError(
                f"{where}：按轮廓读，但坐标里有 {max(values):g}，超出了 0～1",
                hint="关键点标注要在 data.yaml 里写 kpt_shape，例如 [17, 3]",
            )
        xs, ys = [x * width for x in values[::2]], [y * height for y in values[1::2]]
        outline = tuple(v for point in zip(xs, ys, strict=True) for v in point)
        return Obj(names[index], Box(min(xs), min(ys), max(xs), max(ys)), polygons=(outline,))
    cx, cy, w, h = values[:4]
    box = Box(
        (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height
    )
    points = []
    for i in range(4, len(values), shape[1] if shape else 1):
        x, y = values[i], values[i + 1]
        # 只有 x y 两个数时，负数表示没有标注，其余都算可见
        visible = int(values[i + 2]) if shape[1] == 3 else (0 if x < 0 or y < 0 else 2)
        points.append((x * width, y * height, visible))
    return Obj(names[index], box, keypoints=tuple(points))
