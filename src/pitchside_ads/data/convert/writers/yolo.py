"""YOLO 写出器：图片放进 images/，每张图一个 txt 放进 labels/，类别名写进 classes.txt。

四种任务的行格式不同，坐标都是相对图片宽高的比例，保留 8 位小数，读回时能精确还原到 0.01 像素：

    detect   类别编号 中心x 中心y 宽 高
    segment  类别编号 x1 y1 x2 y2 x3 y3 …            轮廓，至少 3 个点
    obb      类别编号 x1 y1 x2 y2 x3 y3 x4 y4        旋转框的四个角
    pose     类别编号 中心x 中心y 宽 高 x1 y1 v1 …     另写一份 data.yaml，记下 kpt_shape

YOLO 装不下 difficult、crowd 标记，写出时丢弃并告诉用户。无目标的图写空 txt；未标注的图不写 txt。
"""

from __future__ import annotations

from pathlib import Path

from pitchside_ads.common.fileio import atomic_write_text, link_or_copy, write_yaml
from pitchside_ads.data.convert.registry import WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.core.tasks import TASK_TEXT, is_rectangle


@WRITERS.register("yolo", description="YOLO：每张图一个 txt，中心点加宽高的比例")
def write_yolo(
    samples: list[Sample],
    out: Path,
    *,
    classes: tuple[str, ...],
    images: Path,
    task: str = "detect",
) -> list[str]:
    """把样本写成 YOLO 格式，返回写出时丢弃了哪些信息的说明。

    Args:
        samples: 统一表示的样本。
        out: 输出目录（应当是空的）。
        classes: 类别表，顺序就是类别编号（从 0 开始）。
        images: 原始图片所在的目录。
        task: 任务类型，决定每行写什么。

    Raises:
        AnnotationError: 有目标的类别不在类别表里；或者有目标缺少这种任务需要的标注。
    """
    index = {name: i for i, name in enumerate(classes)}
    points = _keypoint_count(samples) if task == "pose" else 0
    atomic_write_text(out / "classes.txt", "".join(f"{name}\n" for name in classes))
    dropped = lost = 0
    for sample in samples:
        link_or_copy(images / sample.id, out / "images" / sample.id)
        if sample.status == "unlabeled":  # 未标注：不写 txt，和“无目标”（空 txt）区分开
            continue
        lines = []
        for obj in sample.objects:
            if obj.cls not in index:
                raise AnnotationError(
                    f"样本 {sample.id} 的类别“{obj.cls}”不在类别表里",
                    hint="在数据集配置的 classes 里加上它，或者修正标注",
                )
            dropped += obj.difficult or obj.crowd
            lost += _loses_shape(obj, task)
            values = _values(obj, task, points, sample)
            lines.append(f"{index[obj.cls]} {' '.join(values)}\n")
        atomic_write_text(out / "labels" / Path(sample.id).with_suffix(".txt"), "".join(lines))
    if task == "pose":
        write_yaml(out / "data.yaml", {"names": list(classes), "kpt_shape": [points, 3]})
    notes = [f"YOLO 不保存 difficult、crowd 标记，已丢弃 {dropped} 处"] if dropped else []
    if lost:
        notes.append(
            f"按{TASK_TEXT[task]}（task: {task}）写出，{lost} 个目标的部分轮廓或关键点没有写出"
        )
    return notes


def _values(obj: Obj, task: str, points: int, sample: Sample) -> list[str]:
    """一个目标在类别编号之后的各个数。"""
    w, h = sample.width, sample.height
    if task == "segment":
        if not obj.polygons:
            raise _missing(sample, obj, task, "轮廓")
        return _ratios(max(obj.polygons, key=_area), w, h)  # 一行只能写一块：写最大的
    if task == "obb":
        corners = obj.polygons[0] if obj.polygons else _corners(obj.box)  # 水平框就是没有转的旋转框
        if len(obj.polygons) > 1 or not is_rectangle(corners):
            raise _missing(sample, obj, task, "矩形的轮廓")
        return _ratios(corners, w, h)
    b = obj.box
    center = ((b.x1 + b.x2) / 2 / w, (b.y1 + b.y2) / 2 / h, b.width / w, b.height / h)
    values = [f"{v:.8f}" for v in center]
    if task == "pose":
        # 没有关键点的目标，每个点都写成“没有标注”
        for x, y, v in obj.keypoints or ((0.0, 0.0, 0),) * points:
            values += [f"{x / w:.8f}", f"{y / h:.8f}", str(v)]
    return values


def _ratios(polygon: tuple[float, ...], width: int, height: int) -> list[str]:
    """轮廓的坐标换成比例。"""
    return [f"{v / (height if i % 2 else width):.8f}" for i, v in enumerate(polygon)]


def _corners(box: Box) -> tuple[float, ...]:
    """水平框的四个角，从左上开始顺时针。"""
    return (box.x1, box.y1, box.x2, box.y1, box.x2, box.y2, box.x1, box.y2)


def _area(polygon: tuple[float, ...]) -> float:
    """轮廓围成的面积（鞋带公式）。"""
    xs, ys = polygon[::2], polygon[1::2]
    return abs(sum(xs[i - 1] * ys[i] - xs[i] * ys[i - 1] for i in range(len(xs)))) / 2


def _loses_shape(obj: Obj, task: str) -> bool:
    """按这种任务写出时，这个目标的轮廓或关键点是不是写不全。"""
    keeps_outline = task == "obb" or (task == "segment" and len(obj.polygons) == 1)
    return bool(obj.polygons and not keeps_outline) or bool(obj.keypoints and task != "pose")


def _keypoint_count(samples: list[Sample]) -> int:
    """每个目标有几个关键点；全部目标必须一样多。"""
    counts = {len(o.keypoints) for s in samples for o in s.objects if o.keypoints}
    if len(counts) != 1:
        found = f"个数不一致：{sorted(counts)}" if counts else "一个关键点都没有"
        raise AnnotationError(f"写不成关键点格式，{found}", hint="检查标注，或者修改配置里的 task")
    return counts.pop()


def _missing(sample: Sample, obj: Obj, task: str, need: str) -> AnnotationError:
    """目标缺少这种任务需要的标注。"""
    return AnnotationError(
        f"样本 {sample.id} 有一个“{obj.cls}”没有{need}，写不成{TASK_TEXT[task]}格式",
        hint="补上标注；或者把数据集配置里的 task 改成 detect，只用框训练",
    )
