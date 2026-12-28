"""任务类型：同一份数据拿来做检测、分割、旋转框还是关键点（ADR 0013）。

统一表示只有一种，几种任务共用：框人人都有；分割和旋转框用轮廓 polygons；关键点用 keypoints。
任务不影响怎么读，只决定写出训练格式时写哪一部分，所以它写在数据集配置里，不写进样本。
"""

from __future__ import annotations

from math import hypot

from pitchside_ads.data.core.model import Sample

TASKS = ("detect", "segment", "obb", "pose")
TASK_TEXT = {"detect": "目标检测", "segment": "分割", "obb": "旋转目标检测", "pose": "关键点检测"}
RIGHT_ANGLE = 0.05  # 相邻两边夹角的余弦小于它，就算直角（误差约 3°）


def guess_task(samples: list[Sample]) -> str:
    """从标注内容猜任务类型，生成配置初稿时用；猜的结果写进配置，由人确认。

    有关键点就是 pose；没有轮廓就是 detect；每个目标都只有一个矩形轮廓、并且有斜着的，是 obb；其余是 segment。
    """
    objects = [o for s in samples for o in s.objects]
    if any(o.keypoints for o in objects):
        return "pose"
    if not any(o.polygons for o in objects):
        return "detect"
    if all(len(o.polygons) == 1 and is_rectangle(o.polygons[0]) for o in objects):
        return "obb" if any(_is_tilted(o.polygons[0]) for o in objects) else "detect"
    return "segment"


def is_rectangle(polygon: tuple[float, ...]) -> bool:
    """轮廓是不是一个矩形（可以是斜的）：4 个点，四个角都是直角。"""
    if len(polygon) != 8:
        return False
    sides = _sides(polygon)
    if any(hypot(*s) == 0 for s in sides):
        return False
    pairs = zip(sides, sides[1:] + sides[:1], strict=True)
    return all(
        abs(a[0] * b[0] + a[1] * b[1]) <= RIGHT_ANGLE * hypot(*a) * hypot(*b) for a, b in pairs
    )


def _sides(polygon: tuple[float, ...]) -> list[tuple[float, float]]:
    """依次相邻两点之间的向量。"""
    points = list(zip(polygon[::2], polygon[1::2], strict=True))
    following = points[1:] + points[:1]
    return [(q[0] - p[0], q[1] - p[1]) for p, q in zip(points, following, strict=True)]


def _is_tilted(polygon: tuple[float, ...]) -> bool:
    """矩形是不是斜的：第一条边既不水平也不竖直。"""
    dx, dy = _sides(polygon)[0]
    return min(abs(dx), abs(dy)) > RIGHT_ANGLE * hypot(dx, dy)
