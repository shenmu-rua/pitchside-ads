"""任务类型：从标注内容猜出是检测、分割、旋转框还是关键点。"""

import pytest

from pitchside_ads.data.core.model import Box, Obj, Sample
from pitchside_ads.data.core.tasks import guess_task


def one(obj: Obj) -> list[Sample]:
    """只有一个目标的一张图。"""
    return [Sample("a.jpg", 64, 48, "labeled", (obj,))]


@pytest.mark.parametrize("task", ["detect", "segment", "obb", "pose"])
def test_task_is_guessed_from_the_labels(task, task_objects):
    """任务类型从标注内容就能猜出来。"""
    assert guess_task(one(task_objects[task])) == task


def test_upright_rectangles_are_plain_detection():
    """轮廓全是没有倾斜的矩形：和框没有区别，算普通检测。"""
    upright = (10, 5, 30, 5, 30, 25, 10, 25)
    assert guess_task(one(Obj("a", Box(10, 5, 30, 25), polygons=(upright,)))) == "detect"
