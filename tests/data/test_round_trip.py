"""往返测试：写出、读回，统一表示完全一致。这是每种格式的验收标准（ADR 0013）。

要测哪些格式直接从写出器表里取：以后新增写出器，这里不用改，它会自动接受同样的检验。
"""

import pytest

from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample

CLASSES = ("helmet", "head")
NUMBERED = [name for name in WRITERS.names() if name != "voc"]  # VOC 直接写类别名，不用编号


@pytest.mark.parametrize("fmt", WRITERS.names())
def test_round_trip(fmt, demo_dataset, tmp_path):
    """每种能写出的格式：写出后读回，与原来的样本完全一致（坐标精确到 0.01 像素）。"""
    images, samples = demo_dataset
    out = tmp_path / fmt
    assert WRITERS.get(fmt)(samples, out, classes=CLASSES, images=images) == []  # 没有丢弃任何信息
    assert READERS.get(fmt)(out).samples == samples


def test_formats_keep_what_they_can_and_say_what_they_drop(demo_dataset, tmp_path):
    """VOC 保留 difficult、丢弃 crowd；YOLO 两个都丢弃。丢弃时都会说明。"""
    images, _ = demo_dataset
    objects = (
        Obj("helmet", Box(1, 1, 10, 10), difficult=True),
        Obj("head", Box(20, 5, 30, 15), crowd=True),
    )
    sample = Sample("site01/cam1_0001.jpg", 64, 48, "labeled", objects)
    notes = {
        fmt: WRITERS.get(fmt)([sample], tmp_path / fmt, classes=CLASSES, images=images)
        for fmt in ("voc", "yolo")
    }
    [voc] = READERS.get("voc")(tmp_path / "voc").samples
    assert [(o.difficult, o.crowd) for o in voc.objects] == [(True, False), (False, False)]
    assert "crowd" in notes["voc"][0] and "已丢弃 2 处" in notes["yolo"][0]


@pytest.mark.parametrize("fmt", NUMBERED)
def test_class_outside_the_class_table_cannot_be_numbered(fmt, demo_dataset, tmp_path):
    """要把类别名换成编号的格式：类别不在类别表里时报错并给出提示。"""
    images, _ = demo_dataset
    sample = Sample("site01/cam1_0001.jpg", 64, 48, "labeled", (Obj("person", Box(1, 1, 5, 5)),))
    with pytest.raises(AnnotationError, match="person"):
        WRITERS.get(fmt)([sample], tmp_path / fmt, classes=CLASSES, images=images)


def test_images_are_hard_linked(demo_dataset, tmp_path):
    """写出时图片用硬链接：不占第二份磁盘空间。"""
    images, samples = demo_dataset
    WRITERS.get("yolo")(samples, tmp_path / "yolo", classes=CLASSES, images=images)
    copied = tmp_path / "yolo" / "images" / "site02" / "portrait.jpg"
    assert copied.samefile(images / "site02" / "portrait.jpg")


def write_and_read(fmt, obj, task, tmp_path, make_image):
    """把只有一个目标的一张图写成某种格式再读回来，返回（说明, 读回的目标）。"""
    make_image(tmp_path / "raw" / "a.jpg", size=(64, 48))
    sample = Sample("a.jpg", 64, 48, "labeled", (obj,))
    out = tmp_path / fmt
    notes = WRITERS.get(fmt)([sample], out, classes=("a",), images=tmp_path / "raw", task=task)
    return notes, READERS.get(fmt)(out).samples[0].objects


@pytest.mark.parametrize("task", ["detect", "segment", "obb", "pose"])
def test_every_task_round_trips_through_yolo(task, task_objects, tmp_path, make_image):
    """四种任务：写成 YOLO 再读回来，统一表示完全一致，而且没有丢东西。"""
    obj = task_objects[task]
    assert write_and_read("yolo", obj, task, tmp_path, make_image) == ([], (obj,))


@pytest.mark.parametrize("fmt", ["voc", "yolo"])
@pytest.mark.parametrize("task", ["segment", "obb", "pose"])
def test_shapes_that_do_not_fit_are_mentioned(fmt, task, task_objects, tmp_path, make_image):
    """任何一种标注都能拿来训练检测：只写框，并告诉用户有东西没写出。"""
    notes, objects = write_and_read(fmt, task_objects[task], "detect", tmp_path, make_image)
    assert len(notes) == 1 and "1 个目标" in notes[0]
    assert objects == (task_objects["detect"],)


@pytest.mark.parametrize(
    ("task", "have"), [("segment", "detect"), ("obb", "segment"), ("pose", "obb")]
)
def test_missing_shapes_are_not_made_up(task, have, task_objects, tmp_path, make_image):
    """标注不够用：报错，不编造轮廓和关键点。"""
    with pytest.raises(AnnotationError):
        write_and_read("yolo", task_objects[have], task, tmp_path, make_image)
