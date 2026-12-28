"""统一表示：一种坐标约定，0.01 像素，创建后不可修改，四种任务都装得下，能和样本清单的一行互相转换。"""

import dataclasses

import pytest

from pitchside_ads.data.core.model import Box, Obj, Sample, Split, check_sample_id


def test_box_is_rounded_to_hundredths():
    """框的坐标规范到 0.01 像素；-0.0 写成 0.0。"""
    box = Box(812.004, 233.456, 868.0, -0.001)
    assert box.to_list() == [812.0, 233.46, 868.0, 0.0]
    assert box.width == 56.0


def test_samples_are_frozen():
    """样本、目标、框创建后都不能修改。"""
    sample = Sample("a.jpg", 64, 48, "labeled", [Obj("helmet", Box(1, 2, 3, 4))])
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.status = "unlabeled"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.objects[0].box.x1 = 0  # type: ignore[misc]
    assert isinstance(sample.objects, tuple)  # 传入列表，存成元组


def test_dict_round_trip_keeps_everything():
    """样本 → 字典 → 样本，完全一致；difficult、crowd 只在为真时写出。"""
    sample = Sample(
        "site01/cam1_0001.jpg",
        64,
        48,
        "labeled",
        (Obj("helmet", Box(1.5, 2, 30, 20.25), difficult=True), Obj("head", Box(0, 0, 5, 5))),
    )
    data = sample.to_dict()
    assert data["objects"][0] == {
        "cls": "helmet",
        "box": [1.5, 2.0, 30.0, 20.25],
        "difficult": True,
    }
    assert "difficult" not in data["objects"][1]
    assert Sample.from_dict(data) == sample


def test_status_must_match_objects():
    """只有已标注的样本可以有目标；状态必须是三种之一。"""
    with pytest.raises(ValueError):
        Sample("a.jpg", 10, 10, "no_objects", [Obj("helmet", Box(0, 0, 1, 1))])
    with pytest.raises(ValueError):
        Sample("a.jpg", 10, 10, "missing")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", "/abs/a.jpg", "a\\b.jpg", "../a.jpg", "a//b.jpg", "./a.jpg"])
def test_sample_id_must_be_relative_posix_path(bad):
    """样本身份是正斜杠分隔的相对路径，不能有 .. 或空段。"""
    with pytest.raises(ValueError):
        check_sample_id(bad)
    assert check_sample_id("site01/cam1_0001.jpg") == "site01/cam1_0001.jpg"


@pytest.mark.parametrize("task", ["detect", "segment", "obb", "pose"])
def test_every_task_survives_the_manifest(task, task_objects):
    """四种任务的目标：写进样本清单再读回来，完全一样。"""
    obj = task_objects[task]
    assert Obj.from_dict(obj.to_dict()) == obj


def test_plain_boxes_stay_short(task_objects):
    """只有框的目标，清单里不出现轮廓、关键点这些空字段。"""
    assert task_objects["detect"].to_dict() == {"cls": "a", "box": [10.0, 5.0, 30.0, 25.0]}


@pytest.mark.parametrize(
    "shape",
    [
        {"polygons": ((1, 2, 3, 4),)},  # 只有 2 个点
        {"polygons": ((1, 2, 3, 4, 5, 6, 7),)},  # 坐标不成对
        {"keypoints": ((1, 2, 3),)},  # 可见性只能是 0、1、2
    ],
)
def test_broken_shapes_are_rejected(shape):
    """写错的轮廓、关键点：创建时就报错，不会流进清单。"""
    with pytest.raises(ValueError):
        Obj("a", Box(10, 5, 30, 25), **shape)


# ---------------------------------------------------------------- D3：划分结果
def test_split_lists_each_part():
    """划分按份列出样本身份，按身份排序。"""
    split = Split(
        "hash", {"ratios": [0.8, 0.1, 0.1]}, {"b.jpg": "train", "a.jpg": "train", "c.jpg": "test"}
    )
    assert split.ids("train") == ["a.jpg", "b.jpg"]
    assert split.ids("val") == []


def test_split_only_knows_three_parts():
    """只能分到 train、val、test 三份之一。"""
    with pytest.raises(ValueError, match="valid"):
        Split("hash", {}, {"a.jpg": "valid"})


def test_split_dict_is_sorted_and_round_trips():
    """写成字典时按样本身份排序；读回完全一致。"""
    split = Split("random", {"seed": 0}, {"b.jpg": "val", "a.jpg": "train"})
    data = split.to_dict()
    assert list(data["assignment"]) == ["a.jpg", "b.jpg"]
    assert Split.from_dict(data) == split
