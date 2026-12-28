"""LabelMe 读取器：矩形、多边形、几种摆法、出错时的提示；四种格式读进来完全一样。"""

import json
import logging

import pytest

from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample


def labelme(width, height, *shapes):
    """拼一份 LabelMe 的 JSON。shapes 每项是 (类别, 点列表, 形状类型)。"""
    return json.dumps(
        {
            "imageWidth": width,
            "imageHeight": height,
            "shapes": [{"label": c, "points": pts, "shape_type": kind} for c, pts, kind in shapes],
        }
    )


def read_one(root, make_image, text):
    """放一张图和它的 JSON，读出这个样本。"""
    make_image(root / "a.jpg", size=(64, 48))
    (root / "a.json").write_text(text, encoding="utf-8")
    [sample] = READERS.get("labelme")(root).samples
    return sample


def test_labelme_rectangle_points_in_any_order(tmp_path, make_image):
    """矩形的两个点可以是任意两个对角，取最小、最大值得到左上和右下。"""
    text = labelme(64, 48, ("helmet", [[30, 20], [10, 5]], "rectangle"))
    assert read_one(tmp_path, make_image, text).objects == (Obj("helmet", Box(10, 5, 30, 20)),)


def test_labelme_polygon_becomes_an_outline(tmp_path, make_image):
    """多边形读成轮廓，框取它的外接矩形。"""
    text = labelme(64, 48, ("head", [[10, 5], [30, 5], [20, 25]], "polygon"))
    expected = Obj("head", Box(10, 5, 30, 25), polygons=((10, 5, 30, 5, 20, 25),))
    assert read_one(tmp_path, make_image, text).objects == (expected,)


def test_labelme_skips_other_shapes_with_warning(tmp_path, make_image, caplog):
    """圆、线、点不是目标标注：跳过并提醒一次；只剩它们的图算“无目标”。"""
    with caplog.at_level(logging.WARNING):
        sample = read_one(tmp_path, make_image, labelme(64, 48, ("p", [[1, 1]], "point")))
    assert sample.status == "no_objects"
    assert "跳过了 1 个" in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        labelme(64, 48, ("helmet", [[1, 1]], "rectangle")),  # 矩形只有一个点
        labelme(64, 48, ("", [[1, 1], [5, 5]], "rectangle")),  # 没有类别名
        '{"images": []}',  # 不是 LabelMe 的 JSON
        "{",  # 写坏的 JSON
    ],
)
def test_labelme_broken_files_are_user_errors(tmp_path, make_image, text):
    """标注写错：报 AnnotationError，说清是哪个文件。"""
    with pytest.raises(AnnotationError, match=r"a\.json"):
        read_one(tmp_path, make_image, text)


@pytest.mark.parametrize("label", ["{p}/a.json", "{p}/labels/a.json"])
def test_labelme_layouts(tmp_path, lay_out, label):
    """JSON 和图片放在一起、单独放一个文件夹，都能直接读。"""
    lay_out(tmp_path, "{p}/a.jpg", label, labelme(64, 48, ("a", [[1, 1], [5, 5]], "rectangle")))
    samples = READERS.get("labelme")(tmp_path).samples
    assert [s.id for s in samples] == ["train/a.jpg", "valid/a.jpg"]
    assert all(s.objects == (Obj("a", Box(1, 1, 5, 5)),) for s in samples)


def test_four_formats_give_the_same_samples(tmp_path, make_image):
    """同一张图的同一份标注，用四种格式写出来，读成统一表示后完全相同（样本身份、坐标都一样）。"""
    make_image(tmp_path / "raw" / "site01" / "a.jpg", size=(64, 48))
    sample = Sample("site01/a.jpg", 64, 48, "labeled", (Obj("helmet", Box(10, 6, 30, 20)),))
    for fmt in ("voc", "coco", "yolo"):
        WRITERS.get(fmt)([sample], tmp_path / fmt, classes=("helmet",), images=tmp_path / "raw")
    make_image(tmp_path / "labelme" / "site01" / "a.jpg", size=(64, 48))
    text = labelme(64, 48, ("helmet", [[10, 6], [30, 20]], "rectangle"))
    (tmp_path / "labelme" / "site01" / "a.json").write_text(text, encoding="utf-8")
    for fmt in ("voc", "coco", "yolo", "labelme"):
        assert READERS.get(fmt)(tmp_path / fmt).samples == [sample]
