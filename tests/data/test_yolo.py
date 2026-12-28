"""YOLO 读取器：比例换算、四种任务的行格式、类别表的几种写法、几种常见的摆法、出错时的提示。"""

import pytest

from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj

BOX = "0 0.3125 0.25 0.3125 0.25\n"  # 64×48 的图上是 Box(10, 6, 30, 18)


def yolo_files(root, rel, text, classes="helmet\nhead\n"):
    """写一个 YOLO 的 txt（以及 classes.txt）。"""
    (root / "classes.txt").write_text(classes, encoding="utf-8")
    path = root / "labels" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_yolo_converts_relative_center_to_pixels(tmp_path, make_image):
    """YOLO 的中心点加宽高（比例）换算成绝对像素的两个角点。"""
    make_image(tmp_path / "images" / "a.jpg", size=(64, 48))
    yolo_files(tmp_path, "a.txt", "1 0.5 0.5 0.25 0.5\n")
    [sample] = READERS.get("yolo")(tmp_path).samples
    assert sample.objects == (Obj("head", Box(24, 12, 40, 36)),)


def test_yolo_empty_txt_is_no_objects(tmp_path, make_image):
    """空的 txt 是“无目标”；没有 txt 的图片按 missing_label 解释。"""
    make_image(tmp_path / "images" / "empty.jpg")
    make_image(tmp_path / "images" / "nolabel.jpg")
    yolo_files(tmp_path, "empty.txt", "")
    assert [s.status for s in READERS.get("yolo")(tmp_path).samples] == ["no_objects", "unlabeled"]


def test_yolo_bad_lines_are_user_errors(tmp_path, make_image):
    """类别编号超出范围、数字个数不对：报 AnnotationError，说清第几行。"""
    make_image(tmp_path / "images" / "a.jpg")
    yolo_files(tmp_path, "a.txt", "0 0.5 0.5 0.1 0.1\n5 0.5 0.5 0.1 0.1\n")
    with pytest.raises(AnnotationError, match="第 2 行"):
        READERS.get("yolo")(tmp_path)


def test_yolo_requires_classes_txt(tmp_path, make_image):
    """没有 classes.txt：编号对应不到类别名，报错并说明。"""
    make_image(tmp_path / "images" / "a.jpg")
    with pytest.raises(AnnotationError, match=r"classes\.txt"):
        READERS.get("yolo")(tmp_path)


@pytest.mark.parametrize("line", ["0.5 .5 .5 .1 .1", "0 .5 nan .1 .1", "0 .5 .5 .1", "a b"])
def test_yolo_lines_that_are_not_numbers(tmp_path, make_image, line):
    """编号不是整数、坐标不是数字、个数不够：都报错，不能带着坏坐标往下走。"""
    make_image(tmp_path / "images" / "a.jpg")
    yolo_files(tmp_path, "a.txt", line + "\n")
    with pytest.raises(AnnotationError, match="第 1 行"):
        READERS.get("yolo")(tmp_path)


@pytest.mark.parametrize(
    ("image", "label", "table"),
    [
        ("images/{p}/a.jpg", "labels/{p}/a.txt", "classes.txt"),  # 标准
        ("images/{p}/a.jpg", "labels/{p}/a.txt", "data.yaml"),  # Ultralytics
        ("{p}/images/a.jpg", "{p}/labels/a.txt", "data.yaml"),  # Roboflow
        ("{p}/a.jpg", "{p}/a.txt", "obj.names"),  # darknet：图片和 txt 混放
        ("images/{p}/a.jpg", "labels/{p}/a.txt", "labels/classes.txt"),  # LabelImg
    ],
)
def test_yolo_layouts(tmp_path, lay_out, image, label, table):
    """网上常见的几种摆法、类别表的几种写法，都能直接读。"""
    lay_out(tmp_path, image, label, BOX)
    text = "names: [helmet, head]\n" if table.endswith(".yaml") else "helmet\nhead\n"
    (tmp_path / table).write_text(text, encoding="utf-8")
    samples = READERS.get("yolo")(tmp_path).samples
    assert [s.id for s in samples] == ["train/a.jpg", "valid/a.jpg"]
    assert all(s.objects == (Obj("helmet", Box(10, 6, 30, 18)),) for s in samples)


def test_nearest_class_table_wins(tmp_path, lay_out):
    """两份数据各有各的类别表：每个标注用离自己最近的那一张。"""
    for part, name in (("a", "helmet"), ("b", "vest")):
        lay_out(tmp_path / part, "{p}/images/a.jpg", "{p}/labels/a.txt", BOX)
        (tmp_path / part / "classes.txt").write_text(name + "\n", encoding="utf-8")
    samples = READERS.get("yolo")(tmp_path).samples
    assert [s.objects[0].cls for s in samples] == ["helmet", "helmet", "vest", "vest"]


@pytest.mark.parametrize(
    ("other", "text"), [("data.yaml", "names: [helmet, head]\n"), ("obj.names", "helmet\nhead\n")]
)
def test_two_different_class_tables_side_by_side(tmp_path, make_image, other, text):
    """同一个文件夹里两张类别表顺序不同：选错了类别会整个对调，程序却照常跑完，所以必须报错。"""
    make_image(tmp_path / "images" / "a.jpg")
    yolo_files(tmp_path, "a.txt", BOX, classes="head\nhelmet\n")
    (tmp_path / other).write_text(text, encoding="utf-8")
    with pytest.raises(AnnotationError, match="类别表不一致"):
        READERS.get("yolo")(tmp_path)
    (tmp_path / "classes.txt").write_text("helmet\nhead\n", encoding="utf-8")  # 改成一样：没有歧义
    assert READERS.get("yolo")(tmp_path).samples[0].objects[0].cls == "helmet"


@pytest.mark.parametrize("names", ["{0: helmet, 2: head}", "helmet"])
def test_broken_names_in_yaml(tmp_path, lay_out, names):
    """names 缺了一个编号、写成一个词：报错，不能让类别悄悄错位。"""
    lay_out(tmp_path, "{p}/images/a.jpg", "{p}/labels/a.txt", BOX)
    (tmp_path / "data.yaml").write_text(f"names: {names}\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match=r"data\.yaml"):
        READERS.get("yolo")(tmp_path)


def test_image_lists_are_not_labels(tmp_path, lay_out, caplog):
    """train.txt 这类图片清单也是 txt，但不是标注：不提醒。"""
    lay_out(tmp_path, "{p}/a.jpg", "{p}/a.txt", BOX)
    (tmp_path / "obj.names").write_text("helmet\n", encoding="utf-8")
    (tmp_path / "train.txt").write_text("data/a.jpg\n", encoding="utf-8")
    READERS.get("yolo")(tmp_path)
    assert "train.txt" not in caplog.text


@pytest.mark.parametrize(
    "line",
    [
        "0 .5 .5 .4 .4 .3 .3 2",  # 1 个点：数字个数是单数
        "0 .5 .5 .4 .4 .3 .3 2 .7 .3 2 .7 .7 2 .3 .7 2",  # 4 个点：恰好是双数，看着像轮廓
    ],
)
def test_keypoints_need_kpt_shape(tmp_path, make_image, line):
    """关键点数据没有 kpt_shape：报错并提示去 data.yaml 里写，不能当成轮廓读进来。"""
    make_image(tmp_path / "images" / "a.jpg")
    yolo_files(tmp_path, "a.txt", line + "\n")
    with pytest.raises(AnnotationError) as info:
        READERS.get("yolo")(tmp_path)
    assert "kpt_shape" in info.value.hint


def test_kpt_shape_must_be_a_pair(tmp_path, make_image):
    """kpt_shape 只写了一个数：报错，不能让程序崩溃。"""
    make_image(tmp_path / "a.jpg")
    (tmp_path / "a.txt").write_text(BOX, encoding="utf-8")
    (tmp_path / "data.yaml").write_text("names: [person]\nkpt_shape: 17\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match="kpt_shape"):
        READERS.get("yolo")(tmp_path)
