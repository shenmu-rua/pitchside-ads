"""COCO 读写：宽高换算、类别编号、标注状态、轮廓与关键点、几个 JSON、几种常见的摆法、出错时的提示。"""

import json

import pytest

from pitchside_ads.data.convert.registry import READERS, WRITERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample


def coco_file(path, images, annotations, categories=((1, "helmet"), (2, "head"))):
    """写一份 COCO。images 每项是 (id, file_name)，图片都是 64×48；annotations 每项是标注的字段。"""
    data = {
        "images": [{"id": i, "file_name": f, "width": 64, "height": 48} for i, f in images],
        "annotations": [{"id": n, **a} for n, a in enumerate(annotations, start=1)],
        "categories": [{"id": i, "name": name} for i, name in categories],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def ann(image_id=1, category_id=1, bbox=(10, 5, 20, 15), **more):
    """一条标注。"""
    return {"image_id": image_id, "category_id": category_id, "bbox": list(bbox), **more}


def read(root):
    """用 COCO 读取器读，返回样本。"""
    return READERS.get("coco")(root).samples


def test_coco_converts_xywh_and_crowd(tmp_path, make_image):
    """bbox 是左上角加宽高；iscrowd 变成 crowd 标记；类别按 categories 的编号对应。"""
    make_image(tmp_path / "images" / "site01" / "a.jpg")
    rle = {"counts": "abc", "size": [48, 64]}  # 一群目标的分割用 RLE 编码：只保留框
    coco_file(
        tmp_path / "annotations.json",
        [(7, "site01\\a.jpg")],
        [ann(7, 2, iscrowd=1, segmentation=rle)],
    )
    expected = (Obj("head", Box(10, 5, 30, 20), crowd=True),)
    assert read(tmp_path) == [Sample("site01/a.jpg", 64, 48, "labeled", expected)]


def test_coco_listed_without_annotations_is_no_objects(tmp_path, make_image):
    """列在 images 里但没有标注的图片是“无目标”；目录里有、没列出的图片按 missing_label 解释。"""
    make_image(tmp_path / "images" / "listed.jpg")
    make_image(tmp_path / "images" / "unlisted.jpg")
    coco_file(tmp_path / "annotations.json", [(1, "listed.jpg")], [])
    assert [s.status for s in read(tmp_path)] == ["no_objects", "unlabeled"]


@pytest.mark.parametrize(
    ("image", "label", "file_name"),
    [
        ("images/{p}/a.jpg", "annotations/{p}.json", "{p}/a.jpg"),  # 每份一个 JSON
        ("{p}/a.jpg", "{p}/_annotations.coco.json", "a.jpg"),  # Roboflow：和图片放在一起
        ("images/{p}2017/{p}.jpg", "annotations/instances_{p}2017.json", "{p}.jpg"),  # 官方
    ],
)
def test_coco_layouts(tmp_path, make_image, image, label, file_name):
    """几种常见的摆法，每一份一个 JSON，都能直接读。"""
    for part in ("train", "valid"):
        make_image(tmp_path / image.format(p=part))
        coco_file(tmp_path / label.format(p=part), [(1, file_name.format(p=part))], [ann()])
    samples = read(tmp_path)
    assert len(samples) == 2
    assert all(s.objects == (Obj("helmet", Box(10, 5, 30, 20)),) for s in samples)


def test_coco_two_annotation_files_for_one_image(tmp_path, make_image):
    """同一批图片有两份标注（例如 instances 和 person_keypoints）：不知道用哪份，报错；说明文字不算标注。"""
    make_image(tmp_path / "images" / "a.jpg")
    coco_file(tmp_path / "annotations" / "instances.json", [(1, "a.jpg")], [ann()])
    captions = {"images": [{"id": 1, "file_name": "a.jpg"}], "annotations": [{"caption": "…"}]}
    (tmp_path / "annotations" / "captions.json").write_text(json.dumps(captions), encoding="utf-8")
    assert len(read(tmp_path)) == 1
    coco_file(tmp_path / "annotations" / "person_keypoints.json", [(1, "a.jpg")], [ann()])
    with pytest.raises(AnnotationError, match="两份标注"):
        read(tmp_path)


@pytest.mark.parametrize(
    ("bad", "word"),
    [
        (ann(category_id=9), "类别编号 9"),
        (ann(bbox=(1, 2, 3)), "bbox"),
        (ann(segmentation=[[1, 2, 3, 4]]), "segmentation"),
        ({"category_id": 1}, "image_id"),
    ],
)
def test_coco_broken_annotations_are_user_errors(tmp_path, make_image, bad, word):
    """标注写错：报 AnnotationError，说清是哪个文件、哪里不对。"""
    make_image(tmp_path / "images" / "a.jpg")
    coco_file(tmp_path / "annotations.json", [(1, "a.jpg")], [bad])
    with pytest.raises(AnnotationError, match=word) as info:
        read(tmp_path)
    assert "annotations.json" in info.value.message


def test_coco_without_annotations_or_with_other_images(tmp_path, make_image):
    """没有 COCO 标注、标注里的图片一张都找不到：都报错，不能当成“全部未标注”。"""
    make_image(tmp_path / "images" / "a.jpg")
    with pytest.raises(AnnotationError, match="没有 COCO 标注"):
        read(tmp_path)
    coco_file(tmp_path / "annotations.json", [(1, "other.jpg")], [ann()])
    with pytest.raises(AnnotationError, match="一张都找不到"):
        read(tmp_path)


@pytest.mark.parametrize("task", ["detect", "segment", "obb", "pose"])
def test_coco_keeps_every_task(task, task_objects, tmp_path, make_image):
    """COCO 同时写得下框、轮廓、关键点：四种任务写出再读回，都不丢东西；difficult 写不下，会说明。"""
    make_image(tmp_path / "raw" / "a.jpg", size=(64, 48))
    sample = Sample("a.jpg", 64, 48, "labeled", (task_objects[task],))
    write, out = WRITERS.get("coco"), tmp_path / "out"
    assert write([sample], out, classes=("a",), images=tmp_path / "raw", task=task) == []
    assert read(out) == [sample]
    hard = Sample("a.jpg", 64, 48, "labeled", (Obj("a", Box(1, 1, 5, 5), difficult=True),))
    [note] = write([hard], tmp_path / "hard", classes=("a",), images=tmp_path / "raw")
    assert "difficult" in note
