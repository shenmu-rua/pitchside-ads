"""VOC 读取器：从 1 起算的坐标、三种标注状态、EXIF 方向、几种常见的摆法、出错时的提示。"""

import logging

import pytest

from pitchside_ads.common.errors import NotRegisteredError
from pitchside_ads.data.convert.registry import READERS
from pitchside_ads.data.core.errors import AnnotationError
from pitchside_ads.data.core.model import Box, Obj, Sample


def voc_xml(width, height, *objects):
    """拼一份 VOC 的 XML。objects 每项是 (类别, xmin, ymin, xmax, ymax[, difficult])。"""
    parts = [f"<annotation><size><width>{width}</width><height>{height}</height></size>"]
    for cls, xmin, ymin, xmax, ymax, *rest in objects:
        difficult = rest[0] if rest else 0
        parts.append(
            f"<object><name>{cls}</name><difficult>{difficult}</difficult><bndbox><xmin>{xmin}</xmin>"
            f"<ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox></object>"
        )
    return "".join(parts) + "</annotation>"


def voc_files(root, rel, xml):
    """把一份 XML 写到 Annotations/ 下对应的位置。"""
    path = root / "Annotations" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")


def test_voc_converts_one_based_pixels(tmp_path, make_image):
    """VOC 从 1 起算：xmin=11 换算成 x1=10；xmax 原样作为 x2；difficult 变成标记。"""
    make_image(tmp_path / "JPEGImages" / "site01" / "a.jpg", size=(64, 48))
    voc_files(tmp_path, "site01/a.xml", voc_xml(64, 48, ("helmet", 11, 6, 30, 20, 1)))
    [sample] = READERS.get("voc")(tmp_path).samples
    assert sample == Sample(
        "site01/a.jpg", 64, 48, "labeled", (Obj("helmet", Box(10, 5, 30, 20), difficult=True),)
    )


def test_voc_reports_where_images_are(tmp_path, make_image):
    """读取器除了样本，还告诉调用者图片在哪：写出、导出时要把图片放进新目录。"""
    make_image(tmp_path / "JPEGImages" / "a.jpg")
    assert READERS.get("voc")(tmp_path).images == tmp_path / "JPEGImages"


def test_voc_three_statuses(tmp_path, make_image):
    """没有目标的 XML 是“无目标”；没有 XML 的图片按 missing_label 解释，默认是“未标注”。"""
    make_image(tmp_path / "JPEGImages" / "empty.jpg")
    make_image(tmp_path / "JPEGImages" / "nolabel.jpg")
    voc_files(tmp_path, "empty.xml", voc_xml(64, 48))
    read = READERS.get("voc")
    assert [s.status for s in read(tmp_path).samples] == ["no_objects", "unlabeled"]
    assert [s.status for s in read(tmp_path, missing_label="no_objects").samples] == [
        "no_objects",
        "no_objects",
    ]


def test_voc_portrait_photo_boxes_follow_exif(tmp_path, make_image):
    """竖拍照片：XML 按文件像素方向（64×48）标注时，框被变换到显示方向（48×64）。"""
    make_image(tmp_path / "JPEGImages" / "p.jpg", size=(64, 48), orientation=6)
    voc_files(tmp_path, "p.xml", voc_xml(64, 48, ("head", 11, 6, 25, 15)))
    [sample] = READERS.get("voc")(tmp_path).samples
    assert (sample.width, sample.height) == (48, 64)
    assert sample.objects[0].box == Box(48 - 15, 10, 48 - 5, 25)  # 方向 6：x' = H - y，y' = x


def test_voc_orphan_annotation_is_skipped_with_warning(tmp_path, make_image, caplog):
    """找不到图片的标注：跳过，并提醒一次。"""
    make_image(tmp_path / "JPEGImages" / "a.jpg")
    voc_files(tmp_path, "a.xml", voc_xml(64, 48))
    voc_files(tmp_path, "ghost.xml", voc_xml(64, 48))
    with caplog.at_level(logging.WARNING):
        samples = READERS.get("voc")(tmp_path).samples
    assert [s.id for s in samples] == ["a.jpg"]
    assert "ghost.xml" in caplog.text


def test_voc_broken_xml_is_a_user_error(tmp_path, make_image):
    """XML 写坏了：报 AnnotationError，说清是哪个文件。"""
    make_image(tmp_path / "JPEGImages" / "a.jpg")
    voc_files(tmp_path, "a.xml", "<annotation><object>")
    with pytest.raises(AnnotationError) as info:
        READERS.get("voc")(tmp_path)
    assert "Annotations/a.xml" in info.value.message


@pytest.mark.parametrize(
    ("image", "label", "sample_id"),
    [
        ("JPEGImages/{p}/a.jpg", "Annotations/{p}/a.xml", "{p}/a.jpg"),  # 标准
        ("{p}/a.jpg", "{p}/a.xml", "{p}/a.jpg"),  # 图片和标注混放（Roboflow）
        ("{p}/images/a.jpg", "{p}/annotations/a.xml", "{p}/a.jpg"),  # 每份各有一套（Kaggle）
        ("v3/JPEGImages/{p}/a.jpg", "v3/Annotations/{p}/a.xml", "v3/{p}/a.jpg"),  # 外面多套一层
    ],
)
def test_voc_layouts(tmp_path, lay_out, image, label, sample_id):
    """网上常见的几种摆法都能直接读：身份符合规则，每张图配上自己的标注。"""
    lay_out(tmp_path, image, label, voc_xml(64, 48, ("helmet", 11, 7, 30, 18)))
    samples = READERS.get("voc")(tmp_path).samples
    assert [s.id for s in samples] == [sample_id.format(p=p) for p in ("train", "valid")]
    assert all(s.objects == (Obj("helmet", Box(10, 6, 30, 18)),) for s in samples)


def test_wrong_format_is_an_error_not_unlabeled(tmp_path, make_image):
    """把 YOLO 数据当成 VOC：报错并说出目录里有什么，而不是得到一批“未标注”。"""
    make_image(tmp_path / "images" / "a.jpg")
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(AnnotationError, match=r"1 个 \.txt"):
        READERS.get("voc")(tmp_path)


def test_readers_are_found_by_name():
    """读取器按名字查表；写错名字时提示最相近的名字。"""
    with pytest.raises(NotRegisteredError) as info:
        READERS.get("vocc")
    assert "是不是想写 voc" in info.value.hint
