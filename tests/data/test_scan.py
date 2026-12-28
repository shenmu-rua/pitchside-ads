"""自动扫描：身份只看文件自己的路径，配对不猜，对不上时不悄悄通过。"""

from pathlib import Path

import pytest

from pitchside_ads.data.convert.scan import check_format, identity, pair, scan, source_data
from pitchside_ads.data.core.errors import AnnotationError


def touch(root: Path, *names: str) -> list[Path]:
    """在 root 下建几个文件，返回它们的路径。扫描只看文件名，不需要真的图片。"""
    paths = [root / name for name in names]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    return paths


@pytest.mark.parametrize(
    "rel", ["train/images/a.jpg", "images/train/a.jpg", "train/a.jpg", "train/IMG/a.jpg"]
)
def test_identity_does_not_depend_on_the_layout(rel):
    """同一张图换几种摆法，身份都是 train/a.jpg；说明用途的目录名不分大小写。"""
    assert identity(Path(rel)) == "train/a.jpg"


def test_new_data_does_not_change_old_identities(tmp_path):
    """新增一份数据，老样本的身份一个都不变：hash 划分的稳定性靠的就是这一条。"""
    touch(tmp_path, "v1/images/a.jpg", "v1/images/b.jpg")
    old = set(scan(tmp_path).images)
    touch(tmp_path, "v2/images/a.jpg", "c.jpg")
    assert old < set(scan(tmp_path).images)


def test_scan_skips_files_that_only_look_like_samples(tmp_path):
    """macOS 压缩包的附属文件、隐藏文件、VOC 自带的分割掩码，都不算样本。"""
    touch(tmp_path, "JPEGImages/a.jpg", "JPEGImages/._a.jpg", "__MACOSX/a.jpg")
    touch(tmp_path, "SegmentationClass/a.png", "SegmentationObject/a.png")
    assert list(scan(tmp_path).images) == ["a.jpg"]


def test_no_images_is_an_error(tmp_path):
    """一张图片都没有（比如压缩包没解压）：报错，不能算“成功转换 0 张”。"""
    touch(tmp_path, "data.zip")
    with pytest.raises(AnnotationError):
        scan(tmp_path)


def test_same_identity_twice_is_an_error(tmp_path):
    """两张图片算出同一个身份：报错，并指出两个位置。"""
    touch(tmp_path, "images/a.jpg", "JPEGImages/a.jpg")
    with pytest.raises(AnnotationError) as info:
        scan(tmp_path)
    assert "JPEGImages/a.jpg、images/a.jpg" in info.value.message


def test_pair_uses_the_same_rule_for_labels(tmp_path):
    """三份数据里文件名都是 a：各配各的，不会串。同名不同扩展名的图片共用一份标注。"""
    touch(tmp_path, "train/images/a.jpg", "train/images/a.png", "valid/images/a.jpg", "test/a.jpg")
    labels = touch(tmp_path, "train/labels/a.txt", "labels/valid/a.txt")
    matched, orphans = pair(scan(tmp_path), labels)
    assert matched == {
        "train/a.jpg": labels[0],
        "train/a.png": labels[0],
        "valid/a.jpg": labels[1],
    }
    assert orphans == []


def test_pair_falls_back_to_unique_names_only(tmp_path):
    """目录对不上时按文件名配，但名字必须唯一；出现两次的不猜。"""
    touch(tmp_path, "photos/only.jpg", "photos/x/twice.jpg", "photos/y/twice.jpg")
    labels = touch(tmp_path, "boxes/only.xml", "boxes/twice.xml")
    matched, orphans = pair(scan(tmp_path), labels)
    assert matched == {"photos/only.jpg": labels[0]}
    assert orphans == [labels[1]]


def test_two_labels_for_one_image_is_an_error(tmp_path):
    """一张图有两份标注：不知道该用哪一份，报错。"""
    touch(tmp_path, "images/a.jpg")
    labels = touch(tmp_path, "labels/a.txt", "a.txt")
    with pytest.raises(AnnotationError, match="两份标注"):
        pair(scan(tmp_path), labels)


@pytest.mark.parametrize(
    ("image", "in_place"),
    [("JPEGImages/s1/a.jpg", True), ("train/a.jpg", True), ("train/images/a.jpg", False)],
)
def test_source_data_tells_where_images_are(tmp_path, image, in_place):
    """图片在“某个目录 / 身份”的位置时直接用；不在时附上每张图的实际位置。"""
    [path] = touch(tmp_path, image)
    data = source_data(scan(tmp_path), [])
    assert (data.files is None) is in_place
    if in_place:
        assert data.images / identity(Path(image)) == path
    else:
        assert data.files == {"train/a.jpg": path}


@pytest.mark.parametrize("name", ["labels/a.txt", "a.json"])
def test_check_format_notices_other_labels(tmp_path, name):
    """配不上 VOC 标注，目录里却有别的格式：报错并说明有什么。只有说明文件时不报。"""
    touch(tmp_path, "images/a.jpg", "README.txt")
    check_format(scan(tmp_path), "voc", {}, [])  # 真的没有标注：可以，全部是未标注
    touch(tmp_path, name)
    with pytest.raises(AnnotationError, match=f"1 个 {Path(name).suffix}"):
        check_format(scan(tmp_path), "voc", {}, [])


def test_mask_among_labels_is_an_error(tmp_path):
    """标注文件夹里放着同名的掩码图：它会配到同一份标注，变成一张假的“已标注”样本，所以报错。"""
    touch(tmp_path, "images/a.jpg", "labels/a.png")
    with pytest.raises(AnnotationError, match="同一份标注"):
        scan(tmp_path)


def test_unsupported_images_are_mentioned(tmp_path, caplog):
    """还不支持的图片格式不能一声不响地漏掉：说清有几个、是什么。"""
    touch(tmp_path, "images/a.jpg", "images/b.tif", "images/c.TIF")
    assert list(scan(tmp_path).images) == ["a.jpg"]
    assert "2 个 .tif" in caplog.text


def test_label_text_is_utf8_with_or_without_bom(tmp_path):
    """带 BOM 的 UTF-8（Windows 上常见）照常读；GBK 报错并说明怎么改，不能让程序崩溃。"""
    touch(tmp_path, "a.jpg")
    found = scan(tmp_path)
    path = tmp_path / "classes.txt"
    path.write_bytes(b"\xef\xbb\xbfhelmet\n")
    assert found.read_text(path) == "helmet\n"
    path.write_bytes("安全帽\n".encode("gbk"))
    with pytest.raises(AnnotationError, match="UTF-8"):
        found.read_text(path)
