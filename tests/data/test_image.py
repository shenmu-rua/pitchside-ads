"""图片信息：只读文件头，尺寸按 EXIF 方向校正，框按 EXIF 方向变换到显示方向。"""

import pytest
from PIL import Image, ImageOps

from pitchside_ads.data.core.errors import AnnotationError, ImageReadError
from pitchside_ads.data.core.image import align_to_display, orient_box, read_image_info
from pitchside_ads.data.core.model import Box, Obj


def red_box(image: Image.Image) -> Box:
    """找出图里红色像素的外接框（像素范围换算成角点坐标）。"""
    rgb = image.convert("RGB")
    xs, ys = [], []
    for y in range(rgb.height):
        for x in range(rgb.width):
            r, g, b = rgb.getpixel((x, y))
            if r > 180 and g < 80 and b < 80:
                xs.append(x)
                ys.append(y)
    return Box(min(xs), min(ys), max(xs) + 1, max(ys) + 1)


def test_portrait_photo_size_is_swapped(tmp_path, make_image):
    """EXIF 方向为 6 的照片：文件里是 64×48，显示出来是 48×64。"""
    info = read_image_info(make_image(tmp_path / "p.jpg", size=(64, 48), orientation=6))
    assert (info.width, info.height) == (48, 64)
    assert (info.raw_width, info.raw_height, info.orientation) == (64, 48, 6)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orient_box_matches_what_viewers_show(tmp_path, make_image, orientation):
    """八种方向下，变换后的框与图片按 EXIF 显示出来（Pillow 的 exif_transpose）时红框的位置一致。"""
    path = make_image(
        tmp_path / "a.png", size=(60, 40), orientation=orientation, rect=(10, 5, 25, 15)
    )
    with Image.open(path) as image:
        shown = red_box(ImageOps.exif_transpose(image))
    assert orient_box(Box(10, 5, 25, 15), orientation, 60, 40) == shown


def test_broken_file_is_a_user_error(tmp_path):
    """不是图片的文件：报 ImageReadError，带上文件名。"""
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageReadError) as info:
        read_image_info(bad)
    assert "bad.jpg" in info.value.message


def test_align_to_display(tmp_path, make_image):
    """声明的尺寸是显示方向：不变；是文件像素方向：按 EXIF 变换；都对不上：报错。"""
    info = read_image_info(make_image(tmp_path / "p.jpg", size=(60, 40), orientation=6))
    objects = (Obj("helmet", Box(10, 5, 25, 15)),)
    assert align_to_display(objects, None, info, "a.xml") == objects
    assert align_to_display(objects, (40, 60), info, "a.xml") == objects
    turned = align_to_display(objects, (60, 40), info, "a.xml")
    assert turned[0].box == orient_box(Box(10, 5, 25, 15), 6, 60, 40)
    with pytest.raises(AnnotationError) as caught:
        align_to_display(objects, (100, 100), info, "a.xml")
    assert "a.xml" in caught.value.message


def test_shapes_follow_exif_together_with_the_box(tmp_path, make_image, task_objects):
    """竖拍照片：框、轮廓、关键点一起转到显示方向；没有标注的关键点仍然是 0。"""
    info = read_image_info(make_image(tmp_path / "p.jpg", size=(64, 48), orientation=6))
    outline, points = task_objects["obb"].polygons, task_objects["pose"].keypoints
    obj = Obj("a", Box(10, 5, 30, 25), difficult=True, polygons=outline, keypoints=points)
    [turned] = align_to_display((obj,), (64, 48), info, "p")
    xs, ys = turned.polygons[0][::2], turned.polygons[0][1::2]
    assert turned.box == Box(min(xs), min(ys), max(xs), max(ys)) == Box(23, 10, 43, 30)
    assert turned.keypoints == ((40.0, 12.0, 2), (40.0, 28.0, 1), (0.0, 0.0, 0))
    assert turned.difficult  # 只换坐标，别的字段原样保留


def test_fallback_codec_missing_is_a_read_error(monkeypatch, tmp_path):
    def unavailable(path):
        raise ModuleNotFoundError("missing fallback decoder")

    monkeypatch.setattr(Image, "open", unavailable)
    with pytest.raises(ImageReadError, match=r"bad\.png"):
        read_image_info(tmp_path / "bad.png")
