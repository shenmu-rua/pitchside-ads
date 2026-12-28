"""绘制：颜色只有一个来源；随图片尺寸缩放；标签互相避让；同样的标签只渲染一次；没有中文字体时用类别名。"""

from PIL import Image

from pitchside_ads.common import draw as common_draw
from pitchside_ads.infer.draw import PALETTE, Renderer, _overlap
from pitchside_ads.models.prediction import Detection

NAMES = {"helmet": "已戴安全帽", "head": "未戴安全帽"}


def test_colors_come_from_one_place():
    """类别按类别表的顺序取固定颜色：换一个 Renderer 也一样。"""
    a, b = Renderer(["helmet", "head"], NAMES), Renderer(["helmet", "head"])
    assert a.colors == b.colors == {"helmet": PALETTE[0], "head": PALETTE[1]}


def test_sizes_scale_with_the_image():
    """640 像素：线宽 2、字号 14；1920 像素：放大三倍。"""
    r = Renderer(["helmet"])
    assert r.sizes((640, 480)) == (2, 14) and r.sizes((1920, 1080)) == (6, 42)


def test_labels_do_not_overlap():
    """三个挨在一起的框：标签都不重叠，也都在图内。"""
    r = Renderer(["helmet", "head"], NAMES)
    dets = [
        Detection("helmet", 0.9, 100, 100, 140, 140),
        Detection("head", 0.8, 105, 102, 145, 142),
        Detection("helmet", 0.7, 110, 98, 150, 138),
    ]
    placements = r.layout((640, 480), dets)
    assert len(placements) == 3
    for i, p in enumerate(placements):
        assert p.label[1] >= 0 and p.label[3] <= 480
        assert not any(_overlap(p.label, q.label) for q in placements[i + 1 :])


def test_same_label_is_rendered_once():
    """同一帧画两遍：第二遍全部命中缓存，不再渲染文字；原图不变。"""
    r = Renderer(["helmet"], NAMES)
    image = Image.new("RGB", (320, 240), "gray")
    dets = [Detection("helmet", 0.9, 10, 40, 60, 90)]
    out = r.draw(image, dets)
    assert r.renders == 1 and out is not image and image.getpixel((10, 40)) == (128, 128, 128)
    r.draw(image, dets)
    assert r.renders == 1


def test_without_a_chinese_font_class_names_are_used(monkeypatch):
    """找不到中文字体：标签用类别名，不画一串方框。"""
    monkeypatch.setattr(common_draw, "FONT_CANDIDATES", ())
    monkeypatch.delenv(common_draw.ENV_FONT, raising=False)
    r = Renderer(["helmet", "head"], NAMES)
    assert r.names == {"helmet": "helmet", "head": "head"}
    r.draw(Image.new("RGB", (100, 80)), [Detection("head", 0.5, 10, 30, 40, 60)])
