"""demo 预测器可以用在任意文件夹里的图片上：不在 images/ 目录下时没有标注，只模拟误报和杂框，不报错。"""

from PIL import Image

from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.predictors.demo import DemoPredictor, label_path


def test_images_outside_an_images_folder(make_model, tmp_path):
    """桌面端、推理配置里常见的“随便一个照片文件夹”：照样能预测。"""
    picture = tmp_path / "photos" / "site.jpg"
    picture.parent.mkdir()
    Image.new("RGB", (64, 48), (90, 90, 90)).save(picture)
    assert label_path(picture) is None
    predictor = DemoPredictor(find_model(make_model("20261214-100000-aaaa").ref), conf=0.0)
    [found] = predictor.predict([picture])
    assert all(d.cls in ("helmet", "head") for d in found)
