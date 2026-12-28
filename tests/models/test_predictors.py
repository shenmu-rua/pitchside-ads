"""预测器：demo 按标注模拟一个会犯错的模型；结果确定。"""

import importlib.machinery
import sys
import types

import pytest
from PIL import Image

from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.predictor import load_predictor
from pitchside_ads.models.predictors.demo import label_path
from pitchside_ads.models.predictors.yolo import ClassMismatchError


def yolo_images(folder, n=6):
    """在 folder/images 下造 n 张 64×48 的图，在 folder/labels 下写对应的 YOLO 标注（每张一个 helmet、一个 head）。"""
    images = []
    for i in range(n):
        image = folder / "images" / f"{i}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (i * 30, 90, 160)).save(image)
        label = folder / "labels" / f"{i}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n", encoding="utf-8")
        images.append(image)
    return images


def test_label_path_follows_the_yolo_layout(tmp_path):
    """标注文件：把路径里最后一个 images 换成 labels，扩展名换成 .txt。"""
    assert (
        label_path(tmp_path / "test" / "images" / "site01" / "a.jpg")
        == tmp_path / "test" / "labels" / "site01" / "a.txt"
    )


def test_demo_without_mistakes_reproduces_the_labels(make_model, tmp_path):
    """不漏、不错、不误报时，demo 预测出的类别与标注一致，框与标注的偏差不超过 8%。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    images = yolo_images(tmp_path)
    predictions = load_predictor(entry, "demo", miss=0.0, swap=0.0, background=0.0).predict(images)
    assert len(predictions) == len(images)
    for found in predictions:
        main = [d for d in found if d.score >= 0.55]
        assert sorted(d.cls for d in main) == ["head", "helmet"]
        helmet = next(d for d in main if d.cls == "helmet")
        assert abs(helmet.x1 - 8) <= 16 * 0.08 + 0.01 and abs(helmet.y1 - 12) <= 24 * 0.08 + 0.01


def test_demo_is_deterministic_and_respects_conf(make_model, tmp_path):
    """同样的图片和种子，结果相同；低于置信度阈值的框不输出。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    images = yolo_images(tmp_path)
    low = load_predictor(entry, "demo", conf=0.001).predict(images)
    assert low == load_predictor(entry, "demo", conf=0.001).predict(images)
    high = load_predictor(entry, "demo", conf=0.5).predict(images)
    assert all(d.score >= 0.5 for found in high for d in found)
    assert sum(map(len, low)) > sum(map(len, high))


def test_registry_lists_predictors(workspace):
    """pitchside registry list predictors：列出预测器，以及依赖装没装。"""
    from click.testing import CliRunner

    from pitchside_ads.cli import cli

    result = CliRunner().invoke(cli, ["registry", "list", "predictors"])
    assert result.exit_code == 0 and "demo" in result.stdout


# ---------------------------------------------------------------- ultralytics 预测器
def fake_ultralytics(monkeypatch, names):
    """假的 ultralytics：YOLO(...).predict 每张图返回一个 helmet 框；记下收到的参数。"""
    calls = {}

    class Boxes:
        xyxy = types.SimpleNamespace(tolist=lambda: [[1.0, 2.0, 11.0, 12.0]])
        conf = types.SimpleNamespace(tolist=lambda: [0.9])
        cls = types.SimpleNamespace(tolist=lambda: [0.0])

    class YOLO:
        def __init__(self, path):
            calls["weights"] = path
            self.names = names

        def predict(self, sources, **args):
            calls.setdefault("batches", []).append(len(sources))
            calls["args"], calls["sources"] = args, sources
            return [types.SimpleNamespace(boxes=Boxes()) for _ in sources]

    package = types.ModuleType("ultralytics")
    package.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None)
    package.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", package)
    return calls


def test_ultralytics_maps_results_to_detections(make_model, monkeypatch, tmp_path):
    """框架的结果换成统一的预测：编号换成类别名；分批预测；输入尺寸默认取模型训练时的。"""
    calls = fake_ultralytics(monkeypatch, {0: "helmet", 1: "head"})
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    images = [tmp_path / f"{i}.jpg" for i in range(5)]
    found = load_predictor(entry, "ultralytics", batch=2).predict(images)
    assert (
        calls["batches"] == [2, 2, 1]
        and calls["args"]["imgsz"] == 640
        and calls["weights"] == str(entry.weights)
    )
    assert found[0][0].to_dict() == {"cls": "helmet", "score": 0.9, "box": [1.0, 2.0, 11.0, 12.0]}


def test_ultralytics_refuses_weights_with_other_classes(make_model, monkeypatch, tmp_path):
    """权重里的类别表与模型说明不一致（顺序也算）：报错，不输出错位的类别。"""
    fake_ultralytics(monkeypatch, {0: "head", 1: "helmet"})
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    with pytest.raises(ClassMismatchError):
        load_predictor(entry, "ultralytics").predict([tmp_path / "a.jpg"])


# ---------------------------------------------------------------- 内存里的图像（D8）
def test_predictors_accept_images_in_memory(make_model, monkeypatch, tmp_path):
    """内存里的 Pillow 图像：Ultralytics 收到的就是图像对象；demo 没有标注可读，只给出误报和杂框，结果确定。"""
    calls = fake_ultralytics(monkeypatch, {0: "helmet", 1: "head"})
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    frame = Image.new("RGB", (64, 48), "gray")
    load_predictor(entry, "ultralytics").predict([frame, tmp_path / "a.jpg"])
    assert calls["sources"] == [frame, str(tmp_path / "a.jpg")]
    demo = load_predictor(entry, "demo", conf=0.001)
    first, second = demo.predict([frame]), demo.predict([frame.copy()])
    assert first == second and all(d.score < 0.75 for d in first[0])


@pytest.mark.parametrize("index", [-1, 2, 0.5, None, True, "0", float("nan"), float("inf")])
@pytest.mark.parametrize("kind", ["detect", "obb", "segment"])
def test_ultralytics_does_not_coerce_invalid_output_class(index, kind, tmp_path):
    from pitchside_ads.models.predictors.yolo import UltralyticsPredictor

    stub = types.SimpleNamespace
    entry = stub(weights=tmp_path / "stub.pt", card=stub(classes=["a", "b"], imgsz=64))
    predictor = UltralyticsPredictor(entry)

    class Boxes:
        def __len__(self):
            return 1

    boxes = Boxes()
    boxes.xyxy = stub(tolist=lambda: [[0, 0, 2, 2]])
    boxes.xyxyxyxy = stub(reshape=lambda *_: stub(tolist=lambda: [[0, 0, 2, 0, 2, 2, 0, 2]]))
    boxes.conf = stub(tolist=lambda: [0.9], device="cpu")
    boxes.cls = stub(tolist=lambda: [index])
    masks = stub(shape=(1, 2, 2), cpu=lambda: stub(numpy=lambda: stub(data=[object()])))
    result = stub(boxes=boxes, obb=boxes if kind == "obb" else None, masks=masks, orig_shape=(2, 2))
    predictor._yolo = stub(task=kind, predict=lambda *args, **kwargs: [result])
    path = tmp_path / "fake.jpg"
    with pytest.raises(ClassMismatchError, match="类别编号"):
        if kind == "detect":
            predictor.predict([path])
        elif kind == "obb":
            predictor.predict_quads(path)
        else:
            predictor.predict_masks(path)
    assert predictor._class_name(0.0) == "a" and predictor._class_name(1) == "b"


def test_class_mismatch_is_not_cached_on_repeat(make_model, monkeypatch, tmp_path):
    fake_ultralytics(monkeypatch, {1: "helmet", 2: "head"})
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    runner = load_predictor(entry, "ultralytics")
    for _ in range(2):
        with pytest.raises(ClassMismatchError):
            runner.predict([tmp_path / "bad.jpg"])
