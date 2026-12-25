"""模型列表：只读模型说明、不加载权重；没有阈值的模型不能选；后端能不能用、为什么。"""

from odp_desktop.catalog import model_options
from odplatform.models import predictor


def test_models_are_listed_without_loading_weights(make_model, monkeypatch):
    """列出模型时不准备预测器：权重一个都不加载。"""
    monkeypatch.setattr(
        predictor,
        "load_predictor",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("加载了权重")),
    )
    make_model("20261214-100000-aaaa")
    make_model("20261214-110000-bbbb", aliases=())
    options = model_options()
    assert [o.ref for o in options] == [
        "helmet/train/20261214-110000-bbbb",
        "helmet/train/20261214-100000-aaaa",
    ]
    assert options[1].label == "helmet-prod" and options[1].selectable
    assert options[0].label == "helmet-demo-n-20261214-1100"


def test_model_without_thresholds_cannot_be_chosen(make_model):
    """少了 head 的阈值：能看到，不能选，并写明办法。"""
    make_model(thresholds={"helmet": 0.5})
    [option] = model_options()
    assert (
        not option.selectable and "head" in option.reason and "--apply-thresholds" in option.reason
    )
    assert option.label.endswith("（不能用）")


def test_backends_follow_the_card_and_exports(make_model):
    """后端：模型说明里的预测器；导出过 ONNX 再加 onnx。依赖没装时不能用，并说明怎么装。"""
    import importlib.util

    record = {"format": "onnx", "file": "exports/m.onnx", "md5": "x", "params": {"imgsz": 64}}
    make_model(exports=[record])
    [option] = model_options()
    backends = {b.name: b for b in option.backends}
    assert list(backends) == ["demo", "onnx"] and backends["demo"].available
    if importlib.util.find_spec("onnxruntime") is None:
        assert not backends["onnx"].available and "--extra onnx" in backends["onnx"].reason


def test_display_names_come_from_the_dataset_config(make_model, workspace):
    """类别的显示名来自数据集配置；配置不在时为空表（界面上用类别名）。"""
    make_model()
    assert model_options()[0].names == {}
    config = workspace / "configs" / "datasets" / "helmet.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "name: helmet\nsource: {format: voc, dir: helmet}\nclasses: [helmet, head]\n"
        "display_names: {helmet: 已戴安全帽, head: 未戴安全帽}\n",
        encoding="utf-8",
    )
    assert model_options()[0].names == {"helmet": "已戴安全帽", "head": "未戴安全帽"}
