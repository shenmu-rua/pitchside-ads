"""onnx 预测器：前处理 → 运行 → 后处理；加载前核对文件 md5、类别表和输入尺寸。onnxruntime 用假的。"""

import importlib.machinery
import sys
import types

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.models.catalog import add_export, find_model
from pitchside_ads.models.predictor import load_predictor
from pitchside_ads.models.predictors.onnx import ExportCheckError


@pytest.fixture
def fake_onnxruntime(monkeypatch):
    """假的 onnxruntime：InferenceSession 不管输入是什么，都输出一个 helmet 框（画布上中心 (16, 16)、宽高 8）。"""
    calls = {"names": "{0: 'helmet', 1: 'head'}"}

    class Session:
        def __init__(self, path, providers):
            calls["path"], calls["providers"] = path, providers

        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def get_modelmeta(self):
            return types.SimpleNamespace(custom_metadata_map={"names": calls["names"]})

        def run(self, outputs, feeds):
            calls["shape"] = feeds["images"].shape
            column = np.array([16, 16, 8, 8, 0.9, 0.05], dtype=np.float32)
            return [column.reshape(1, 6, 1)]

    module = types.ModuleType("onnxruntime")
    module.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", None)
    module.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return calls


def exported_model(make_model, imgsz=32):
    """一个有 ONNX 导出记录的模型。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    path = entry.dir / "exports" / f"demo-{imgsz}.onnx"
    path.parent.mkdir()
    path.write_bytes(b"onnx graph")
    add_export(
        entry,
        {
            "format": "onnx",
            "file": f"exports/{path.name}",
            "md5": hash_file(path, "md5"),
            "params": {"imgsz": imgsz},
        },
    )
    return find_model(entry.card.ref)


def test_onnx_predictor_runs_the_graph_and_restores_boxes(make_model, fake_onnxruntime, tmp_path):
    """64×48 的图缩进 32×32（比例 0.5，上方填 4 行）：画布上的 (12, 12, 20, 20) 还原成原图的 (24, 16, 40, 32)。"""
    entry = exported_model(make_model)
    image = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48), "gray").save(image)
    [found] = load_predictor(entry, "onnx").predict([image])
    assert fake_onnxruntime["shape"] == (1, 3, 32, 32) and fake_onnxruntime["providers"] == [
        "CPUExecutionProvider"
    ]
    assert [(d.cls, d.score, d.box) for d in found] == [("helmet", 0.9, (24.0, 16.0, 40.0, 32.0))]


def test_onnx_predictor_checks_before_running(make_model, fake_onnxruntime, tmp_path):
    """文件被替换、输入尺寸和导出时不同、类别表对不上：都在运行之前报错。"""
    entry = exported_model(make_model)
    with pytest.raises(ExportCheckError, match="输入尺寸"):
        load_predictor(entry, "onnx", imgsz=640)
    fake_onnxruntime["names"] = "{0: 'head', 1: 'helmet'}"
    with pytest.raises(ExportCheckError, match="类别表"):
        load_predictor(entry, "onnx").predict([tmp_path / "a.jpg"])
    (entry.dir / "exports" / "demo-32.onnx").write_bytes(b"other")
    with pytest.raises(ExportCheckError, match="被替换过"):
        load_predictor(entry, "onnx")


def test_onnx_predictor_accepts_an_image_in_memory(make_model, fake_onnxruntime):
    """内存里的图像（比如视频的一帧）：前处理不用读文件，结果和读文件一样。"""
    entry = exported_model(make_model)
    [found] = load_predictor(entry, "onnx").predict([Image.new("RGB", (64, 48), "gray")])
    assert [(d.cls, d.box) for d in found] == [("helmet", (24.0, 16.0, 40.0, 32.0))]
