"""onnx 导出器：在权重的副本上导出，原来的权重不动；文件名带架构和输入尺寸；记下工具版本。"""

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.cli import cli
from pitchside_ads.models.card import write_card
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.exporter import run_export


@pytest.fixture
def fake_export_libs(monkeypatch):
    """假的 ultralytics、onnx、onnxslim：YOLO(权重).export 在权重旁边写一个 .onnx，记下收到的参数。"""
    calls = {}

    class YOLO:
        def __init__(self, path):
            self.path = Path(path)

        def export(self, **args):
            calls["args"], calls["weights"] = args, self.path
            target = self.path.with_suffix(".onnx")
            target.write_bytes(b"onnx graph")
            return str(target)

    for name, attrs in (
        ("ultralytics", {"YOLO": YOLO, "__version__": "8.4.0"}),
        ("onnx", {"__version__": "1.17.0"}),
        ("onnxslim", {}),
    ):
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def yolo_model(make_model):
    """一个“用 Ultralytics 训练的”模型，输入尺寸 320。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    entry.card.predictor, entry.card.arch, entry.card.imgsz = "ultralytics", "yolo11n", 320
    write_card(entry.dir, entry.card)
    return find_model(entry.card.ref)


def test_onnx_export_works_on_a_copy(make_model, fake_export_libs):
    """在权重的副本上导出：原来的权重目录不多一个文件；输入尺寸默认取模型的；文件名带架构和尺寸。"""
    entry = yolo_model(make_model)
    before = sorted(p.name for p in entry.weights.parent.iterdir())
    record = run_export(entry, "onnx")
    assert record["file"] == "exports/yolo11n-320.onnx"
    assert fake_export_libs["args"] == {
        "format": "onnx",
        "verbose": False,
        "imgsz": 320,
        "opset": 17,
        "dynamic": False,
        "simplify": True,
    }
    assert (
        fake_export_libs["weights"] != entry.weights
        and sorted(p.name for p in entry.weights.parent.iterdir()) == before
    )
    assert record["tools"] == {"ultralytics": "8.4.0", "onnx": "1.17.0"}


def test_registry_lists_exporters(workspace):
    """pitchside registry list exporters：列出导出器和它们的依赖装没装。"""
    result = CliRunner().invoke(cli, ["registry", "list", "exporters"])
    assert result.exit_code == 0 and "onnx" in result.stdout


def test_model_export_command_and_show(make_model, fake_export_libs):
    """pitchside model export：只把导出器认识的参数交给它；pitchside model show 列出导出记录，并核对文件。"""
    entry = yolo_model(make_model)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "model",
            "export",
            entry.card.ref,
            "--format",
            "onnx",
            "--opset",
            "12",
            "--check-images",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        "导出完成：runs/helmet/train/20261214-100000-aaaa/exports/yolo11n-320.onnx" in result.stdout
    )
    assert fake_export_libs["args"]["opset"] == 12 and "dynamic" in fake_export_libs["args"]
    shown = runner.invoke(cli, ["model", "show", entry.card.ref]).stdout
    assert (
        "导出：onnx exports/yolo11n-320.onnx（imgsz=320，opset=12" in shown and "md5 一致" in shown
    )
