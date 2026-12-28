"""tensorrt：没有显卡时说清楚；编译时记下显卡和 TensorRT 版本。torch、tensorrt、ultralytics 都用假的。"""

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest

from pitchside_ads.models.card import write_card
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.exporter import ExportError, run_export
from pitchside_ads.models.gpu import GpuUnavailableError, mismatch
from pitchside_ads.models.predictor import load_predictor
from pitchside_ads.models.predictors.tensorrt import EngineMismatchError


@pytest.fixture
def fake_gpu(monkeypatch):
    """假的 torch、tensorrt、ultralytics。state["gpu"] 为 None 表示没有显卡；YOLO.export 在权重旁边写一个 .engine。
    要模拟升级了 TensorRT，直接改 sys.modules["tensorrt"].__version__。"""
    state = {"gpu": "NVIDIA GeForce RTX 4060", "tensorrt": "10.3.0"}

    class YOLO:
        def __init__(self, path):
            self.path = Path(path)
            self.names = {0: "helmet", 1: "head"}

        def predict(self, sources, **args):
            state["predict"] = (str(self.path), args)
            boxes = types.SimpleNamespace(
                xyxy=types.SimpleNamespace(tolist=lambda: [[1.0, 2.0, 11.0, 12.0]]),
                conf=types.SimpleNamespace(tolist=lambda: [0.9]),
                cls=types.SimpleNamespace(tolist=lambda: [0.0]),
            )
            return [types.SimpleNamespace(boxes=boxes) for _ in sources]

        def export(self, **args):
            state["args"] = args
            target = self.path.with_suffix(".engine")
            target.write_bytes(b"engine")
            return str(target)

    cuda = types.SimpleNamespace(
        is_available=lambda: state["gpu"] is not None, get_device_name=lambda i: state["gpu"]
    )
    modules = {
        "torch": {"cuda": cuda, "version": types.SimpleNamespace(cuda="12.4")},
        "tensorrt": {"__version__": state["tensorrt"]},
        "ultralytics": {"YOLO": YOLO, "__version__": "8.4.0"},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return state


def yolo_model(make_model):
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    entry.card.predictor, entry.card.arch, entry.card.imgsz = "ultralytics", "yolo11n", 320
    write_card(entry.dir, entry.card)
    return find_model(entry.card.ref)


def test_engine_records_the_gpu_and_tensorrt_version(make_model, fake_gpu):
    """编译引擎：默认半精度；文件名写明精度；导出记录里有显卡型号和 TensorRT 版本。"""
    record = run_export(yolo_model(make_model), "tensorrt")
    assert record["file"] == "exports/yolo11n-320-fp16.engine"
    assert record["device"] == {
        "gpu": "NVIDIA GeForce RTX 4060",
        "tensorrt": "10.3.0",
        "cuda": "12.4",
    }
    assert fake_gpu["args"]["format"] == "engine" and fake_gpu["args"]["half"] is True


def test_without_a_gpu_the_export_stops_early(make_model, fake_gpu):
    """没有显卡：在编译之前就停下，并提示改用 onnx；exports/ 下什么都不留。"""
    fake_gpu["gpu"] = None
    entry = yolo_model(make_model)
    with pytest.raises(GpuUnavailableError) as info:
        run_export(entry, "tensorrt")
    assert "onnx" in info.value.hint and list((entry.dir / "exports").iterdir()) == []


def test_cpu_build_of_pytorch_is_named(make_model, fake_gpu):
    """有显卡，但装的是 CPU 版 PyTorch：说清是 PyTorch 的问题，不说“没有显卡”。"""
    fake_gpu["gpu"] = None
    sys.modules["torch"].version.cuda = None
    sys.modules["torch"].__version__ = "2.15.0+cpu"
    with pytest.raises(GpuUnavailableError) as info:
        run_export(yolo_model(make_model), "tensorrt")
    assert "CPU 版 PyTorch（2.15.0+cpu）" in info.value.message and "CUDA" in info.value.hint


def test_fp16_without_modelopt_stops_before_compiling(make_model, fake_gpu, monkeypatch):
    """TensorRT 11 编译半精度要用 ModelOpt：没有就在编译之前停下，说清怎么装；不用半精度时不需要它。"""
    sys.modules["tensorrt"].__version__ = "11.5.0.63"
    monkeypatch.setitem(sys.modules, "modelopt", None)  # 导入它会报 ImportError，和没装一样
    entry = yolo_model(make_model)
    with pytest.raises(ExportError, match="ModelOpt") as info:
        run_export(entry, "tensorrt")
    assert "nvidia-modelopt" in info.value.hint and "--no-sync" in info.value.hint
    assert "args" not in fake_gpu  # 还没有开始编译
    assert run_export(entry, "tensorrt", half=False)["file"] == "exports/yolo11n-320-fp32.engine"
    for name in ("modelopt", "modelopt.onnx", "modelopt.onnx.autocast"):  # 装好之后
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert run_export(entry, "tensorrt")["file"] == "exports/yolo11n-320-fp16.engine"


def test_mismatch_lists_what_changed():
    """环境比较：只看显卡型号和 TensorRT 版本。"""
    recorded = {"gpu": "RTX 4060", "tensorrt": "10.3.0", "cuda": "12.4"}
    assert mismatch(recorded, {**recorded, "cuda": "12.6"}) == []
    assert mismatch(recorded, {**recorded, "gpu": "RTX 3060"}) == [
        "gpu：编译时是 RTX 4060，当前是 RTX 3060"
    ]


# ---------------------------------------------------------------- tensorrt 预测器
def test_engine_runs_where_it_was_compiled(make_model, fake_gpu, tmp_path):
    """同一块显卡、同一个 TensorRT 版本：用引擎文件预测，输入尺寸是编译时的。"""
    entry = yolo_model(make_model)
    record = run_export(entry, "tensorrt")
    [found] = load_predictor(find_model(entry.card.ref), "tensorrt").predict([tmp_path / "a.jpg"])
    path, args = fake_gpu["predict"]
    assert (
        path == str(entry.dir / record["file"]) and args["imgsz"] == 320 and args["device"] == "0"
    )
    assert found[0].cls == "helmet"


def test_engine_on_another_gpu_asks_to_recompile(make_model, fake_gpu, tmp_path):
    """换了一块显卡：加载之前就报错，说清楚哪里变了，并提示重新编译。"""
    entry = yolo_model(make_model)
    run_export(entry, "tensorrt")
    fake_gpu["gpu"] = "NVIDIA GeForce RTX 3060"
    with pytest.raises(EngineMismatchError) as info:
        load_predictor(find_model(entry.card.ref), "tensorrt").predict([tmp_path / "a.jpg"])
    assert (
        "gpu：编译时是 NVIDIA GeForce RTX 4060，当前是 NVIDIA GeForce RTX 3060"
        in info.value.message
    )
    assert "--format tensorrt" in info.value.hint
