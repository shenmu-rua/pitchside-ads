"""训练模块测试的夹具：写配方、假的 ultralytics 与 mlflow。数据集版本的夹具在上层的 tests/conftest.py（D6 起评估也用它）。"""

import importlib.machinery
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def write_recipe(workspace):
    """在临时工作区写一份训练配方，返回它的路径。用法：write_recipe("helmet-demo", "dataset: helmet\n...")。"""

    def write(name: str, text: str):
        path = workspace / "configs" / "train" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return write


@pytest.fixture
def fake_ultralytics(monkeypatch):
    """一个假的 ultralytics 包：没装 Ultralytics 也能测训练器怎样调用它。

    DEFAULT_CFG_DICT 只有几项；get_cfg 检查 epochs 的类型；YOLO.train 按轮调用回调（训练结束后还会多触发一次，
    和真的一样），在 project/name 下写出权重。返回一个记录：calls["train"] 是 train 收到的参数。
    """
    calls = {}
    defaults = {
        "task": "detect",
        "mode": "train",
        "model": None,
        "data": None,
        "epochs": 100,
        "imgsz": 640,
        "batch": 16,
        "device": None,
        "project": None,
        "name": None,
        "exist_ok": False,
        "lr0": 0.01,
    }

    def get_cfg(cfg=None, overrides=None):
        if not isinstance((overrides or {}).get("epochs", 1), int):
            raise TypeError(f"'epochs={overrides['epochs']}' is of invalid type")

    class YOLO:
        def __init__(self, path):
            calls["weights"] = path
            self.callbacks = []

        def add_callback(self, event, fn):
            self.callbacks.append(fn)

        def train(self, **args):
            calls["train"] = args
            save = Path(args["project"]) / args["name"]
            epochs = args["epochs"]
            for e in [*range(epochs), epochs]:  # 最后一次是训练结束后的最终验证
                trainer = types.SimpleNamespace(
                    args=types.SimpleNamespace(batch=calls.get("effective_batch", args["batch"])),
                    epoch=e,
                    epochs=epochs,
                    tloss=None,
                    lr={"lr/pg0": 0.01},
                    epoch_time=0.5,
                    label_loss_items=lambda loss, prefix: {
                        f"{prefix}/box_loss": 1.0,
                        f"{prefix}/cls_loss": 2.0,
                        f"{prefix}/dfl_loss": 1.1,
                    },
                    metrics={
                        "metrics/precision(B)": 0.5,
                        "metrics/recall(B)": 0.4,
                        "metrics/mAP50(B)": 0.3 + e / 10,
                        "metrics/mAP50-95(B)": 0.2,
                    },
                )
                for fn in self.callbacks:
                    fn(trainer)
            (save / "weights").mkdir(parents=True, exist_ok=True)
            (save / "weights" / "best.pt").write_bytes(b"fake")
            self.trainer = types.SimpleNamespace(best=str(save / "weights" / "best.pt"))
            return types.SimpleNamespace(
                results_dict={"metrics/mAP50(B)": 0.6, "metrics/mAP50-95(B)": 0.3}
            )

    package = types.ModuleType("ultralytics")
    package.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None)
    package.YOLO = YOLO
    cfg = types.ModuleType("ultralytics.cfg")
    cfg.DEFAULT_CFG_DICT, cfg.get_cfg = defaults, get_cfg
    utils = types.ModuleType("ultralytics.utils")
    utils.SETTINGS = {"mlflow": True}  # 训练器会在训练期间按配方开关它（D5 第 7 步）
    calls["settings"] = utils.SETTINGS
    monkeypatch.setitem(sys.modules, "ultralytics", package)
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", cfg)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", utils)
    return calls


@pytest.fixture
def fake_mlflow(monkeypatch):
    """一个假的 mlflow 包：记下每一次调用。broken["at"] 设成某个函数名，调用它时就抛异常。"""
    calls, broken = [], {"at": None}

    def record(name):
        def fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            if broken["at"] == name:
                raise RuntimeError("MLflow 数据库坏了")
            if name == "start_run":
                return types.SimpleNamespace(info=types.SimpleNamespace(run_id="4c2e9a1f"))
            return None

        return fn

    package = types.ModuleType("mlflow")
    package.__spec__ = importlib.machinery.ModuleSpec("mlflow", None)
    for name in (
        "set_tracking_uri",
        "get_experiment_by_name",
        "create_experiment",
        "set_experiment",
        "start_run",
        "log_params",
        "log_metrics",
        "log_artifact",
        "end_run",
    ):
        setattr(package, name, record(name))
    monkeypatch.setitem(sys.modules, "mlflow", package)
    return types.SimpleNamespace(calls=calls, broken=broken, names=lambda: [c[0] for c in calls])
