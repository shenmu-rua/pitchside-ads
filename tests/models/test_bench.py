"""比较后端速度：用 D0 的 benchmark；一个后端用不了，记下原因，其余照测。"""

import time

import pytest

from pitchside_ads.models.bench import bench_backends
from pitchside_ads.models.catalog import find_model
from pitchside_ads.models.predictor import PREDICTORS


@pytest.fixture
def slow_backend(monkeypatch):
    """临时登记一个每张图要 10 毫秒的后端 slow。"""
    monkeypatch.setattr(PREDICTORS, "_entries", dict(PREDICTORS._entries))

    @PREDICTORS.register("slow", description="演示用")
    class Slow:
        def __init__(self, model, *, conf: float = 0.25):
            pass

        def predict(self, images):
            time.sleep(0.01)
            return [[] for _ in images]


def test_bench_measures_each_backend_and_reports_unavailable_ones(
    make_model, slow_backend, tmp_path
):
    """slow 每张约 10 毫秒；没导出过 ONNX 的模型，onnx 后端记下原因，不影响其余后端。"""
    entry = find_model(make_model("20261214-100000-aaaa").ref)
    results = bench_backends(entry, ["slow", "onnx"], [tmp_path / "a.jpg"], repeat=5, warmup=1)
    assert results["slow"]["repeat"] == 5 and 0.009 < results["slow"]["median_s"] < 0.05
    assert results["slow"]["fps"] == pytest.approx(1 / results["slow"]["mean_s"], rel=0.01)
    assert "还没有导出成 onnx" in results["onnx"]["error"] or "没有安装" in results["onnx"]["error"]
