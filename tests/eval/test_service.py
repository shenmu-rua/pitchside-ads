"""评估流程：评估是一次运行；预测边算边写；指标写进 metrics.json；可比较指纹由数据、样本、参数决定。"""

import pytest

from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.run import start_run
from pitchside_ads.eval.gate import check_gate
from pitchside_ads.eval.service import EvalParams, comparable_fingerprint, run_eval
from pitchside_ads.models.predictors.demo import DemoPredictor


def evaluate_once(ref, params=None, **gate):
    target = check_gate(ref, **gate)
    with start_run("eval", dataset="helmet") as run:
        metrics = run_eval(target, params or EvalParams(), run=run)
    return run, metrics


def test_evaluation_is_a_run_with_predictions_and_metrics(trained_model, dataset_version):
    """评估运行：输入写明模型、数据集版本和可比较指纹；每张图一行预测；metrics.json 有全部指标。"""
    run, metrics = evaluate_once(trained_model.card.ref)
    inputs = read_json(run.dir / "run.json")["inputs"]
    assert (
        inputs["model"] == trained_model.card.ref
        and inputs["dataset"] == f"helmet@{dataset_version.version}"
    )
    rows = read_jsonl(run.dir / "predictions.jsonl")
    assert [r["image"] for r in rows] == dataset_version.split().ids("test")
    saved = read_json(run.dir / "metrics.json")
    assert saved == metrics and saved["comparable"] == inputs["comparable"]
    assert set(saved) >= {
        "mAP50",
        "mAP50-95",
        "per_class",
        "by_size",
        "confusion",
        "params",
        "overlap",
    }
    assert (
        saved["params"] == {"conf": 0.001, "iou": 0.7, "imgsz": 640, "max_det": 300}
        and saved["predictor"] == "demo"
    )


def test_predictions_written_so_far_survive_a_crash(trained_model, monkeypatch):
    """评估中途出错：已经算完的那一批预测留在 predictions.jsonl 里。"""
    real = DemoPredictor.predict
    calls = []

    def breaks_on_second_batch(self, images):
        calls.append(len(images))
        if len(calls) == 2:
            raise RuntimeError("显卡掉线了")
        return real(self, images)

    monkeypatch.setattr(DemoPredictor, "predict", breaks_on_second_batch)
    target = check_gate(trained_model.card.ref, part="train")
    with pytest.raises(RuntimeError), start_run("eval", dataset="helmet") as run:
        run_eval(target, EvalParams(batch=3), run=run)
    assert len(read_jsonl(run.dir / "predictions.jsonl")) == 3
    assert not (run.dir / "metrics.json").exists()


def test_comparable_fingerprint_follows_data_samples_and_params(trained_model):
    """可比较指纹：换一份数据、换评估参数，指纹都变；批大小不影响结果，指纹不变。"""
    test = check_gate(trained_model.card.ref)
    val = check_gate(trained_model.card.ref, part="val")
    base = comparable_fingerprint(test, EvalParams())
    assert comparable_fingerprint(test, EvalParams(batch=4)) == base
    assert (
        comparable_fingerprint(test, EvalParams(imgsz=640)) == base
    )  # 0 表示用模型的尺寸，也就是 640
    assert comparable_fingerprint(val, EvalParams()) != base
    assert comparable_fingerprint(test, EvalParams(conf=0.25)) != base
