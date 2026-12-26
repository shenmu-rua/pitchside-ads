"""真实训练核验必须拒绝模拟、缺失、重复和错位的指标。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

from odplatform.common.fileio import append_csv_row
from odplatform.train.metrics import append_epoch
from odplatform.train.trainers.yolo import METRIC_KEYS

audit = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "verify_training.py"))


def test_rejects_wrong_stage_and_unsafe_reference(workspace):
    for ref in ("football-board-sn/data/20261226-093010-abcd", "abc", "a/train/../b"):
        with pytest.raises(ValueError, match=r"引用|训练运行"):
            audit["verify"](ref)


@pytest.mark.parametrize(
    ("history", "error"),
    [
        ([(1, 0.1234567), (2, 0.8)], None),
        ([(1, 0.1234567)], "记录轮数"),
        ([(1, 0.1234567), (1, 0.1234567)], "重复"),
        ([(1, 0.1234567), (3, 0.8)], "越界"),
        ([(1, 0.1234567), (2, 0.79)], "不一致"),
    ],
)
def test_epochs_compare_raw_platform_and_tracking(tmp_path, history, error):
    for epoch, value in enumerate([0.1234567, 0.8], 1):
        append_epoch(
            tmp_path / "metrics.csv", {"epoch": epoch, **dict.fromkeys(METRIC_KEYS, value)}
        )
        append_csv_row(
            tmp_path / "framework" / "results.csv",
            {"epoch": epoch, **dict.fromkeys(METRIC_KEYS.values(), f"{value:.5g}")},
        )

    def get_history(run, key):
        assert run == "record"
        assert key in {name.replace("-", "_") for name in METRIC_KEYS}
        return [SimpleNamespace(step=i, value=v) for i, v in history]

    client = SimpleNamespace(get_metric_history=get_history)
    card = SimpleNamespace(
        task="segment", metrics=dict.fromkeys(METRIC_KEYS, 0.8), mlflow_run="record"
    )
    args = (tmp_path, client, card, {"epochs": 2})
    if error:
        with pytest.raises(ValueError, match=error):
            audit["_check_epochs"](*args)
    else:
        assert audit["_check_epochs"](*args) == 2


@pytest.mark.parametrize(
    ("key", "value"),
    [("batch", 2), ("seed", 137), ("amp", True), ("mask_ratio", 2), ("overlap_mask", 1)],
)
def test_refuse_changed_runtime_settings(key, value):
    expected = {
        "epochs": 80,
        "batch": 4,
        "amp": "bf16",
        "seed": 42,
        "imgsz": 960,
        "workers": 0,
        "cache": False,
        "deterministic": True,
        "overlap_mask": True,
        "mask_ratio": 4,
    }
    check = audit["_check_runtime"]
    assert check(expected, expected, "segment") == expected
    assert "mask_ratio" not in check(expected, expected, "obb")
    with pytest.raises(ValueError, match=key):
        check(expected, {**expected, key: value}, "segment")


def test_boundary_hook_evidence_must_match_recipe(tmp_path):
    from odplatform.common.fileio import write_json

    check = audit["_check_boundary"]
    params = {"model": "yolo11s-seg.pt"}
    config = {"trainer": {"params": params}}
    args = {"task": "segment", "mask_ratio": 2}
    assert check(tmp_path, config, {}, args) is None
    spec = {"edge_gain": 1.0, "gap_gain": 1.0, "radius_px": 4, "span_px": 32}
    params.update(spec)
    info = {"board_boundary_sha256": "b" * 64}
    report = {
        "spec": spec,
        "mask_ratio": 2,
        "grid": [2, 16],
        "active_batches": 117,
        "ultralytics": "8.4",
    }
    path = tmp_path / "framework" / "boundary.json"
    write_json(path, report)
    assert check(tmp_path, config, info, args)["active_batches"] == 117
    for changed in ({"active_batches": 0}, {"grid": [1, 8]}, {"spec": {}}):
        write_json(path, {**report, **changed})
        with pytest.raises(ValueError, match="边界加权"):
            check(tmp_path, config, info, args)
