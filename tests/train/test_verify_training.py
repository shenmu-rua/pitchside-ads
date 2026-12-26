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
