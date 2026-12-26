"""完整实验清单的选择约束。纯合成替身，不执行真实实验或测试推理。"""

import importlib
from pathlib import Path

import pytest

from odplatform.common.errors import ConfigError
from odplatform.common.fileio import write_json
from odplatform.eval.football_selection import SEEDS


@pytest.fixture
def selector(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("select_football")


def manifest(selector, task="board"):
    return {
        "task": task,
        "groups": {
            group: [f"{group}/{seed}" for seed in reversed(SEEDS)]
            for group in selector.DATA[task][2]
        },
    }


def _fake(task, group, ref, trusted):
    seed = int(ref.split("/")[-1])
    return {
        "seed": seed,
        "group": group,
        "model": f"model/{ref}",
        "mlflow_run": f"tracking/{ref}",
        "mask_ratio": 2 if group in ("ratio2", "boundary") else 4,
        "primary": 0.75 if group in ("ratio2", "rotation") else 0.6,
        "secondary": 0.63,
        "threshold": 0.2,
        "dataset_fp": "a",
        "split_fp": "b",
        "lock": "c",
    }


@pytest.mark.parametrize("task,chosen", [("board", "ratio2"), ("logo", "rotation")])
def test_choice_is_canonical_and_uses_verified_seeds(selector, monkeypatch, task, chosen):
    monkeypatch.setattr(selector, "_read_candidate", _fake)
    sample = manifest(selector, task)
    result = selector.choose(sample)
    assert result["selected"]["group"] == chosen and result["selected"]["seed"] == 42
    assert result["dataset"] == selector.DATA[task][0]
    assert result["checkpoints_read"] is False
    for runs in sample["groups"].values():
        runs.reverse()
    assert selector.choose(sample) == result


@pytest.mark.parametrize("case", ["field", "task", "missing", "extra", "duplicate", "short", "bad"])
def test_reject_malformed_manifest_before_io(selector, case):
    sample = manifest(selector)
    groups = sample["groups"]
    if case == "field":
        sample["winner"] = "union"
    elif case == "task":
        sample["task"] = []
    elif case == "missing":
        del groups["ratio2"]
    elif case == "extra":
        groups["cherry_picked"] = []
    elif case == "duplicate":
        groups["boundary"] = groups["ratio2"]
    elif case == "bad":
        groups["ratio4"][0] = 0
    else:
        groups["ratio4"].pop()
    with pytest.raises(ConfigError):
        selector.choose(sample)


@pytest.mark.parametrize(
    "drift", ["model", "mlflow_run", "lock", "dataset_fp", "split_fp", "mask_ratio"]
)
def test_reject_unpaired_or_recycled_experiments(selector, monkeypatch, drift):
    def bad(task, group, ref, trusted):
        result = _fake(task, group, ref, trusted)
        if drift in ("model", "mlflow_run"):
            result[drift] = "repeated"
        elif group == "boundary":
            result[drift] = 4 if drift == "mask_ratio" else "changed"
        return result

    monkeypatch.setattr(selector, "_read_candidate", bad)
    with pytest.raises(ConfigError):
        selector.choose(manifest(selector))


def test_decline_test_run_before_loading_prediction_or_weights(workspace, selector, monkeypatch):
    ref = "football-board-sn/mask-eval/20261226-214656-bbbb"
    folder = selector._folder(ref, "football-board-sn", "mask-eval")
    write_json(folder / "run.json", {"summary": {"part": "test"}, "status": "succeeded"})
    monkeypatch.setattr(selector, "verify_evaluation", lambda _: pytest.fail("不应加载测试归档"))
    with pytest.raises(ConfigError, match="验证运行"):
        selector._read_candidate("board", "union", ref, False)
    for other in (
        "../x",
        ref.replace("mask-eval", "train"),
        ref.replace("football-board-sn", "other"),
    ):
        with pytest.raises(ConfigError, match="完整引用"):
            selector._read_candidate("board", "union", other, False)
