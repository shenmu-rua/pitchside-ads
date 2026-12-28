"""验证分数带、同分组预算和独立复核清单。只用合成预测与选模元数据。"""

import importlib
from pathlib import Path

import pytest
from click.testing import CliRunner

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json
from pitchside_ads.common.fingerprint import fingerprint_of

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("review_logo_recall")


def frame(game, truth, *scores):
    return {
        "image": f"val/{game}/{game}_000001_01.png",
        "ground_truth": [{} for _ in range(truth)],
        "detections": [
            {"score": abs(s), "match50": "tp" if s > 0 else "fp", "quad": [1, 2, 3, 2, 3, 4, 1, 4]}
            for s in scores
        ],
    }


def test_equal_scores_never_split_across_games_and_budget(script):
    rows = [frame(10, 2, 0.9, 0.8), frame(20, 1, 0.95, -0.8)]
    report, queue = script.plan(rows, 0.9, min_precision=0.7, budget=1)
    assert queue == [] and report["base"] == report["combined"]
    report, queue = script.plan(rows, 0.9, min_precision=0.7, budget=2)
    assert len(queue) == report["added"] == 2
    assert report["by_game"]["10"]["combined"]["fn"] == 0
    assert report["by_game"]["20"]["combined"]["fp"] == 1
    assert report["combined"]["precision"] == 0.75
    assert all(set(item) == {"image", "quad", "score", "status"} for item in queue)
    assert {item["status"] for item in queue} == {"review_only"}


def test_precision_can_recover_and_trailing_false_positive_is_not_selected(script):
    rows = [frame(1, 3, 0.95, -0.85, 0.8, 0.75, -0.7)]
    result, queue = script.plan(rows, 0.9, min_precision=0.7, budget=5)
    assert result["combined"]["recall"] == 1.0
    assert [r["score"] for r in queue] == [0.85, 0.8, 0.75]


@pytest.mark.parametrize(
    "scores,budget", [((0.9, 0.7), 0), ((0.9, -0.8), 1), ((0.9, -0.9, 0.7), 1), ((), 2)]
)
def test_no_improvement_or_ineligible_baseline(script, scores, budget):
    report, queue = script.plan([frame(1, 2, *scores)], 0.9, min_precision=0.6, budget=budget)
    assert not queue and report["combined"] == report["base"]


@pytest.mark.parametrize(
    "floor,budget", [(float("nan"), 1), (0, 1), (True, 1), (1.1, 1), (0.8, -1), (0.8, True)]
)
def test_rejects_invalid_limits(script, floor, budget):
    with pytest.raises(ConfigError):
        script.plan([], 0.9, min_precision=floor, budget=budget)


def test_cli_only_publishes_selected_seed_and_refuses_replacement(script, workspace, monkeypatch):
    choice = read_json(ROOT / "docs/exposure-choice.json")
    path = workspace / "docs/exposure-choice.json"
    path.parent.mkdir(exist_ok=True)
    write_json(path, choice)
    target = workspace / "temporary-output"
    args = ["--target", str(target), "--min-precision", "0.7", "--budget", "1"]

    def load(record):
        return {**record, "ground_truth_fp": "same"}, [frame(record["seed"], 2, 1.0, 0.1)]

    monkeypatch.setattr(script, "_load", load)
    runner = CliRunner()
    result = runner.invoke(script.main, args)
    assert result.exit_code == 0, result.output
    rows = list(read_jsonl(target / "review.jsonl"))
    assert len(rows) == 1 and rows[0]["image"].split("/")[1] == str(choice["selected"]["seed"])
    report = read_json(target / "report.json")
    assert report["review_fp"] == fingerprint_of(rows)
    assert report["choice_fp"] == choice["fingerprint"]
    assert len(report["results"]) == 3
    assert runner.invoke(script.main, args).exit_code != 0
    assert read_json(path) == choice


def test_refuses_changed_winner_before_loading_predictions(script, workspace, monkeypatch):
    choice = read_json(ROOT / "docs/exposure-choice.json")
    choice["selected"]["seed"] = 0
    path = workspace / "docs/exposure-choice.json"
    path.parent.mkdir(exist_ok=True)
    write_json(path, choice)
    monkeypatch.setattr(script, "_load", lambda _: pytest.fail("不应读取预测"))
    with pytest.raises(ConfigError):
        script.run(workspace / "output", min_precision=0.7, budget=13)
    assert not (workspace / "output").exists()
    with pytest.raises(ConfigError, match="新目录"):
        script.run(workspace / "runs/bad", min_precision=0.7, budget=13)
