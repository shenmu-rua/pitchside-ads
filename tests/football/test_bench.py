"""在临时验证分区回放，测量边界与旋转框容差由合成样例确定。"""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.perf import latency_summary
from pitchside_ads.eval import board_masks
from pitchside_ads.football import bench

boards = run_path(str(Path(__file__).resolve().parents[1] / "eval/test_board_masks.py"))["boards"]


def test_summary_preserves_order_and_rejects_invalid_measurements():
    values = list(range(20, 0, -1))
    stats = latency_summary(values)
    assert values[0] == 20 and stats["median_s"] == 10.5 and stats["p95_s"] == 19
    for bad in ([], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            latency_summary(bad)


def test_exact_two_pass_replay_and_archived_times(boards):
    val = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.3, 0.8], device="cpu")
    report = bench.benchmark_football(boards.card.ref, val["ref"], warmup=3, passes=2)
    assert len(boards.calls) == 2 + 3 + 4
    assert all(sid.startswith("valid/") for sid, _ in boards.calls)
    folder = runs_dir() / report["ref"]
    assert read_json(folder / "run.json")["status"] == "succeeded"
    assert report["latency_sha256"] == hash_file(folder / "latency.jsonl")
    rows = read_jsonl(folder / "latency.jsonl")
    assert [r["pass"] for r in rows] == [1, 1, 2, 2]
    assert report["repeat"] == 4 and report["mismatches"] == 0
    assert report["device"] == "cpu" and report["peak_allocated_bytes"] is None
    assert report["serial_fps"] == pytest.approx(4e9 / sum(r["latency_ns"] for r in rows))


def test_no_favorable_timing_when_output_changes(boards, monkeypatch):
    val = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.8], device="cpu")
    monkeypatch.setattr(bench, "_references", lambda *_: [np.array([255], dtype=np.uint8)] * 2)
    with pytest.raises(ConfigError, match="2 次输出"):
        bench.benchmark_football(boards.card.ref, val["ref"], warmup=1, passes=1)
    (file,) = (runs_dir() / boards.card.ref.split("/")[0] / "football-bench").glob("*/run.json")
    assert read_json(file)["status"] == "failed"
    assert read_json(file.with_name("metrics.json"))["mismatches"] == 2


@pytest.mark.parametrize("warmup,passes", [(True, 3), (0, 1), (2, -1), (1, 0.1)])
def test_bad_counts_rejected_before_loading(warmup, passes):
    with pytest.raises(ConfigError, match="正整数"):
        bench.benchmark_football("a", "b", warmup=warmup, passes=passes)


def test_sync_both_sides_and_exclude_comparison(monkeypatch):
    log = []
    ticks = iter((20, 30))
    points = [0, 0, 1, 0, 1, 1, 0, 1]
    expected = [{"quad": points, "score": 0.7}]

    def predict(*args):
        log.append("predict")
        return expected

    def now():
        log.append("clock")
        return next(ticks)

    def prepare(device):
        return (
            {"device": device},
            lambda: log.append("sync"),
            lambda: log.append("reset"),
            lambda: 16,
        )

    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=now))
    monkeypatch.setattr(bench, "_prepare", prepare)
    runner = SimpleNamespace(predict=predict, device="cuda:0", task="obb")
    rows, hw, peak = bench._measure(runner, [("abc", "in", (4, 4))], [expected], "cuda:0", 1, 1)
    assert log == ["predict", "sync", "reset", "sync", "clock", "predict", "sync", "clock"]
    assert peak == 16 and hw["device"] == "cuda:0"
    assert rows == [{"pass": 1, "image": "abc", "latency_ns": 10, "reproduced": True}]
    assert bench._matches("obb", [], [])
    assert not bench._matches("obb", [], expected)
    for shift, score, agrees in ((1e-4, 0.700001, True), (0.01, 0.7, False), (0, 0.71, False)):
        out = [{"quad": [v + shift for v in points], "score": score}]
        assert bench._matches("obb", out, expected) is agrees


@pytest.mark.parametrize("change", ["metrics", "jsonl", "mask", "image"])
def test_replay_detects_changed_inputs_or_cached_references(boards, monkeypatch, change):
    val = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.8], device="cpu")
    folder = runs_dir() / val["ref"]
    real = bench._references

    def alter_after_load(target, directory, threshold):
        expected = real(target, directory, threshold)
        sid = target.samples[0].id
        path = {
            "metrics": folder / "metrics.json",
            "jsonl": folder / "predictions.jsonl",
            "mask": folder / "masks" / sid,
            "image": target.images / sid,
        }[change]
        path.write_bytes(path.read_bytes() + b" ")
        return expected

    monkeypatch.setattr(bench, "_references", alter_after_load)
    with pytest.raises(ConfigError, match=r"校准|验证"):
        bench.benchmark_football(boards.card.ref, val["ref"], warmup=1, passes=2)
