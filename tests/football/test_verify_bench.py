"""CPU 合成预测。汇总只从归档的纳秒计时复算。"""

import importlib
from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json, write_jsonl
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.football import bench

HERE = Path(__file__).resolve()
boards = run_path(str(HERE.parents[1] / "eval/test_board_masks.py"))["boards"]
pilot = run_path(str(HERE.parents[1] / "eval/test_logo_obb.py"))["pilot"]


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    return importlib.import_module("verify_football_bench")


@pytest.fixture
def measured(boards):
    val = board_masks.evaluate_board_masks(boards.card.ref, thresholds=[0.3, 0.8], device="cpu")
    return bench.benchmark_football(boards.card.ref, val["ref"], warmup=2, passes=2)


def test_replay_uses_only_archived_measurements(boards, measured, checks, monkeypatch):
    count = len(boards.calls)
    root = runs_dir() / measured["ref"]
    files = {p.name: hash_file(p) for p in root.iterdir() if p.is_file()}
    monkeypatch.setattr(bench, "_measure", lambda *_: pytest.fail("不能再测速"))
    report = checks.verify(measured["ref"])
    assert report == {
        "ok": True,
        "formal": False,
        "metrics_sha256": files["metrics.json"],
        **measured,
    }
    assert len(boards.calls) == count and report["repeat"] == 4
    with pytest.raises(ConfigError, match="正式协议"):
        checks.verify(measured["ref"], formal=True)
    with pytest.raises(ConfigError):
        checks.verify(measured["calibration"])
    assert files == {p.name: hash_file(p) for p in root.iterdir() if p.is_file()}


def test_quads_timing_replay(pilot, checks):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    report = bench.benchmark_football(pilot.card.ref, val["ref"], warmup=1, passes=1)
    assert checks.verify(report["ref"])["task"] == "obb"


@pytest.mark.parametrize(
    "field,value",
    [
        ("image", "unknown"),
        ("pass", True),
        ("pass", 2),
        ("latency_ns", 0),
        ("latency_ns", True),
        ("latency_ns", 0.1),
        ("reproduced", False),
        ("reproduced", 1),
        ("hidden", True),
    ],
)
def test_wrong_order_noninteger_time_or_disagreement(checks, field, value):
    row = {"pass": 1, "image": "a", "latency_ns": 1, "reproduced": True, field: value}
    with pytest.raises(ConfigError):
        checks._stats([row], ["a"], 1, None)


@pytest.mark.parametrize(
    "bad", ["time", "p95_s", "truncated", "serial_fps", "peak", "sync", "calibration"]
)
def test_rejects_modified_reports_even_with_refreshed_hashes(measured, checks, bad):
    root = runs_dir() / measured["ref"]
    raw = root / "latency.jsonl"
    metric = root / "metrics.json"
    run = root / "run.json"
    doc = read_json(run)
    rows = read_jsonl(raw)
    if bad == "time":
        rows[0]["latency_ns"] += 1000000
    elif bad == "truncated":
        rows.pop()
    elif bad == "peak":
        measured["peak_allocated_bytes"] = 1
    elif bad == "sync":
        measured["cuda_synchronize"] = True
    elif bad == "calibration":
        doc["inputs"]["calibration"] = "bad"
    else:
        measured[bad] += 1
        doc["summary"][bad] = measured[bad]
    write_jsonl(raw, rows)
    measured["latency_sha256"] = hash_file(raw)
    write_json(metric, measured)
    doc["summary"]["metrics_sha256"] = hash_file(metric)
    write_json(run, doc)
    with pytest.raises(ConfigError):
        checks.verify(measured["ref"])
