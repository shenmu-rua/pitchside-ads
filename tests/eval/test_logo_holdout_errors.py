"""仅使用临时合成版本、预测替身和选模文档，在 CPU 上复核正式测试诊断。"""

import importlib
import json
from pathlib import Path
from runpy import run_path

import pytest
from click.testing import CliRunner

from pitchside_ads.common import run
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.eval import football_holdout as gate
from pitchside_ads.eval import logo_errors, logo_obb
from pitchside_ads.eval.football_selection import select_logo_protocol

pytest.importorskip("cv2")
HERE = Path(__file__).resolve()
pilot = run_path(str(HERE.with_name("test_logo_obb.py")))["pilot"]
fixture = run_path(str(HERE.with_name("test_football_holdout.py")))
synthetic = run_path(str(HERE.with_name("test_logo_errors.py")))


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    return importlib.import_module("diagnose_logo_holdout").main


@pytest.fixture
def frozen(pilot, monkeypatch):
    """复用正式选模检查和独占凭据逻辑。仅以测试替身提供本地 Git 记录与推理。"""
    dataset = pilot.card.dataset
    monkeypatch.setitem(gate._RELEASES, dataset, gate._RELEASES[gate.LOGO])
    monkeypatch.setattr(gate, "LOGO", dataset)
    monkeypatch.setattr(
        run, "_code_version", lambda: {"git_commit": fixture["COMMIT"][:7], "dirty": False}
    )
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    doc = fixture["_setup"](monkeypatch, dataset).doc
    rows = doc["rows"]
    for row in rows:
        row.update(dataset_fp=val["dataset_fp"], split_fp=val["split_fp"])
    rows[0].update(
        model=val["model"],
        calibration=val["ref"],
        threshold=val["threshold"],
        weights_sha256=val["weights_sha256"],
        metrics_sha256=hash_file(runs_dir() / val["ref"] / "metrics.json"),
    )
    stats = select_logo_protocol(rows)
    doc.update(
        statistics=stats,
        selected=rows[0].copy(),
        fingerprint=fingerprint_of({"rows": rows, "selection": stats}),
    )
    held = logo_obb.evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    return val, held


def test_frozen_diagnosis_is_aggregate_only(cli, pilot, frozen, monkeypatch):
    val, held = frozen
    before = fingerprint_folder(runs_dir())
    calls = []
    original = logo_obb._best_f1

    def validation_only(matches):
        calls.append([m.scores for m in matches])
        return original(matches)

    monkeypatch.setattr(logo_obb, "_best_f1", validation_only)
    result = CliRunner().invoke(cli, [held["ref"]])
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert out["thresholds_from"] == val["ref"] and out["threshold"] == 0.8
    assert out["choice_commit"] == fixture["COMMIT"]
    assert calls == [[[0.8, 0.2], [0.3]]]
    assert len(pilot.calls) == 4 and fingerprint_folder(runs_dir()) == before
    diag = out["diagnosis"]
    assert set(diag) == {"schema", "all", "by_gt", "games"}
    assert "test/3/" not in result.output and "best_inactive_iou" not in result.output
    game = diag["games"]["3"]
    assert (game["tp50"], game["fp50"], game["fn50"]) == (0, 1, 1)
    assert game["recall50"] == game["precision50"] == 0
    assert game["misses"]["below_threshold"] == game["fp_types"]["poor_localization"] == 1
    assert game["by_gt"] == diag["by_gt"]
    assert CliRunner().invoke(cli, [held["ref"], "--threshold", "0.7"]).exit_code == 2


@pytest.mark.parametrize(
    "case", ["val", "missing", "ticket", "choice", "status", "selection", "threshold"]
)
def test_no_unclaimed_samples_or_predictions(cli, frozen, monkeypatch, case):
    val, held = frozen
    ref = held["ref"]
    folder = runs_dir() / ref
    info = read_json(folder / "run.json")
    if case == "val":
        ref = val["ref"]
    elif case == "missing":
        monkeypatch.setattr(gate, "_ticket", lambda *args: folder / "missing.json")
    elif case == "ticket":
        path = gate._ticket(gate.LOGO, logo_obb.STAGE)
        write_json(path, {**read_json(path), "ref": "different"})
    elif case == "choice":
        info["inputs"]["choice_fp"] = "different"
    elif case == "status":
        info["status"] = "running"
    else:
        report = {**held, case: "other" if case == "selection" else 0.7}
        write_json(folder / "metrics.json", report)
        info["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", info)
    verifier = importlib.import_module("verify_football_eval")
    monkeypatch.setattr(verifier, "_target", lambda *args: pytest.fail("提前读取样本"))
    monkeypatch.setattr(verifier, "read_jsonl", lambda *args: pytest.fail("提前读取预测"))
    result = CliRunner().invoke(cli, [ref], catch_exceptions=False)
    assert result.exit_code == 1 and "diagnosis" not in result.output


def test_unregistered_archives_cannot_be_diagnosed(cli, pilot):
    val = logo_obb.evaluate_logo_obb("pilot", device="cpu")
    held = logo_obb.evaluate_logo_obb("pilot", part="test", calibration=val["ref"])
    result = CliRunner().invoke(cli, [held["ref"]])
    assert result.exit_code == 1 and "预注册" in result.output


@pytest.mark.parametrize("which", ["val", "test"])
def test_broken_predictions_rejected_before_aggregation(cli, frozen, monkeypatch, which):
    val, held = frozen
    corrupted = val if which == "val" else held
    (runs_dir() / corrupted["ref"] / "predictions.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(logo_errors, "holdout_summary", lambda *args: pytest.fail("提前输出诊断"))
    result = CliRunner().invoke(cli, [held["ref"]], catch_exceptions=False)
    assert result.exit_code == 1 and "predictions_sha256" in result.output


def test_two_games_keep_denominators_and_small_targets_separate():
    a = synthetic["sample"]("test/01/01_0_1.png", [0, 30, 60])
    b = synthetic["sample"]("test/2/2_0_1.png", [])
    q = synthetic["q"]
    m, row = logo_obb._match(a, [("logo", 0.5, q(x)) for x in (0, 0, 36, 150)])
    n, empty = logo_obb._match(b, [])
    report = dict(
        threshold=0.5,
        imgsz=960,
        by_game={
            "1": logo_obb._summarize([m], [row], 0.5),
            "2": logo_obb._summarize([n], [empty], 0.5),
        },
    )
    sizes = {s.id: (s.width, s.height) for s in (a, b)}
    result = logo_errors.holdout_summary([row, empty], sizes, report)
    first, second = result["games"].values()
    assert first["fp_types"] == dict(duplicate=1, poor_localization=1, background=1)
    assert first["precision50"] == 1 / 4 and first["recall50"] == 1 / 3
    assert first["by_gt"]["short_px"]["lt32"]["fn50"] == 2
    assert second["precision50"] is second["recall50"] is None
    assert second["by_gt"]["short_px"]["lt32"]["gt"] == 0
    report["by_game"]["1"]["tp"] = 2
    with pytest.raises(ConfigError, match="计数不符"):
        logo_errors.holdout_summary([row, empty], sizes, report)


def test_stable_ties_and_exact_iou_limits():
    sample = synthetic["sample"]("test/1/1_0_1.png", [0])
    # 高度相同，真值宽 12。命中后同分预测的最大 IoU 分别为 0.50、0.10 和小于 0.10。
    detections = [("logo", 0.5, (0, 2, w, 2, w, 6, 0, 6)) for w in (12, 24, 120, 121)]
    match, row = logo_obb._match(sample, detections)
    game = logo_obb._summarize([match], [row], 0.5)
    report = {"threshold": 0.5, "imgsz": 960, "by_game": {"1": game}}
    sizes = {sample.id: (sample.width, sample.height)}
    result = logo_errors.holdout_summary([row], sizes, report)
    assert result["all"]["fp_types"] == dict(duplicate=1, poor_localization=1, background=1)
    assert result["all"]["tp50"] == 1
