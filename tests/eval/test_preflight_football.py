"""仅合成图、替身预测器和内存 Git，核对计次前检查与归档复核。"""

import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common import run
from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import area_dir, runs_dir
from pitchside_ads.eval import board_masks, board_negatives, football_holdout, logo_obb
from pitchside_ads.football import bench, inference
from pitchside_ads.models.card import write_card

HERE = Path(__file__).resolve()
boards = run_path(str(HERE.with_name("test_board_masks.py")))["boards"]
pilot = run_path(str(HERE.with_name("test_logo_obb.py")))["pilot"]
holdout = run_path(str(HERE.with_name("test_football_holdout.py")))
COMMIT = holdout["COMMIT"]
STAGES = (board_masks.STAGE, board_negatives.STAGE, logo_obb.STAGE)


@pytest.fixture(autouse=True)
def _code(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    monkeypatch.setattr(
        run,
        "_code_version",
        lambda: {"dirty": False, "git_commit": COMMIT[:7], "lock": "example-lock"},
    )


def _negatives(monkeypatch, release):
    folder = area_dir("cache") / "sources" / "exposure" / "train" / "images"
    folder.mkdir(parents=True)
    frames = []
    for index in range(8):
        stem = f"{index // 4 + 1:02d}_{index:03d}"
        path = folder / f"{stem}.jpg"
        Image.new("RGB", (4, 2), (index * 30, 10, 20)).save(path)
        frames.append({"stem": stem, "scene": f"合成 {index}", "sha256": hash_file(path)})
    plan = {"frames": frames, "size": [4, 2], "split": "train"}
    write_yaml(area_dir("configs") / "sources" / board_negatives.MANIFEST, plan)
    monkeypatch.setattr(board_negatives, "MANIFEST_FP", fingerprint_of(plan))
    monkeypatch.setattr(board_negatives, "MANIFEST_DATASET", release)
    runner = SimpleNamespace(
        mask_device="cpu",
        predict_masks=lambda path: [],
        predict_probabilities=lambda path: np.zeros((2, 4), np.float32),
    )
    monkeypatch.setattr(board_negatives, "load_predictor", lambda *a, **kw: runner)


def _mirror_doc(doc, model, val):
    baselines = [r for r in doc["rows"] if r["group"] == "union"]
    mirrors = []
    for i, row in enumerate(baselines):
        if i == 1:
            for child in doc["rows"]:
                if child.get("parent") == row["model"]:
                    child.update(parent=model, parent_sha256=val["weights_sha256"])
            row.update(model=model, weights_sha256=val["weights_sha256"])
        row.update(
            primary=0.8, secondary=0.8, training_commit=COMMIT[:7], validation_commit=COMMIT[:7]
        )
        mirrors.append(
            {
                **row,
                "hflip": True,
                "calibration": f"mirror-{i}",
                "threshold": 0.5,
                "metrics_sha256": f"digest-{i}",
                "primary": 0.85,
            }
        )
    doc["hflip"] = mirrors
    return mirrors[1]


def _prepare(request, monkeypatch, stage, *, mirror=False):
    import verify_board_negatives
    import verify_football_bench
    import verify_football_eval

    logo = stage == logo_obb.STAGE
    fake = request.getfixturevalue("pilot" if logo else "boards")
    model = fake.card.ref
    if logo:
        val = logo_obb.evaluate_logo_obb(model, device="cpu")
    elif mirror:
        fake.card.predictor = "board-union"
        write_card(fake.root, fake.card)

        def load(entry, **kwargs):
            assert kwargs["hflip"] is True

            def predict(path):
                pixels = np.zeros((2, 4), np.float32)
                if path.name == "000.png":
                    pixels[0, :2] = 0.8
                return pixels

            return SimpleNamespace(mask_device="cpu", predict_probabilities=predict)

        for module in (board_masks, inference):
            monkeypatch.setattr(module, "load_predictor", load)
        val = board_masks.evaluate_board_masks(
            model, thresholds=[0.2, 0.8], device="cpu", hflip=True
        )
    else:
        val = board_masks.evaluate_board_masks(model, thresholds=[0.2, 0.8], device="cpu")
    release = val["dataset"]
    attr = "LOGO" if logo else "BOARD"
    rule = football_holdout._RELEASES[getattr(football_holdout, attr)]
    monkeypatch.setattr(football_holdout, attr, release)
    monkeypatch.setitem(football_holdout._RELEASES, release, rule)
    if stage == board_negatives.STAGE:
        _negatives(monkeypatch, release)
    measured = bench.benchmark_football(model, val["ref"], warmup=1, passes=1)
    folder = runs_dir() / val["ref"]
    f = holdout["_setup"](monkeypatch, release)
    doc = f.doc
    for row in doc["rows"]:
        row.update(dataset_fp=val["dataset_fp"], split_fp=val["split_fp"], lock="example-lock")
    chosen = _mirror_doc(doc, model, val) if mirror else doc["rows"][0]
    chosen.update(
        model=model,
        threshold=val["threshold"],
        calibration=val["ref"],
        weights_sha256=val["weights_sha256"],
        metrics_sha256=hash_file(folder / "metrics.json"),
        primary=val["AP50-95" if logo else "global_iou"],
        secondary=val["AP50" if logo else "mean_positive_iou"],
        training_commit=COMMIT[:7],
        validation_commit=COMMIT[:7],
    )
    stats, selected, fp = football_holdout.finalize_selection(
        doc["rows"], rule[-1](doc["rows"]), doc.get("hflip")
    )
    assert selected == chosen
    doc.update(statistics=stats, selected=dict(selected), fingerprint=fp)
    if stage == board_negatives.STAGE:

        def execute():
            return board_negatives.evaluate_board_negatives(model, calibration=val["ref"])

        replay = verify_board_negatives.verify
    else:
        method = logo_obb.evaluate_logo_obb if logo else board_masks.evaluate_board_masks

        def execute():
            return method(model, part="test", calibration=val["ref"])

        replay = verify_football_eval.verify
    return SimpleNamespace(
        doc=doc,
        val=val,
        stage=stage,
        measured=measured,
        folder=folder,
        execute=execute,
        replay=replay,
        benchmark=verify_football_bench.verify,
        ticket=football_holdout._ticket(release, stage),
    )


def _cpu_replay(monkeypatch, f):
    import preflight_football as pre

    def replay(ref, *, formal):
        # 合成图不符合正式帧数，也不要求 CUDA 设备。原始测速检查仍逐条重算。
        assert formal is True
        return {**f.benchmark(ref), "formal": True}

    monkeypatch.setattr(pre, "verify_bench", replay)
    return pre


@pytest.mark.parametrize("stage", STAGES)
def test_preflight_is_read_only_and_predicts_nothing(workspace, request, monkeypatch, stage):
    f = _prepare(request, monkeypatch, stage)
    pre = _cpu_replay(monkeypatch, f)
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("预检不能预测或领取执行凭据")

        patch.setattr(football_holdout, "claim", forbidden)
        for module in (board_masks, logo_obb, board_negatives):
            patch.setattr(module, "load_predictor", forbidden)
        before = fingerprint_folder(workspace)
        result = CliRunner().invoke(pre.main, [stage, f.measured["ref"]])
        assert result.exit_code == 0, result.output
        doc = json.loads(result.output)
        assert doc["ok"] is True and doc["claimed"] is False
        assert doc["calibration"] == f.val["ref"] and doc["choice_fp"] == f.doc["fingerprint"]
        assert before == fingerprint_folder(workspace)
        assert not f.ticket.exists()
    executed = f.execute()
    assert f.replay(executed["ref"])["ok"]
    with pytest.raises(ConfigError, match="禁止重复"):
        pre.preflight(stage, f.measured["ref"])


@pytest.mark.parametrize("stage", STAGES)
def test_preflight_detects_validation_config_drift(request, monkeypatch, stage):
    f = _prepare(request, monkeypatch, stage)
    pre = _cpu_replay(monkeypatch, f)
    config = f.folder / "config.yaml"
    write_yaml(config, {**read_yaml(config), "half": True})
    assert f.benchmark(f.measured["ref"])["ok"]
    with pytest.raises(ConfigError, match=r"config\.yaml"):
        pre.preflight(stage, f.measured["ref"])
    assert not f.ticket.exists()


@pytest.mark.parametrize("case", ["wrong_benchmark", "frozen_score", "dirty", "wrong_stage"])
def test_preflight_rechecks_selected_measurement(request, monkeypatch, case):
    f = _prepare(request, monkeypatch, board_masks.STAGE)
    pre = _cpu_replay(monkeypatch, f)
    stage = f.stage
    if case == "wrong_benchmark":
        replay = pre.verify_bench
        monkeypatch.setattr(
            pre, "verify_bench", lambda *a, **kw: {**replay(*a, **kw), "threshold": 0.42}
        )
    elif case == "frozen_score":
        f.doc["rows"][0]["primary"] = 0.99
        rows = f.doc["rows"]
        choose = football_holdout._RELEASES[football_holdout.BOARD][-1]
        stats, selected, fp = football_holdout.finalize_selection(rows, choose(rows))
        f.doc.update(statistics=stats, selected=dict(selected), fingerprint=fp)
    elif case == "dirty":
        monkeypatch.setattr(run, "_code_version", lambda: {"dirty": True})
    else:
        stage = logo_obb.STAGE
    with pytest.raises(ConfigError):
        pre.preflight(stage, f.measured["ref"])
    assert not f.ticket.exists()


@pytest.mark.parametrize("stage", [board_masks.STAGE, board_negatives.STAGE])
def test_mirror_winner_can_change_seed(request, monkeypatch, stage):
    f = _prepare(request, monkeypatch, stage, mirror=True)
    pre = _cpu_replay(monkeypatch, f)
    checked = pre.preflight(stage, f.measured["ref"])
    assert f.doc["statistics"]["training_seed"] == 42
    assert f.doc["selected"]["seed"] == 137
    assert checked["params"]["hflip"] is True
    assert checked["calibration"] == f.doc["selected"]["calibration"]
    assert not f.ticket.exists()
    assert f.replay(f.execute()["ref"])["ok"]
