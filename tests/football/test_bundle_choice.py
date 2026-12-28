"""核对发布版本的独立选模记录，仅读写临时合成归档。"""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.eval import football_holdout as holdout
from pitchside_ads.eval.football_selection import PROTOTYPE_GROUPS, finalize_selection
from pitchside_ads.football import bundle
from pitchside_ads.models.board_context import ARCH
from pitchside_ads.models.card import ModelCard, write_card

fixture = run_path(str(Path(__file__).parents[1] / "eval/test_football_holdout.py"))["_setup"]


@pytest.mark.parametrize("dataset", [holdout.BOARD, holdout.LOGO])
def test_offline_choice_replays_all_rows_and_mode(workspace, monkeypatch, tmp_path, dataset):
    doc = fixture(monkeypatch, dataset).doc
    rows = doc["rows"]
    board = dataset == holdout.BOARD
    group = "fusion" if board else PROTOTYPE_GROUPS[0]
    candidate = [r for r in rows if r["group"] == group]
    for row in candidate:
        row.update(primary=0.7, validation_commit="a", imgsz=960)
    params = {"device": "0", "imgsz": 960}
    if board:
        params["hflip"] = True
        doc["hflip"] = [
            {
                **r,
                "hflip": True,
                "primary": 0.8,
                "validation_commit": "b",
                "calibration": f"football-board-sn/mask-eval/20261226-130000-{i:04x}",
                "metrics_sha256": f"{i:064x}",
            }
            for i, r in enumerate(candidate)
        ]
        chosen = doc["hflip"][0]
    else:
        params.update(batch=1, rect=True, conf=0.001, iou=0.7, max_det=100)
        chosen = candidate[0]
    path = tmp_path / "package"
    path.mkdir()
    weight = path / bundle.WEIGHTS
    weight.write_bytes(b"synthetic")
    candidate[0]["weights_sha256"] = chosen["weights_sha256"] = hash_file(weight)
    card = ModelCard(
        ref=chosen["model"],
        display_name=group,
        arch=ARCH if board else "yolo11s-obb",
        task="segment" if board else "obb",
        classes=[doc["task"]],
        imgsz=960,
        dataset=dataset,
        dataset_fp="data",
        metrics={},
        weights={"best": bundle.WEIGHTS, "sha256": hash_file(weight)},
        mlflow_run=chosen["mlflow_run"],
        predictor="board-context" if board else "ultralytics",
        thresholds={doc["task"]: chosen["threshold"]},
        thresholds_from=chosen["calibration"],
    )
    write_card(path, card)
    val = {
        "ref": card.thresholds_from,
        "thresholds_from": card.thresholds_from,
        "model": card.ref,
        "arch": card.arch,
        "task": card.task,
        "imgsz": 960,
        "dataset": dataset,
        "dataset_fp": card.dataset_fp,
        "split_fp": chosen["split_fp"],
        "predictor": card.predictor,
        "weights_sha256": hash_file(weight),
        "part": "val",
        "operator": ">=",
        "threshold": chosen["threshold"],
        "simulated": False,
        "half": False,
        "retina_masks": False,
        "params": params,
    }
    write_json(path / bundle.CALIBRATION, val)
    write_json(path / bundle.MANIFEST, bundle._manifest(path))
    chosen["metrics_sha256"] = hash_file(path / bundle.CALIBRATION)
    stats = holdout._RELEASES[dataset][3](rows)
    stats, best, digest = finalize_selection(rows, stats, doc.get("hflip"))
    assert best is chosen
    doc.update(statistics=stats, selected=chosen.copy(), fingerprint=digest)
    proof = tmp_path / "choice.json"
    write_json(proof, doc)

    def offline(*args):
        pytest.fail("离线复核不能访问训练工作区、Git 或测试凭据")

    for name in ("_git", "run_dir", "_ticket", "runs_dir"):
        monkeypatch.setattr(holdout, name, offline)
    assert bundle.open_bundle(path, choice=proof)[1] == val
    accepted = []
    for key in ("rows", "statistics", "fingerprint", "task", "dataset", "selected", "hflip"):
        bad = deepcopy(doc)
        if key == "rows":
            bad["rows"][-1]["primary"] = 0.99
        elif key == "selected":
            bad[key]["seed"] = 137
        elif key == "hflip":
            if board:
                del bad["selected"]["hflip"]
            else:
                bad["selected"]["hflip"] = True
        else:
            bad[key] = None
        write_json(proof, bad)
        try:
            bundle.open_bundle(path, choice=proof)
        except ConfigError:
            continue
        accepted.append(key)
    assert not accepted, f"误放行 {accepted}"
