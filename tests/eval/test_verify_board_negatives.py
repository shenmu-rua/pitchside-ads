"""临时工作区中的八张合成 JPEG。既不接触正式样本，也不创建执行凭据。"""

import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import (
    read_json,
    read_jsonl,
    read_yaml,
    write_json,
    write_jsonl,
    write_yaml,
)
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import area_dir, runs_dir
from pitchside_ads.eval import board_masks, board_negatives, football_holdout
from pitchside_ads.models.card import write_card

HERE = Path(__file__).resolve()
boards = run_path(str(HERE.with_name("test_board_masks.py")))["boards"]


def _forbidden(*args, **kwargs):
    pytest.fail("复核不得创建执行凭据或调用预测器")


@pytest.fixture
def archive(boards, monkeypatch, request):
    monkeypatch.syspath_prepend(str(HERE.parents[2] / "scripts"))
    import verify_board_negatives as verifier

    dense = getattr(request, "param", False)
    if dense:
        boards.card.predictor = "board-union"
        write_card(boards.root, boards.card)

        def predict(path):
            mask = np.zeros((2, 4), np.float32)
            if path.name == "000.png":
                mask[0, :2] = 0.8
            return mask

        predictor = SimpleNamespace(mask_device="cpu", predict_probabilities=predict)
        monkeypatch.setattr(board_masks, "load_predictor", lambda *a, **kw: predictor)

    val = board_masks.evaluate_board_masks(
        boards.card.ref, thresholds=[0.2, 0.5, 0.8, 0.9], device="cpu"
    )
    images = area_dir("cache") / "sources" / "exposure" / "train" / "images"
    images.mkdir(parents=True)
    frames, masks = [], {}
    for index, pixels in enumerate([2, 0, 0, 0, 1, 0, 8, 0]):
        stem = f"{1 if index < 3 else 2:02d}_{index:03d}"
        image = images / f"{stem}.jpg"
        Image.new("RGB", (4, 2), (index * 30, 10, 20)).save(image)
        frames.append({"stem": stem, "scene": f"合成 {index}", "sha256": hash_file(image)})
        masks[stem] = (np.arange(8).reshape(2, 4) < pixels).astype(np.uint8)
    plan = {"frames": frames, "size": [4, 2], "split": "train"}
    manifest = area_dir("configs") / "sources" / board_negatives.MANIFEST
    write_yaml(manifest, plan)
    monkeypatch.setattr(board_negatives, "MANIFEST_FP", fingerprint_of(plan))
    monkeypatch.setattr(board_negatives, "MANIFEST_DATASET", val["dataset"])
    runner = SimpleNamespace(
        mask_device="cpu",
        predict_masks=lambda path: [("board", 0.8, masks[path.stem])],
        predict_probabilities=lambda path: masks[path.stem].astype(np.float32),
    )
    with monkeypatch.context() as patch:
        patch.setattr(board_negatives, "load_predictor", lambda *a, **kw: runner)
        patch.setattr(football_holdout, "authorize", lambda *a: {})
        patch.setattr(football_holdout, "claim", lambda *a: None)
        report = board_negatives.evaluate_board_negatives(boards.card.ref, calibration=val["ref"])
    monkeypatch.setattr(football_holdout, "authorize", _forbidden)
    monkeypatch.setattr(football_holdout, "claim", _forbidden)
    monkeypatch.setattr(board_negatives, "load_predictor", _forbidden)
    monkeypatch.setattr(board_masks, "load_predictor", _forbidden)
    return SimpleNamespace(
        verify=verifier.verify,
        cli=verifier.main,
        ref=report["ref"],
        folder=runs_dir() / report["ref"],
        val=runs_dir() / val["ref"],
        images=images,
        manifest=manifest,
        report=report,
    )


def _save(folder, report):
    """同步重写摘要，避免只测到外层哈希校验。"""
    write_json(folder / "metrics.json", report)
    info = read_json(folder / "run.json")
    info["summary"].update({k: report[k] for k in info["summary"] if k in report})
    info["summary"]["metrics_sha256"] = hash_file(folder / "metrics.json")
    write_json(folder / "run.json", info)


@pytest.mark.parametrize("archive", [False, True], indirect=True)
def test_read_only_replay(archive, workspace):
    before = fingerprint_folder(workspace)
    result = archive.verify(archive.ref)
    assert result["ok"] and result["threshold"] == 0.8
    assert result["params"] == archive.report["params"]
    assert result["matches"] == {
        "01": {"images": 3, "empty_false_positives": 1, "false_positive_pixels": 2},
        "02": {"images": 5, "empty_false_positives": 2, "false_positive_pixels": 9},
    }
    assert result["images"] == 8 and result["empty_false_positives"] == 3
    assert result["false_positive_pixels"] == 11 and "empty_fp_rate" not in result
    output = CliRunner().invoke(archive.cli, [archive.ref])
    assert output.exit_code == 0 and json.loads(output.output) == result
    assert before == fingerprint_folder(workspace)


@pytest.mark.parametrize(
    "case",
    [
        "png",
        "nonbinary",
        "size",
        "color",
        "format",
        "missing",
        "extra",
        "sha",
        "count",
        "bool",
        "match",
        "image",
        "scene",
        "order",
        "partial",
        "lost",
        "manifest",
        "original",
        "config_manifest",
        "matches",
        "total",
        "extra_rate",
        "predictions_hash",
        "metrics_hash",
    ],
)
def test_reject_rehashed_frames_and_counters(archive, case):
    folder, report = archive.folder, archive.report
    path = folder / "predictions.jsonl"
    rows = read_jsonl(path)
    mask = folder / "masks" / "01_000.png"
    if case in {"png", "nonbinary", "size", "color", "format"}:
        image = Image.new("RGB" if case == "color" else "L", (2, 4) if case == "size" else (4, 2))
        if case == "nonbinary":
            image.putdata([1, 255, 255, 0, 0, 0, 0, 0])
        elif case != "png":
            image.putdata([255, 255, 0, 0, 0, 0, 0, 0])
        image.save(mask, format="BMP" if case == "format" else "PNG")
        rows[0]["mask_sha256"] = hash_file(mask)
    elif case == "missing":
        mask.unlink()
    elif case == "extra":
        (folder / "masks" / "other.png").write_bytes(mask.read_bytes())
    elif case == "sha":
        rows[0]["mask_sha256"] = "wrong"
    elif case == "count":
        rows[0]["predicted_pixels"] = 3
    elif case == "bool":
        rows[1]["false_positive"] = 0
    elif case in {"match", "image", "scene"}:
        rows[0][case] = "changed"
    elif case == "order":
        rows.reverse()
    elif case == "lost":
        rows.pop()
    elif case == "manifest":
        plan = read_json(folder / "manifest.json")
        plan["frames"].reverse()
        write_json(folder / "manifest.json", plan)
    elif case == "original":
        (archive.images / "01_000.jpg").write_bytes(b"changed")
    elif case == "config_manifest":
        plan = read_yaml(archive.manifest)
        plan["frames"][0]["scene"] = "changed"
        write_yaml(archive.manifest, plan)
    elif case == "matches":
        report["matches"]["02"]["images"] += 1
    elif case == "total":
        report["false_positive_pixels"] += 1
    elif case == "extra_rate":
        report["empty_fp_rate"] = 3 / 8
    write_jsonl(path, rows)
    if case == "partial":
        with path.open("ab") as stream:
            stream.write(b'{"image":')
    report["predictions_sha256"] = "wrong" if case == "predictions_hash" else hash_file(path)
    _save(folder, report)
    if case == "metrics_hash":
        with (folder / "metrics.json").open("ab") as stream:
            stream.write(b" ")
    with pytest.raises(ConfigError):
        archive.verify(archive.ref)


@pytest.mark.parametrize(
    "field",
    [
        "threshold",
        "params",
        "imgsz",
        "device",
        "operator",
        "retina_masks",
        "selection",
        "manifest_fp",
        "calibration_fp",
        "dataset_fp",
        "split_fp",
        "raw_fp",
        "weights_sha256",
    ],
)
def test_reject_changed_config_and_report(archive, field):
    folder, report = archive.folder, archive.report
    config = read_yaml(folder / "config.yaml")
    value = {
        "threshold": 0.5,
        "params": {**report["params"], "max_det": 1},
        "imgsz": 640,
        "device": "0",
        "operator": ">",
        "retina_masks": False,
    }.get(field, "wrong")
    config[field] = report[field] = value
    write_yaml(folder / "config.yaml", config)
    _save(folder, report)
    with pytest.raises(ConfigError, match=r"config\.yaml"):
        archive.verify(archive.ref)


@pytest.mark.parametrize(
    "case",
    [
        "weights",
        "raw",
        "val_mask",
        "val_part",
        "val_hashes",
        "failed",
        "input",
        "model",
    ],
)
def test_reject_drift_before_reading_supplement(archive, boards, monkeypatch, case):
    monkeypatch.setattr(board_negatives, "_inputs", _forbidden)
    if case == "weights":
        (boards.root / "best.pt").write_bytes(b"changed")
    elif case == "raw":
        (boards.raw / "labels" / "valid" / "001.png").write_bytes(b"changed")
    elif case == "val_mask":
        (archive.val / "masks" / "valid" / "001.png").unlink()
    elif case == "val_hashes":
        val = read_json(archive.val / "metrics.json")
        val.pop("masks_fp")
        val.pop("predictions_sha256")
        _save(archive.val, val)
    else:
        path = (archive.val if case == "val_part" else archive.folder) / "run.json"
        info = read_json(path)
        if case == "val_part":
            info["summary"]["part"] = "test"
        elif case == "failed":
            info["status"] = "failed"
        elif case == "input":
            info["inputs"]["dataset_fp"] = "bad"
        else:
            info["inputs"]["model"] = "other"
        write_json(path, info)
    with pytest.raises(PitchsideError):
        archive.verify(archive.ref)


def test_summary_is_independent(archive):
    path = archive.folder / "run.json"
    info = read_json(path)
    info["summary"]["images"] += 1
    write_json(path, info)
    with pytest.raises(ConfigError, match="运行摘要"):
        archive.verify(archive.ref)


def test_choice_audit_is_required_and_inputs_exact(archive, monkeypatch):
    decision = {"choice_commit": "a" * 40, "choice_fp": "synthetic"}
    path = archive.folder / "run.json"
    info = read_json(path)

    def audit(report, run):
        assert report == archive.report and run["ref"] == archive.ref
        return decision

    monkeypatch.setattr(football_holdout, "audit", audit)
    with pytest.raises(ConfigError, match="运行输入"):
        archive.verify(archive.ref)
    info["inputs"].update(decision)
    write_json(path, info)
    assert archive.verify(archive.ref)["choice_fp"] == decision["choice_fp"]
    info["inputs"]["choice_commit"] = "b" * 40
    write_json(path, info)
    with pytest.raises(ConfigError, match="运行输入"):
        archive.verify(archive.ref)


def test_refuse_failed_audit_before_opening_images(archive, monkeypatch):
    def reject(report, info):
        raise ConfigError("选模凭据不匹配")

    monkeypatch.setattr(football_holdout, "audit", reject)
    monkeypatch.setattr(board_negatives, "_inputs", _forbidden)
    with pytest.raises(ConfigError, match="选模凭据"):
        archive.verify(archive.ref)


def test_cli_fails_closed(archive):
    (archive.folder / "predictions.jsonl").unlink()
    runner = CliRunner()
    for ref in [archive.ref, "../mask-negatives/20261226-000000-abcd", archive.report["model"]]:
        output = runner.invoke(archive.cli, [ref])
        assert output.exit_code == 1 and json.loads(output.output)["ok"] is False
    assert runner.invoke(archive.cli, [archive.ref, "--threshold", "0.9"]).exit_code == 2
