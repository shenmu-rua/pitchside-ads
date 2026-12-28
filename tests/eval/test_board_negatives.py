"""单独核对无栏样本的清单、冻结参数、逐帧记录和错误处理。始终使用合成图和已知掩膜。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml, write_json, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import area_dir, runs_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.common.runs import list_runs
from pitchside_ads.eval import board_masks
from pitchside_ads.eval import board_negatives as neg

ROOT = Path(__file__).resolve().parents[2]


def test_pinned_frames():
    plan = read_yaml(ROOT / "configs" / "sources" / neg.MANIFEST)
    assert fingerprint_of(plan) == neg.MANIFEST_FP
    assert plan["split"] == "train" and plan["size"] == [1280, 720]
    frames = plan["frames"]
    assert len(frames) == len({f["sha256"] for f in frames}) == 8
    assert [r["stem"] for r in frames] == [
        "12243_000012",
        "12243_000015",
        "12243_000154",
        "15542_000001",
        "15542_000046",
        "15542_000048",
        "15542_000052",
        "15542_000054",
    ]


@pytest.fixture
def fixture(workspace, monkeypatch):
    images = area_dir("cache") / "sources" / "exposure" / "train" / "images"
    images.mkdir(parents=True)
    frames = []
    for i, stem in enumerate(["01_001", "01_002", "02_001"]):
        path = images / f"{stem}.jpg"
        Image.new("RGB", (4, 2), color=(90 * i, 10, 20)).save(path)
        frames.append({"stem": stem, "sha256": hash_file(path), "scene": f"合成 {i}"})
    config = area_dir("configs") / "sources" / neg.MANIFEST
    plan = {"frames": frames, "split": "train", "size": [4, 2]}
    write_yaml(config, plan)
    monkeypatch.setattr(neg, "MANIFEST_FP", fingerprint_of(plan))
    monkeypatch.setattr(neg, "MANIFEST_DATASET", "fixture@version")

    weights = workspace / "fixture.pt"
    weights.write_bytes(b"synthetic")
    entry = SimpleNamespace(weights=weights)
    target = SimpleNamespace(model=entry, version=SimpleNamespace(dataset="fixture"))
    identity = {
        "schema": board_masks.SCHEMA,
        "model": "fixture-model",
        "dataset": "fixture@version",
        "dataset_fp": "dataset-fp",
        "raw_fp": "raw-fp",
        "split_fp": "split-fp",
        "weights_sha256": hash_file(weights),
        "imgsz": 320,
    }

    def gate(model, *, part):
        assert model == "fixture-model" and part == "val"
        return target

    def source(item):
        assert item is target
        return None, {**identity, "weights_sha256": hash_file(weights)}

    monkeypatch.setattr(neg, "check_gate", gate)
    monkeypatch.setattr(board_masks, "_source", source)
    params = {
        "conf": 0.1,
        "iou": 0.65,
        "max_det": 17,
        "batch": 1,
        "imgsz": 320,
        "rect": True,
        "device": "cpu",
    }
    with start_run(board_masks.STAGE, dataset="fixture") as run:
        frozen = {
            **identity,
            "ref": run.ref,
            "thresholds_from": run.ref,
            "part": "val",
            "device": "cpu",
            "threshold": 0.6,
            "retina_masks": True,
            "half": False,
            "simulated": False,
            "operator": ">=",
            "params": params,
            "sweep": [{"positive_images": 1, "threshold": 0.6, "global_iou": 0.8}],
        }
        write_json(run.path("metrics.json"), frozen)
        run.summary.update(
            part="val", threshold=0.6, metrics_sha256=hash_file(run.path("metrics.json"))
        )
    calls = []

    def predict(image):
        calls.append(image.name)
        mask = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
        return {
            "01_001": [("board", 0.6, mask), ("board", 0.7, np.roll(mask, 1, axis=1))],
            "01_002": [("board", 0.59, mask)],
            "02_001": [],
        }[image.stem]

    runner = SimpleNamespace(predict_masks=predict, mask_device="cpu")

    def load(item, **kwargs):
        assert item is entry and kwargs == params
        return runner

    monkeypatch.setattr(neg, "load_predictor", load)

    def evaluate():
        return neg.evaluate_board_negatives("fixture-model", calibration=run.ref)

    return SimpleNamespace(
        evaluate=evaluate,
        calls=calls,
        config=config,
        images=images,
        weights=weights,
        val=run,
        runner=runner,
        frozen=frozen,
    )


def test_frozen_union_and_isolation(fixture):
    before = fingerprint_folder(fixture.val.dir)
    report = fixture.evaluate()
    assert fixture.calls == ["01_001.jpg", "01_002.jpg", "02_001.jpg"]
    assert report["threshold"] == 0.6 and report["thresholds_from"] == fixture.val.ref
    assert report["part"] == "external-negatives" and "sweep" not in report
    assert "global_iou" not in report and "empty_fp_rate" not in report
    assert report["images"] == 3 and report["empty_false_positives"] == 1
    assert report["false_positive_pixels"] == 3
    assert report["matches"]["01"]["images"] == 2
    assert report["matches"]["02"]["empty_false_positives"] == 0
    assert fingerprint_folder(fixture.val.dir) == before
    assert len(list_runs(stage=board_masks.STAGE)) == 1
    root = runs_dir() / report["ref"]
    run = read_json(root / "run.json")
    assert run["stage"] == "mask-negatives" and run["status"] == "succeeded"
    assert run["inputs"]["calibration"] == fixture.val.ref
    assert run["inputs"]["calibration_fp"] == fingerprint_of(fixture.frozen)
    assert run["inputs"]["manifest_fp"] == fingerprint_of(read_json(root / "manifest.json"))
    assert run["summary"]["metrics_sha256"] == hash_file(root / "metrics.json")
    assert report["predictions_sha256"] == hash_file(root / "predictions.jsonl")
    rows = read_jsonl(root / "predictions.jsonl")
    assert [row["predicted_pixels"] for row in rows] == [3, 0, 0]
    for row in rows:
        mask = root / "masks" / f"{row['stem']}.png"
        assert hash_file(mask) == row["mask_sha256"]
        with Image.open(mask) as im:
            assert int(np.asarray(im).sum()) == row["predicted_pixels"] * 255
    with pytest.raises(ConfigError, match="掩膜验证"):
        neg.evaluate_board_negatives("fixture-model", calibration=report["ref"])


@pytest.mark.parametrize("change", ["image", "manifest", "weights", "calibration", "operator"])
def test_reject_drift_before_prediction(fixture, change):
    if change == "image":
        (fixture.images / "02_001.jpg").write_bytes(b"changed")
    elif change == "manifest":
        config = read_yaml(fixture.config)
        config["frames"][1]["scene"] = "changed"
        write_yaml(fixture.config, config)
    elif change == "weights":
        fixture.weights.write_bytes(b"changed")
    else:
        metrics = fixture.val.path("metrics.json")
        write_json(metrics, {**fixture.frozen, "operator": ">"})
        if change == "operator":
            meta = read_json(fixture.val.path("run.json"))
            meta["summary"]["metrics_sha256"] = hash_file(metrics)
            write_json(fixture.val.path("run.json"), meta)
    with pytest.raises(ConfigError):
        fixture.evaluate()
    assert not fixture.calls and not list_runs(stage=neg.STAGE)


@pytest.mark.parametrize("change", ["device", "weights", "image"])
def test_failed_run_is_not_a_result(fixture, change):
    original = fixture.runner.predict_masks

    def altered(image):
        rows = original(image)
        if change == "device":
            fixture.runner.mask_device = "changed"
        elif change == "weights":
            fixture.weights.write_bytes(b"changed")
        else:
            image.write_bytes(b"changed")
        return rows

    fixture.runner.predict_masks = altered
    with pytest.raises(ConfigError):
        fixture.evaluate()
    (record,) = list_runs(stage=neg.STAGE)
    assert record["status"] == "failed" and not record["summary"]
    assert not (runs_dir() / record["ref"] / "metrics.json").exists()


def test_cli_has_no_override(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_board_negatives import main

    cli = CliRunner()
    assert cli.invoke(main, ["model"]).exit_code == 2
    for option in ("--threshold", "--nms-iou", "--part", "--device", "--max-det"):
        assert cli.invoke(main, ["model", "--calibration", "val", option, "0"]).exit_code == 2


@pytest.mark.parametrize("flip", [False, True])
def test_dense_negatives_only_use_frozen_pixel_threshold(fixture, monkeypatch, flip):
    monkeypatch.setattr(board_masks, "_probability_model", lambda identity: True)
    params = {"device": "cpu", "imgsz": 320, **({"hflip": True} if flip else {})}
    metrics = fixture.val.path("metrics.json")
    write_json(metrics, {**fixture.frozen, "params": params, "retina_masks": False})
    info = read_json(fixture.val.path("run.json"))
    info["summary"]["metrics_sha256"] = hash_file(metrics)
    write_json(fixture.val.path("run.json"), info)

    def load(entry, **kwargs):
        assert kwargs == params
        return SimpleNamespace(
            mask_device="cpu",
            predict_probabilities=lambda path: np.full(
                (2, 4), 0.6 if path.stem == "01_002" else 0.59, np.float32
            ),
        )

    monkeypatch.setattr(neg, "load_predictor", load)
    report = fixture.evaluate()
    assert report["retina_masks"] is False and report["params"] == params
    assert report["false_positive_pixels"] == 8
    assert report["empty_false_positives"] == 1
