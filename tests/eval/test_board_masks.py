"""4×2 的索引图与已知预测。真实走版本、模型卡、注册表和运行记录，不导入训练框架。"""

import importlib.machinery
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, write_json, write_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, hash_file
from pitchside_ads.common.paths import dataset_config_path, raw_source_dir, runs_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.data.core.fingerprints import processed_fingerprint, raw_fingerprint
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.data.core.version import write_version
from pitchside_ads.eval.board_masks import _best, _metrics, _score_frame, evaluate_board_masks
from pitchside_ads.eval.gate import GateError
from pitchside_ads.models.card import ModelCard, read_card, write_card


def test_unions_do_not_double_count_and_empty_is_not_perfect():
    truth = np.array([[True, True, False]])
    high = ("board", 0.85, np.array([[1, 0, 0]], dtype=np.uint8))
    low = ("board", 0.5, np.array([[1, 1, 1]], dtype=np.uint8))
    levels, rows = _score_frame(truth, [high, low], [0.5, 0.6, 0.9])
    assert levels.tolist() == [[2, 1, 1]]
    assert [r["iou"] for r in rows] == [2 / 3, 0.5, 0.0]
    assert _metrics(rows)["empty_fp_rate"] is None
    assert _metrics(rows)["missed_positive_images"] == 1
    _, empty = _score_frame(np.zeros_like(truth), [], [0.5])
    metrics = _metrics(empty)
    assert metrics["global_iou"] is None and metrics["mean_positive_iou"] is None
    assert metrics["empty_fp_rate"] == 0
    with pytest.raises(ConfigError, match="正帧"):
        _best([metrics])
    with pytest.raises(ConfigError, match="原图"):
        _score_frame(truth, [("board", 0.8, np.ones((1, 2)))], [0.5])


def test_histogram_matches_direct_union():
    rng = np.random.default_rng(931)
    truth = rng.random((37, 61)) < 0.35
    thresholds = [k / 256 for k in range(1, 256)]
    instances = [
        ("board", float(t), rng.random(truth.shape) < 0.12) for t in (0.0, 0.8, 1.0, 0.5, 0.2, 0.52)
    ]
    _, rows = _score_frame(truth, instances, thresholds)
    for t, row in zip(thresholds, rows, strict=True):
        prediction = np.logical_or.reduce([m for _, score, m in instances if score >= t])
        assert row["intersection"] == (truth & prediction).sum()
        assert row["union"] == (truth | prediction).sum()


@pytest.fixture
def boards(workspace, monkeypatch):
    dataset = "board-fixture"
    settings = {
        "classes": ["board"],
        "task": "segment",
        "source": {"format": "soccernet_board"},
        "split": {"method": "preset"},
    }
    write_yaml(
        dataset_config_path(dataset),
        {**settings, "name": dataset, "source": {**settings["source"], "dir": "official"}},
    )
    raw = raw_source_dir("official")
    parts = {
        "train/000.png": "train",
        "valid/000.png": "val",
        "valid/001.png": "val",
        "test/000.png": "test",
        "test/001.png": "test",
    }
    samples = []
    for sid in parts:
        positive = sid.endswith("000.png")
        samples.append(Sample(sid, 4, 2, "labeled" if positive else "no_objects"))
        path = raw / "labels" / sid
        path.parent.mkdir(parents=True, exist_ok=True)
        mask = Image.new("P", (4, 2))
        mask.putpalette([0, 0, 0, 100, 10, 20, 5, 25, 45, 55, 10, 135])
        if positive:
            mask.putdata([1, 1, 2, 3, 0, 0, 0, 0])
        mask.save(path)

    raw_fp = raw_fingerprint(raw)
    fps = {"raw": raw_fp}

    def export(folder):
        for sid, part in parts.items():
            path = folder / part / "images" / sid
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 2)).save(path)
        write_json(folder.parent / "quality.json", {})
        fps["quality"] = hash_file(folder.parent / "quality.json")

    version, _ = write_version(
        dataset,
        processed_fingerprint(raw_fp, settings, 3),
        samples=samples,
        split=Split("preset", {}, parts),
        info={
            "pipeline_version": 3,
            "settings": settings,
            "fingerprints": fps,
            "export": {"data_yaml": "export/data.yaml"},
        },
        build_export=export,
    )
    with start_run("train", dataset=dataset) as run:
        run.path("best.pt").write_bytes(b"fixture")
        card = ModelCard(
            ref=run.ref,
            display_name="board",
            arch="fixture",
            task="segment",
            classes=["board"],
            imgsz=320,
            dataset=f"{dataset}@{version.version}",
            dataset_fp=version.info["fingerprints"]["dataset"],
            metrics={},
            weights={"best": "best.pt", "md5": hash_file(run.path("best.pt"), "md5")},
            predictor="ultralytics",
            thresholds={"board": 0.12},
        )
        run.add_input("dataset", card.dataset)
        run.add_input("dataset_fp", card.dataset_fp)
        write_card(run.dir, card)

    calls = []

    class Boxes:
        def __init__(self, scores):
            self.conf = SimpleNamespace(device="cpu", tolist=lambda: scores)
            self.cls = np.zeros(len(scores))

        def __len__(self):
            return len(self.cls)

    class Masks:
        def __init__(self, indices):
            self.data = np.zeros((len(indices), 2, 4), dtype=np.uint8)
            for plane, ids in zip(self.data, indices, strict=True):
                plane.flat[ids] = 1
            self.shape = self.data.shape

        def cpu(self):
            return self

        def numpy(self):
            return self

    class YOLO:
        task = "segment"

        def __init__(self, path):
            self.names = {0: "board"}
            assert Path(path) == run.path("best.pt")

        def predict(self, source, **kwargs):
            sid = "/".join(Path(source).parts[-2:])
            calls.append((sid, kwargs))
            scores, pixels = {
                "valid/000.png": ([0.8, 0.3], [[0, 1], [1, 2]]),
                "valid/001.png": ([], []),
                "test/000.png": ([0.8, 0.3], [[0, 4], [1, 2]]),
                "test/001.png": ([0.9], [[0]]),
            }[sid]
            return [
                SimpleNamespace(
                    boxes=Boxes(scores),
                    masks=Masks(pixels) if pixels else None,
                    orig_shape=(2, 4),
                )
            ]

    module = ModuleType("ultralytics")
    module.__spec__ = importlib.machinery.ModuleSpec("ultralytics", None)
    module.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return SimpleNamespace(card=card, root=run.dir, raw=raw, calls=calls, backend=YOLO)


def test_validation_once_per_frame_and_frozen_test(boards):
    val = evaluate_board_masks(boards.card.ref, thresholds=[0.2, 0.9, 0.8, 0.5], device="cpu")
    assert [sid for sid, _ in boards.calls] == ["valid/000.png", "valid/001.png"]
    assert [r["global_iou"] for r in val["sweep"]] == [2 / 3, 1, 1, 0]
    assert val["threshold"] == 0.8
    assert val["scenes"]["board+net+occlusion"]["worst_image"] == "valid/000.png"
    assert boards.calls[0][1]["retina_masks"] is True
    test = evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    assert [sid for sid, _ in boards.calls[2:]] == ["test/000.png", "test/001.png"]
    assert all(args == boards.calls[0][1] for _, args in boards.calls)
    assert test["thresholds_from"] == val["ref"] and "sweep" not in test
    assert test["threshold"] == 0.8 and test["thresholds"] == [0.8]
    assert test["global_iou"] == 1 / 4 and test["mean_positive_iou"] == 1 / 3
    assert test["empty_fp_rate"] == 1
    root = runs_dir() / test["ref"]
    assert read_json(root / "run.json")["inputs"]["calibration"] == val["ref"]
    assert [r["iou"] for r in read_jsonl(root / "predictions.jsonl")] == [1 / 3, 0]
    with Image.open(root / "masks/test/000.png") as image:
        assert np.asarray(image).tolist() == [[255, 0, 0, 0], [255, 0, 0, 0]]
    assert read_card(boards.root) == boards.card
    with pytest.raises(ConfigError, match="掩膜验证"):
        evaluate_board_masks(boards.card.ref, part="test", calibration=test["ref"])


@pytest.mark.parametrize("file", ["predictions.jsonl", "masks/valid/000.png"])
def test_refuse_modified_calibration_evidence(boards, file):
    val = evaluate_board_masks(boards.card.ref, thresholds=[0.5, 0.8])
    folder = runs_dir() / val["ref"]
    assert val["predictions_sha256"] == hash_file(folder / "predictions.jsonl")
    assert val["masks_fp"] == fingerprint_folder(folder / "masks")
    (folder / file).write_bytes(b"changed")
    with pytest.raises(ConfigError, match="逐帧预测或掩膜"):
        evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    assert len(boards.calls) == 2


def test_tampered_calibration_and_weight_changes_are_refused(boards):
    val = evaluate_board_masks(boards.card.ref, thresholds=[0.5, 0.8])
    replacement = boards.root / "best.pt"
    replacement.write_bytes(b"new weights")
    with pytest.raises(GateError):
        evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    boards.card.weights["md5"] = hash_file(replacement, "md5")
    write_card(boards.root, boards.card)
    with pytest.raises(ConfigError, match="校准记录"):
        evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    write_json(runs_dir() / val["ref"] / "metrics.json", {**val, "threshold": 0.1})
    with pytest.raises(ConfigError, match="结果完整"):
        evaluate_board_masks(boards.card.ref, part="test", calibration=val["ref"])
    assert len(boards.calls) == 2


def test_no_simulated_data_or_raw_drift(boards):
    boards.card.simulated = True
    write_card(boards.root, boards.card)
    with pytest.raises(ConfigError, match="真实"):
        evaluate_board_masks(boards.card.ref, thresholds=[0.5])
    boards.card.simulated = False
    write_card(boards.root, boards.card)
    boards.backend.task = "detect"
    with pytest.raises(PitchsideError, match="segment"):
        evaluate_board_masks(boards.card.ref, thresholds=[0.5])
    (boards.raw / "labels/valid/001.png").write_bytes(b"changed")
    with pytest.raises(ConfigError, match="原始数据指纹"):
        evaluate_board_masks(boards.card.ref, thresholds=[0.5])
    assert not boards.calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"part": "train", "thresholds": [0.5]},
        {"part": "test"},
        {"part": "test", "calibration": "bad", "nms_iou": 0.7},
        {"part": "test", "calibration": "bad", "thresholds": [0.9]},
        {"thresholds": [float("nan")]},
        {"thresholds": [0.5], "max_det": 0},
        {"calibration": "bad", "thresholds": [0.4]},
    ],
)
def test_invalid_evaluation_cannot_start(kwargs):
    with pytest.raises(ConfigError):
        evaluate_board_masks("unused", **kwargs)


def test_float_pixels_match_direct_thresholds():
    from pitchside_ads.eval.board_masks import _score_probabilities

    truth = np.array([[False, True, True, False]])
    field = np.array([[0, 0.7, 0.85, 1]], dtype=np.float32)
    grid = [0.05, 0.7, 0.75, 0.95]
    levels, rows = _score_probabilities(truth, field, grid)
    assert levels.tolist() == [[0, 2, 3, 4]]
    for t, row in zip(grid, rows, strict=True):
        pred = field >= t
        assert row["intersection"] == int((truth & pred).sum())
        assert row["union"] == int((truth | pred).sum())
    for bad in (field.T, field.astype(np.uint8), field + np.nan, field - 1, field + 0.25):
        with pytest.raises(ConfigError, match="概率图"):
            _score_probabilities(truth, bad, grid)


def test_bad_calibration_does_not_request_test_samples(boards, monkeypatch):
    from pitchside_ads.eval import board_masks

    gate = board_masks.check_gate
    requested = []

    def record(model, *, part):
        requested.append(part)
        return gate(model, part=part)

    monkeypatch.setattr(board_masks, "check_gate", record)
    with pytest.raises(ConfigError, match="掩膜验证"):
        evaluate_board_masks(boards.card.ref, part="test", calibration=boards.card.ref)
    assert requested == ["val"] and not boards.calls


@pytest.mark.parametrize("bad", [1, "true", 0, {}, []])
def test_invalid_mirror_option_precedes_dataset_lookup(bad):
    with pytest.raises(ConfigError, match="镜像"):
        evaluate_board_masks("unused", thresholds=[0.5], hflip=bad)


def test_instances_cannot_average_class_confidence_as_probability(boards):
    with pytest.raises(ConfigError, match="镜像"):
        evaluate_board_masks(boards.card.ref, thresholds=[0.5], hflip=True)
    assert not boards.calls


@pytest.mark.parametrize(
    "part,flag,expected", [("val", [], None), ("val", ["--hflip"], True), ("test", [], None)]
)
def test_mirror_cli_preserves_omitted_flag(monkeypatch, part, flag, expected):
    from runpy import run_path

    from click.testing import CliRunner

    cmd = run_path(
        str(Path(__file__).resolve().parents[2] / "scripts" / "evaluate_board_masks.py")
    )["main"]
    seen = []

    def stop(model, **kwargs):
        seen.append(kwargs["hflip"])
        raise ConfigError("synthetic")

    monkeypatch.setitem(cmd.callback.__globals__, "evaluate_board_masks", stop)
    result = CliRunner().invoke(cmd, ["model", "--part", part, *flag])
    assert result.exit_code == 1 and seen == [expected]
