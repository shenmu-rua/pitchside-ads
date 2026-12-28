"""并集训练器经过注册表和真实 CPU 前反向，数据全部由测试生成。"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_csv, read_json, read_yaml
from pitchside_ads.models.board_union import ARCH, build_network, load_network
from pitchside_ads.train.metrics import append_epoch, read_metrics
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers import board_union as union


def _trainer():
    recipe = read_yaml(
        Path(__file__).resolve().parents[2] / "configs/train/football-board-sn-union.yaml"
    )
    name = recipe["trainer"]["name"]
    assert TRAINERS.entry(name).meta["predictor"] == name
    args = TRAINERS.check_params(name, recipe["trainer"]["params"], where="test")
    trainer = TRAINERS.get(name)(**args)
    assert trainer.defaults() == recipe["framework"]
    return trainer


def test_explicit_device_and_architecture(tmp_path, workspace):
    trainer = _trainer()
    assert not union._issues(trainer.defaults())
    with pytest.raises(ConfigError):
        type(trainer)(model="../weights.pt")
    job = SimpleNamespace(
        data_yaml=tmp_path / "missing.yaml",
        task="detect",
        classes=("board",),
        framework=trainer.defaults(),
    )
    errors = trainer.preflight(job)
    assert len(errors) == 3
    assert all(p.is_file() for k, p in trainer.input_files().items() if k != "pretrained")


@pytest.mark.parametrize(
    "values",
    [
        {"extra": 1},
        {"imgsz": 32},
        {"batch": True},
        {"epochs": 3},
        {"lr": float("nan")},
        {"encoder_lr": 0},
        {"workers": 2},
        {"amp": True},
        {"seed": -1},
        {"device": "0,1"},
        {"device": "cpu"},
        {"edge_gain": -1},
        {"radius_px": 0},
        {"ema_decay": 1},
        {"grad_clip": 0},
        {"min_lr_ratio": 1.1},
        {"deterministic": False},
    ],
)
def test_refuse_bad_hyperparameters(values):
    assert union._issues({**_trainer().defaults(), **values})


def test_one_pass_per_frame_and_raw_pixel_aggregation():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    x = np.zeros((2, 2, 3), np.uint8)
    positive = np.array([[1, 1], [0, 1]], np.uint8)
    empty = np.zeros((2, 2), np.uint8)
    examples = [(x, positive), (x, empty)]

    def predict(images):
        assert len(images) == 2
        return torch.tensor([[[0, 1], [-1, -1]], [[-1, -1], [0, -1]]])

    result = union._validate(predict, examples, 2, torch.device("cpu"))
    assert result == {"union_iou": 0.5, "pixel_precision": 2 / 3, "pixel_recall": 2 / 3}
    with pytest.raises(ConfigError, match="前景"):
        union._validate(predict, [examples[1], examples[1]], 2, torch.device("cpu"))


def test_cpu_training_replay_has_identical_epochs_and_tensors(tmp_path, workspace, monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("ultralytics")
    trainer = _trainer()
    trainer.input_files()["pretrained"].write_bytes(b"offline")
    path = tmp_path / "data.yaml"
    path.write_text("{}", encoding="utf-8")
    args = {
        **trainer.defaults(),
        "device": "cpu",
        "amp": "fp32",
        "warmup_epochs": 1,
        "epochs": 2,
        "batch": 2,
        "imgsz": 64,
        "edge_gain": 1.0,
    }
    job = SimpleNamespace(task="segment", classes=("board",), data_yaml=path, framework=args)
    partitions = []

    def frames(source, part, imgsz):
        assert source is job and imgsz == 64
        partitions.append(part)
        rng = np.random.default_rng(72)
        items = []
        for i in range(3 if part == "train" else 2):
            x = rng.integers(0, 255, (64, 64, 3), np.uint8)
            y = np.zeros((64, 64), np.uint8)
            y[5 + i : 15 + i, 11:51] = 1
            items.append((x, y))
        return items

    monkeypatch.setattr(union, "load_frames", frames)
    monkeypatch.setattr(union, "build_network", lambda path: build_network())
    old = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    previous = torch.are_deterministic_algorithms_enabled()
    for i in range(2):
        out = tmp_path / f"framework-{i}"
        out.mkdir()
        torch_state = torch.random.get_rng_state()
        result = trainer.train(
            job, out, lambda row, dest=out: append_epoch(dest / "metrics.csv", row)
        )
        assert torch.equal(torch.random.get_rng_state(), torch_state)
        assert result.arch == ARCH and result.task == "segment" and result.imgsz == 64
        report = read_json(out / "union.json")
        assert report["updates"] == 4 and report["best"]["metrics"] == result.metrics
        assert report["shape"] == [64, 64]
        assert report["peak_allocated_bytes"] is None
        raw = read_csv(out / "results.csv")
        assert len(raw) == 2
        assert result.metrics["union_iou"] == max(float(r["union_iou"]) for r in raw)
        table = read_metrics(out / "metrics.csv")
        for row in table:
            assert row["mask_mAP50"] is None and row["mAP50"] is None
            assert all(row[k] is not None for k in union.VAL_METRICS + union.TRAIN_METRICS)
            row.pop("seconds")
        net, stored = load_network(result.weights, "cpu")
        assert torch.equal(torch.random.get_rng_state(), torch_state)
        assert stored == read_yaml(out / "args.yaml")
        if i == 0:
            previous_table = table
            previous_model = net.state_dict()
        else:
            assert table == previous_table
            for name, value in net.state_dict().items():
                assert torch.equal(value, previous_model[name]), name
    assert partitions == ["train", "val"] * 2
    assert torch.are_deterministic_algorithms_enabled() == previous
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == old
