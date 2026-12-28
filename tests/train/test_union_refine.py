"""配方、父权重身份和隔离训练。仅用临时工作区及本地安装包中的空结构。"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_yaml, write_json, write_yaml
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import run_dir
from pitchside_ads.models.board_union import ARCH, PHASE_ARCH, build_network, load_network
from pitchside_ads.models.card import ModelCard, write_card
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers import board_union
from pitchside_ads.train.trainers.board_union_refine import (
    PARENT_BEST,
    REFINE_DEFAULTS,
    refinement_issues,
    source_args,
)

REF = "football-board-sn/train/20261226-123456-01cd"
SHA = "f" * 64


def _make(sha=SHA, parent=REF):
    recipe = read_yaml(
        Path(__file__).resolve().parents[2] / "configs/train/football-board-sn-refine.yaml"
    )
    name = recipe["trainer"]["name"]
    assert TRAINERS.entry(name).meta["temporary_train_val"]
    assert TRAINERS.entry(name).meta["predictor"] == "board-union"
    params = recipe["trainer"]["params"] | {"parent": parent, "parent_sha256": sha}
    checked = TRAINERS.check_params(name, params, where="unit")
    trainer = TRAINERS.get(name)(**checked)
    assert recipe["framework"] == trainer.defaults()
    return trainer


@pytest.mark.parametrize(
    ("parent", "sha"),
    [
        ("", SHA),
        ("../../bad/train/20261226-123456-01cd", SHA),
        (REF.replace("train", "eval"), SHA),
        (REF, "z" * 64),
        (REF, "d" * 63),
        (REF, ""),
    ],
)
def test_no_implicit_parent(parent, sha):
    with pytest.raises(ConfigError, match="父"):
        _make(sha, parent)


@pytest.mark.parametrize(
    "fields",
    [
        {"degrees": True},
        {"degrees": -1},
        {"degrees": 180.01},
        {"fragment_gain": float("inf")},
        {"background_gain": -1},
        {"phase": 0},
        {"unknown": 1},
        {"edge_gain": 1.0},
        {"imgsz": 5},
    ],
)
def test_refine_arguments(fields):
    assert not refinement_issues(REFINE_DEFAULTS)
    assert refinement_issues(REFINE_DEFAULTS | fields)


def _fake_parent(tmp_path, *, real=False):
    trainer = _make()
    folder = run_dir("train", REF.split("/")[-1], "football-board-sn")
    path = folder / PARENT_BEST
    assert path == trainer.input_files()["parent"]
    path.parent.mkdir(parents=True)
    pretrained = trainer.input_files()["pretrained"]
    pretrained.write_bytes(b"synthetic")
    dataset = "football-board-sn@unit"
    previous = source_args(trainer.model, 42)
    if real:
        import torch

        torch.save(
            dict(
                model=build_network().state_dict(),
                arch=ARCH,
                args=previous,
                task="segment",
                classes=["board"],
            ),
            path,
        )
    else:
        path.write_bytes(b"sample")
    write_json(
        folder / "run.json",
        {
            "ref": REF,
            "status": "succeeded",
            "error": None,
            "code": {"dirty": False},
            "mlflow_run": "unit",
            "summary": {"trainer": "board-union", "tracking": "finished", "weights": PARENT_BEST},
            "inputs": {
                "dataset": dataset,
                "dataset_fp": "fp",
                "pretrained_sha256": hash_file(pretrained),
            },
        },
    )
    write_yaml(
        folder / "config.yaml",
        {
            "dataset": dataset,
            "trainer": {"name": "board-union", "params": {"model": trainer.model}},
            "framework": board_union.DEFAULTS,
        },
    )
    write_card(
        folder,
        ModelCard(
            ref=REF,
            display_name="unit",
            arch=ARCH,
            task="segment",
            classes=["board"],
            imgsz=960,
            dataset=dataset,
            dataset_fp="fp",
            metrics={},
            weights={"best": PARENT_BEST},
            mlflow_run="unit",
            predictor="board-union",
        ),
    )
    data = tmp_path / "data.yaml"
    data.write_text("{}", encoding="utf-8")
    version = SimpleNamespace(
        dataset="football-board-sn", version="unit", info={"fingerprints": {"dataset": "fp"}}
    )
    args = trainer.defaults() | dict(
        device="cpu", amp="fp32", imgsz=64, batch=2, epochs=2, warmup_epochs=1
    )
    job = SimpleNamespace(
        task="segment", classes=("board",), data_yaml=data, version=version, framework=args
    )
    return _make(hash_file(path)), job


def test_parent_integrity_seed_and_version(tmp_path, workspace):
    pytest.importorskip("torch")
    trainer, job = _fake_parent(tmp_path)
    assert trainer.preflight(job) == []
    assert all(p.is_file() for p in trainer.input_files().values())
    job.framework["seed"] = 137
    assert trainer.preflight(job)
    job.framework["seed"] = 42
    job.version.version = "other"
    assert trainer.preflight(job)
    job.version.version = "unit"
    assert not trainer.preflight(job)
    parent = trainer.input_files()["parent"]
    parent.write_bytes(b"modified")
    assert trainer.preflight(job)
    with pytest.raises(ConfigError, match="变化"):
        trainer.initialize(trainer.arguments(job))


@pytest.mark.parametrize("phase", [False, True])
def test_finetune_restarts_ema_and_roundtrips_registered_model(
    tmp_path, workspace, monkeypatch, phase
):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("cv2")
    trainer, job = _fake_parent(tmp_path, real=True)
    job.framework.update(phase=phase, fragment_gain=2.0, background_gain=4.0, degrees=6.0)
    original, _ = load_network(trainer.input_files()["parent"], "cpu")
    migrated, _, _ = trainer.initialize(trainer.arguments(job))
    assert migrated.training and all(p.requires_grad for p in migrated.parameters())
    data = torch.rand(2, 3, 64, 64)
    torch.testing.assert_close(migrated.eval()(data), original(data), rtol=2e-5, atol=2e-6)
    observed = []

    def frames(source, part, imgsz):
        assert source is job and imgsz == 64 and part in ("train", "val")
        observed.append(part)
        image = np.zeros((64, 64, 3), np.uint8)
        image[8:32, 8:32] = 255
        return [(image, (image[:, :, 0] > 0).astype(np.uint8))] * 2

    monkeypatch.setattr(board_union, "load_frames", frames)
    out = tmp_path / "run"
    out.mkdir()
    rows = []
    result = trainer.train(job, out, rows.append)
    assert observed == ["train", "val"] and len(rows) == 2
    assert result.arch == (PHASE_ARCH if phase else ARCH)
    doc = read_json(out / "union.json")
    assert doc["refinement"]["steps"] == doc["updates"] == 2
    assert doc["refinement"]["fragment_steps"] > 0 and doc["refinement"]["background_pixels"] > 0
    assert doc["parameters"] == 6086865 + 75 * phase
    saved, args = load_network(result.weights, "cpu", expected_arch=result.arch)
    assert trainer.arguments(job) == args == read_yaml(out / "args.yaml")
    assert args["parent_sha256"] == hash_file(trainer.input_files()["parent"])
    assert not torch.equal(next(saved.encoder.parameters()), next(original.encoder.parameters()))
