"""语义组只读取启用的文件，沿用并集训练流程、损失与真实参数计数。"""

from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.models import dino_features
from pitchside_ads.train.recipe import load_recipe
from pitchside_ads.train.registry import TRAINERS
from pitchside_ads.train.trainers import board_union
from pitchside_ads.train.trainers import board_union_context as ctx


def test_context_registry_and_recipe():
    recipe = load_recipe("football-board-sn-context")
    assert recipe.trainer == "board-context"
    entry = TRAINERS.entry(recipe.trainer)
    assert entry.meta["evidence"] == "board_context" and entry.meta["temporary_train_val"]
    assert entry.meta["predictor"] == "board-context"
    trainer = entry.obj(**recipe.trainer_params)
    assert trainer.defaults() == recipe.to_dict()["framework"]
    assert trainer.check_framework(trainer.defaults()) == []
    assert set(trainer.input_files()) == set(board_union.BoardUnionTrainer().input_files()) | {
        "context_model",
        "context_train",
        "context_features",
    }
    assert not trainer.fusion
    with pytest.raises(ConfigError):
        entry.obj(fusion=1)


@pytest.mark.parametrize(
    "key,value",
    [
        ("phase", False),
        ("phase", 1),
        ("degrees", float("nan")),
        ("degrees", 181),
        ("degrees", -1),
        ("edge_gain", 1),
        ("epochs", 0),
        ("other", False),
    ],
)
def test_context_invalid_config(key, value):
    trainer = TRAINERS.get("board-context")()
    assert trainer.check_framework({**trainer.defaults(), key: value})


def test_semantic_file_is_checked_and_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(ctx, "pretrained_dir", lambda: tmp_path)
    monkeypatch.setattr(board_union, "pretrained_dir", lambda: tmp_path)
    monkeypatch.setattr(board_union, "_device", lambda _: None)
    (tmp_path / "yolo11s-seg.pt").touch()
    trainer = TRAINERS.get("board-context")(fusion=True)
    y = tmp_path / "dataset.yaml"
    y.touch()
    job = SimpleNamespace(
        framework={**trainer.defaults(), "phase": False, "imgsz": 960},
        data_yaml=y,
        classes=("board",),
        task="segment",
    )
    assert trainer.preflight(job) == ["缺少 models/pretrained/dinov2-small.bin"]
    file = trainer.input_files()["semantic"]
    file.write_bytes(b"incorrect")
    assert "SHA-256" in trainer.preflight(job)[0]
    assert trainer.arguments(job)["semantic_sha256"] == dino_features.SHA256
    assert trainer.arguments(job)["fusion"] is True


@pytest.mark.parametrize("fusion,phase", [(True, False), (True, True), (False, True)])
def test_context_supervision_counts(fusion, phase):
    torch = pytest.importorskip("torch")
    network = torch.nn.Linear(3, 2)
    network.bias.requires_grad_(False)
    trainer = TRAINERS.get("board-context")(fusion=fusion)
    job = SimpleNamespace(framework={**trainer.defaults(), "phase": phase})
    args = trainer.arguments(job)
    objective = ctx.ContextObjective(args, network)
    h, w = (864, 1536) if phase else (544, 960)
    assert objective.prepare(SimpleNamespace(shape=(2, h, w)), "cpu") is None
    shape = [504, 896] if phase else [476, 840]
    assert objective.evidence()["context"] == {
        "steps": 1,
        "trainable": 6,
        "frozen": 2,
        "semantic_shape": shape if fusion else None,
        "semantic_sha256": dino_features.SHA256 if fusion else None,
    }
    logits = torch.randn(2, 12, 8, requires_grad=True)
    target = (logits.detach() > 0).float()
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            objective.loss(logits, target, None),
            board_union.UnionObjective(args).loss(logits, target, None),
            strict=True,
        )
    )
