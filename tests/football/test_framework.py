from dataclasses import replace
from pathlib import Path
from shutil import copytree

import pytest
from PIL import Image

from pitchside_ads.cli.registry_cmd import load_table
from pitchside_ads.common.errors import NotRegisteredError
from pitchside_ads.data.convert.export import export_training
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.pipeline import settings_of
from pitchside_ads.football.contracts import Exposure
from pitchside_ads.football.registry import STAGES
from pitchside_ads.infer.config import load_infer_config
from pitchside_ads.train.recipe import load_recipe


def test_extension_contract():
    assert load_table("football") is STAGES
    with pytest.raises(NotRegisteredError):
        STAGES.get("does-not-exist")
    assert Exposure("a", "brand", 0, 100, "frame", "v1").end_ms == 100
    with pytest.raises(ValueError):
        Exposure("a", "brand", 10, 10, "frame", "v1")


@pytest.mark.parametrize(
    ("name", "task"), [("football-board", "segment"), ("football-logo", "obb")]
)
def test_recipe(workspace, name, task):
    copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    cfg = load_dataset_config(name)
    assert cfg.task == task
    assert settings_of(cfg) != settings_of(replace(cfg, task="detect"))
    assert cfg.split.method == "group"
    recipe = load_recipe(name)
    assert recipe.mlflow and recipe.dataset.name == name
    assert load_infer_config("football-board").pipeline.mode == "offline"


@pytest.mark.parametrize("task", ["segment", "obb"])
def test_training_export_retains_corners(tmp_path, task):
    Image.new("RGB", (100, 100)).save(tmp_path / "test.png")
    obj = Obj("board", Box(10, 20, 90, 40), polygons=((10, 20, 90, 20, 90, 40, 10, 40),))
    sample = Sample("test.png", 100, 100, "labeled", (obj,))
    out = tmp_path / "out"
    export_training(
        [sample],
        Split("manual", {}, {sample.id: "train"}),
        out,
        classes=("board",),
        images=tmp_path,
        task=task,
    )
    values = (out / "train/labels/test.txt").read_text().split()
    assert list(map(float, values)) == pytest.approx([0, 0.1, 0.2, 0.9, 0.2, 0.9, 0.4, 0.1, 0.4])


def test_demo_labels():
    from pitchside_ads.models.predictors.demo import _label_box

    assert _label_box("0 0.1 0.2 0.9 0.2 0.9 0.4 0.1 0.4", 100, 100) == pytest.approx(
        (0, 10, 20, 80, 20)
    )
    with pytest.raises(ValueError):
        _label_box("0 0.1 0.2", 100, 100)
