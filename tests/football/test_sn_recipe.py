"""固定版本的真实足球训练配方。"""

from pathlib import Path
from shutil import copytree

from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.train.recipe import load_recipe


def test_real_recipe_matches_published_data(workspace):
    copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    name = "football-board-sn"
    recipe = load_recipe(name)
    config = load_dataset_config(name)
    assert recipe.dataset.name == name and recipe.dataset.version == "f0ada83eb26d"
    assert config.task == "segment" and config.split.method == "preset"
    assert recipe.trainer == "ultralytics"
    assert recipe.trainer_params["model"] == "yolo11s-seg.pt"
    assert recipe.mlflow and recipe.experiment == name
    assert recipe.framework["deterministic"]
    assert recipe.framework["seed"] == 42 and recipe.framework["mask_ratio"] == 4
    assert recipe.framework["imgsz"] == 960 and recipe.framework["epochs"] == 80
