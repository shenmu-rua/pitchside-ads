"""检查先导标志实验的任务、数据版本和按比赛固定的分组。"""

from pathlib import Path
from shutil import copytree

from odplatform.common.fileio import read_yaml
from odplatform.data.core.config import load_dataset_config
from odplatform.train.recipe import load_recipe


def test_obb_pilot_and_match_groups(workspace):
    copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    name = "football-logo-ee"
    recipe = load_recipe(name)
    config = load_dataset_config(name)
    assert recipe.dataset.name == name and recipe.dataset.version == "2f4c5d36ca44"
    assert config.task == "obb" and config.split.method == "preset"
    assert recipe.trainer == "ultralytics"
    assert recipe.trainer_params["model"] == "yolo11s-obb.pt"
    assert recipe.mlflow and recipe.experiment == name
    assert recipe.framework["deterministic"] and recipe.framework["seed"] == 42
    assert recipe.framework["imgsz"] == 960 and recipe.framework["epochs"] == 80
    assert recipe.framework["batch"] == 4 and recipe.framework["amp"] == "bf16"

    plan = read_yaml(workspace / "configs" / "sources" / f"{name}.yaml")
    groups = plan["matches"]
    assert set(groups) == {"train", "val", "test"}
    assert set(groups["test"]) == {"12243", "15542"}
    games = [match for matches in groups.values() for match in matches]
    assert len(games) == len(set(games)) == 8
    assert {row["stem"].split("_")[0] for row in plan["crops"]} == set(games)
    for split, expected in {"train": (19, 69), "val": (13, 33), "test": (7, 35)}.items():
        rows = [row for row in plan["crops"] if row["stem"].split("_")[0] in groups[split]]
        assert (len(rows), sum(row["count"] for row in rows)) == expected
