"""检查先导标志实验的任务、数据版本和按比赛固定的分组。"""

from pathlib import Path
from shutil import copytree

from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.train.recipe import load_recipe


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


def test_update_schedule_preserves_each_geometry_pair(workspace):
    copytree(
        Path(__file__).resolve().parents[2] / "configs", workspace / "configs", dirs_exist_ok=True
    )
    changes = dict(
        optimizer="AdamW",
        nbs=8,
        lr0=0.00025,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.0,
        cos_lr=False,
    )
    for base in ("football-logo-ee", "football-logo-ee-strip"):
        original = load_recipe(base)
        variant = load_recipe(base + "-n8")
        assert original.trainer_params["optimizer_trace"] is True
        assert bool(original.trainer_params.get("logo_strip")) == base.endswith("-strip")
        updated = original.to_dict()
        updated["framework"].update(changes)
        assert updated == variant.to_dict()
