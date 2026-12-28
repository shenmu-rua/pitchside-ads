"""足球训练档案的边界检查。只读取小型结构化记录，不访问权重内容、样本、日志和外部追踪。"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from pitchside_ads.common import paths
from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import _StrictLoader
from pitchside_ads.common.fingerprint import fingerprint_of, short_id
from pitchside_ads.common.naming import is_run_id
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE
from pitchside_ads.data.core.fingerprints import processed_fingerprint
from pitchside_ads.football.brand_gallery import local_path
from pitchside_ads.models.card import ModelCard
from pitchside_ads.models.dino_features import FILENAME as DINO_WEIGHTS
from pitchside_ads.train.metrics import COLUMNS, METRICS_CSV
from pitchside_ads.train.recipe import parse_recipe

# 名称只在这里扩展。不按任意前缀、用户路径、模型别名或命令行搜索。
SMOKE = "football-smoke"
BOARD = "football-board-sn"
LOGO = "football-logo-ee"
TASKS = {
    "football-board": "segment",
    BOARD: "segment",
    "football-logo": "obb",
    LOGO: "obb",
    SMOKE: "segment",
}
RECIPES = {
    "football-board": ("football-board", "ultralytics"),
    BOARD: (BOARD, "ultralytics"),
    f"{BOARD}-boundary": (BOARD, "ultralytics"),
    f"{BOARD}-union": (BOARD, "board-union"),
    f"{BOARD}-context": (BOARD, "board-context"),
    f"{BOARD}-probe": (BOARD, "board-probe"),
    f"{BOARD}-refine": (BOARD, "board-refine"),
    "football-logo": ("football-logo", "ultralytics"),
    LOGO: (LOGO, "ultralytics"),
    f"{LOGO}-n8": (LOGO, "ultralytics"),
    f"{LOGO}-strip": (LOGO, "ultralytics"),
    f"{LOGO}-strip-n8": (LOGO, "ultralytics"),
    f"{LOGO}-strip-window-n8": (LOGO, "ultralytics"),
    "football-demo": (SMOKE, "demo"),
}
PREDICTORS = {
    "ultralytics": "ultralytics",
    "board-union": "board-union",
    "board-context": "board-context",
    "board-probe": "board-probe",
    "board-refine": "board-union",
    "demo": "demo",
}
_FIXED_WEIGHTS = {"board-probe": DINO_WEIGHTS}
STAGES = {BOARD: "mask-eval", LOGO: "obb-eval"}
VERSION = re.compile(r"[a-f0-9]{12}")
FP = re.compile(r"fp1:sha256:[a-f0-9]{64}")
SHA = re.compile(r"[a-f0-9]{64}")
_TRACKING = {"finished", "active", "disabled", "failed", "degraded", "unavailable"}
_RATIOS = {
    "precision",
    "recall",
    "mAP50",
    "mAP50-95",
    "mask_mAP50",
    "mask_mAP50-95",
    "union_iou",
    "pixel_precision",
    "pixel_recall",
}
MIB = 1024 * 1024
INVALID = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    ArithmeticError,
    RecursionError,
    OSError,
    PitchsideError,
    csv.Error,
    yaml.YAMLError,
)


def require(condition):
    if not condition:
        raise ValueError


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def number(value, high=1.0):
    return type(value) in (float, int) and 0 <= value <= high and math.isfinite(value)


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def _reject(_):
    raise ValueError


class _Loader(_StrictLoader):
    """与平台一致的重复键和布尔值规则，额外拒绝 YAML 引用与递归图。"""

    def compose_node(self, parent, index):
        require(not self.check_event(yaml.events.AliasEvent))
        return super().compose_node(parent, index)


def decode(raw):
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_reject)
    require(type(data) is dict)
    return data


def current_root():
    try:
        home = os.environ.get(paths.ENV_HOME)
        if home:
            local_path(home)
        root = local_path(str(paths.get_workspace()))
        if home:
            require(local_path(home) == root)
        return root
    except INVALID:
        raise ConfigError("当前本机工作区不可用") from None


@dataclass
class Records:
    root: Path
    budget: int = 48 * MIB
    truncated: bool = False

    def _check(self, path, *, directory=False):
        # 所有路径均从 common.paths 和白名单构建。拒绝链接、目录联接及工作区切换。
        require(path.is_relative_to(self.root))
        current = self.root
        for name in ("", *path.relative_to(self.root).parts):
            require(name not in (".", ".."))
            current = current / name
            info = current.lstat()
            require(
                not stat.S_ISLNK(info.st_mode)
                and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            )
            if current != path or directory:
                require(stat.S_ISDIR(info.st_mode))
        if not directory:
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        return info

    def read(self, path, limit=256 * 1024):
        info = self._check(path)
        require(0 <= info.st_size <= limit)
        if info.st_size > self.budget:
            self.truncated = True
            raise ValueError
        # 只读取经检查的固定长度。CSV 在并发追加时可以只返回已写完的轮次。
        self.budget -= info.st_size
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            require(os.path.samestat(info, opened) and opened.st_nlink == 1)
            raw = handle.read(info.st_size)
            require(len(raw) == info.st_size)
        return raw

    def yaml(self, path):
        value = yaml.load(self.read(path, 64 * 1024).decode("utf-8-sig"), Loader=_Loader)
        require(type(value) is dict)
        return value

    def names(self, folder):
        try:
            self._check(folder, directory=True)
            names = []
            with os.scandir(folder) as entries:
                for i, entry in enumerate(entries):
                    if i >= 4096:
                        self.truncated = True
                        break
                    names.append(entry.name)
            return names
        except FileNotFoundError:
            return []
        except INVALID:
            self.truncated = True
            return []

    def version(self, dataset, version):
        require(dataset in TASKS and VERSION.fullmatch(version))
        path = paths.processed_dir(dataset) / version / "dataset.json"
        data = decode(self.read(path, 512 * 1024))
        settings = data["settings"]
        fps = data["fingerprints"]
        require(data["dataset"] == dataset and data["version"] == version)
        task = TASKS[dataset]
        require(
            settings["task"] == task
            and settings["classes"] == (["board"] if task == "segment" else ["logo"])
        )
        require(integer(data["pipeline_version"], 3, 1000))
        require(
            all(
                FP.fullmatch(fps[key]) for key in ("raw", "dataset", "split", "processed", "export")
            )
        )
        require(SHA.fullmatch(fps["quality"]))
        require(
            short_id(fps["processed"]) == version
            and fps["processed"]
            == processed_fingerprint(fps["raw"], settings, data["pipeline_version"])
        )
        return {
            "dataset": dataset,
            "version": version,
            "task": task,
            "dataset_fp": fps["dataset"],
            "split_fp": fps["split"],
            "simulated": dataset == SMOKE,
        }

    def _recipe(self, name):
        dataset, trainer = RECIPES[name]
        value = self.yaml(paths.recipe_path(name))
        require(set(value) == {"dataset", "trainer", "framework", "tracking"})
        recipe = parse_recipe(value, name=name, where=name)
        from pitchside_ads.train.registry import TRAINERS

        TRAINERS.check_params(recipe.trainer, recipe.trainer_params, where=name)
        require(recipe.dataset.name == dataset and recipe.trainer == trainer)
        require(recipe.dataset.version == "latest" or VERSION.fullmatch(recipe.dataset.version))
        require(recipe.mlflow is True and recipe.experiment == dataset)
        summary = _settings(dataset, recipe)
        return recipe, {**summary, "name": name, "recipe_fp": fingerprint_of(recipe.to_dict())}

    def check(self, name, seed, version):
        dataset, trainer = RECIPES[name]
        summary = {
            "name": name,
            "dataset": dataset,
            "trainer": trainer,
            "simulated": dataset == SMOKE,
            "task": TASKS[dataset],
        }
        problems = []
        try:
            recipe, summary = self._recipe(name)
            if seed is not None:
                summary["seed"] = seed
            if version is not None and summary["version"] not in (version, "latest"):
                problems.append("指定版本与配方固定版本不一致。")
            if summary["version"] == "latest":
                if version is None:
                    problems.append("该配方未锁定版本，请指定完整的本机发布版本编号。")
                else:
                    summary["version"] = version
            if summary["version"] != "latest":
                try:
                    summary.update(self.version(dataset, summary["version"]))
                except INVALID:
                    problems.append("指定发布版本不存在，或版本、任务、指纹与发布信息不一致。")
            if trainer == "board-refine":
                problems.append("微调需要同种子父模型与权重摘要，请按既有微调流程核对。")
            if trainer != "demo":
                try:
                    info = self._check(paths.pretrained_dir() / recipe.trainer_params["model"])
                    require(info.st_size > 0)
                except INVALID:
                    problems.append("缺少可用的本机预训练权重。")
        except INVALID:
            problems.append("指定配方缺失，或配方内容、任务与允许的训练器不一致。")
        return {
            "ok": not problems,
            "recipe": summary,
            "problems": problems,
            "limitations": [
                "仅核对配方、发布元数据和所需本机权重的文件状态。训练前仍须执行深度数据核验及训练器预检。"
            ],
        }

    def header(self, ref, simulated, *, validation=False):
        dataset, stage, run_id = parts(ref, simulated, validation=validation)
        folder = paths.run_dir(stage, run_id, dataset)
        rec = decode(self.read(folder / RUN_FILE))
        require(
            rec["ref"] == ref
            and rec["dataset"] == dataset
            and rec["stage"] == stage
            and rec["run_id"] == run_id
        )
        require(rec["status"] in ("running", "succeeded", "failed", "interrupted"))
        for obj in (rec, rec["summary"], rec["inputs"]):
            require(type(obj) is dict and obj.get("simulated", simulated) is simulated)
        return folder, rec

    def train(self, ref, simulated, *, points=False):
        folder, rec = self.header(ref, simulated)
        dataset, status = rec["dataset"], rec["status"]
        config = self.yaml(folder / CONFIG_FILE)
        recipe = parse_recipe(config, name=dataset, where=dataset)
        require(recipe.dataset.name == dataset and VERSION.fullmatch(recipe.dataset.version))
        row = _settings(dataset, recipe)
        summary, inputs = rec["summary"], rec["inputs"]
        trainer = row["trainer"]
        require(summary.get("trainer", trainer) == trainer)
        expected = str(recipe.dataset)
        require(inputs.get("dataset", expected) == expected)
        for key in ("recipe_fp", "dataset_fp"):
            if key in inputs or status == "succeeded":
                require(FP.fullmatch(inputs[key]))
            row[key] = inputs.get(key)
        card = None
        if status == "succeeded":
            require(inputs["dataset"] == expected and summary["trainer"] == trainer)
            card = decode(self.read(folder / "model.json"))
            require(
                card["ref"] == ref
                and card["simulated"] is simulated
                and card["task"] == row["task"]
            )
            require(card["predictor"] == PREDICTORS[trainer] and card["dataset"] == expected)
            require(card["dataset_fp"] == row["dataset_fp"] and card["imgsz"] == row["imgsz"])
            require(card["classes"] == (["board"] if row["task"] == "segment" else ["logo"]))
        code = rec.get("code", {})
        commit = code.get("git_commit")
        tracking = summary.get("tracking")
        row.update(
            ref=ref,
            run_id=rec["run_id"],
            status=status,
            started_at=_time(rec["started_at"]),
            ended_at=_time(rec.get("ended_at")),
            commit=commit
            if type(commit) is str and re.fullmatch(r"[a-f0-9]{7,40}", commit)
            else None,
            dirty=code.get("dirty") if type(code.get("dirty")) is bool else None,
            tracking=tracking if tracking in _TRACKING else None,
            group_fp=_group(recipe),
        )
        series = []
        if points:
            try:
                raw = self.read(folder / METRICS_CSV, 2 * MIB)
                series = _points(raw, row["epochs"], status == "running")
            except FileNotFoundError:
                pass
        row["epoch"] = series[-1]["epoch"] if series else None
        row["metrics"] = dict(series[-1]) if series else {}
        return row, series, ModelCard.from_dict(card) if card else None


def parts(ref, simulated, *, validation=False):
    require(type(ref) is str and ref.isascii() and 1 <= len(ref) <= 96 and type(simulated) is bool)
    dataset, stage, run_id = ref.split("/")
    require(dataset in TASKS and (dataset == SMOKE) == simulated)
    require(stage == (STAGES.get(dataset) if validation else "train"))
    require(is_run_id(run_id))
    return dataset, stage, run_id


def _time(value):
    if value is None:
        return None
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None)
    return stamp.isoformat(timespec="seconds")


def _group(recipe):
    """按生效配置分组。使用不同种子的同系列父权重可以归为一组。"""
    data = recipe.to_dict()
    for key in ("seed", "parent", "parent_sha256"):
        data["trainer"]["params"].pop(key, None)
    data["framework"].pop("seed", None)
    return fingerprint_of(data)


def _settings(dataset, recipe):
    trainer = recipe.trainer
    require((dataset, trainer) in RECIPES.values())
    f = recipe.framework
    require(f.get("split", "val") == "val" and f.get("val", True) is True)
    require(f.get("task", TASKS[dataset]) == TASKS[dataset])
    if dataset == SMOKE:
        seed = recipe.trainer_params["seed"]
    else:
        seed = f["seed"]
        suffix = "seg" if TASKS[dataset] == "segment" else "obb"
        expected = _FIXED_WEIGHTS.get(trainer, f"yolo11s-{suffix}.pt")
        require(recipe.trainer_params["model"] == expected)
    require(integer(seed, 0, 2**32 - 1))
    require(
        integer(f["epochs"], 1, 10000)
        and integer(f["imgsz"], 1, 16384)
        and integer(f["batch"], 1, 4096)
    )
    return {
        "dataset": dataset,
        "version": recipe.dataset.version,
        "task": TASKS[dataset],
        "trainer": trainer,
        "simulated": dataset == SMOKE,
        "seed": seed,
        "imgsz": f["imgsz"],
        "epochs": f["epochs"],
        "batch": f["batch"],
    }


def _points(raw, epochs, running):
    if not raw.endswith(b"\n"):
        if running:
            raw = raw[: raw.rfind(b"\n") + 1]
        else:
            raise ValueError
    if not raw:
        return []
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = next(rows, [])
    require(columns and columns[0] == "epoch" and len(set(columns)) == len(columns))
    require(set(columns) <= set(COLUMNS))
    points = []
    for index, row in enumerate(rows, 1):
        require(index <= epochs and len(row) == len(columns) and row[0] == str(index))
        point = {"epoch": index}
        for name, value in zip(columns[1:], row[1:], strict=True):
            if value:
                metric = float(value)
                require(number(metric, 1 if name in _RATIOS else 1e12))
                point[name] = metric
        require(len(point) > 1)
        points.append(point)
    return points
