"""训练流程（ADR 0020～0023）：锁定数据集版本 → 三层合并 → 预检 → 训练 → 记录 → 写模型说明。

    plan_training   不训练、不留记录：把能发现的问题一次全部找出来（只预检时就做到这里）
    run_training    在一次运行里训练：记下覆盖项和输入，用导出目录的独立副本训练，每轮写一行 metrics.csv，
                    成功后写模型说明 model.json

训练框架可能原地修改图片或标注。独立副本避免写入沿硬链接传播到已发布版本和原始数据。
"""

from __future__ import annotations

import copy
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pitchside_ads.common.errors import ConfigError, PitchsideError
from pitchside_ads.common.fileio import read_yaml
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import CONFIG_FILE, Run
from pitchside_ads.common.runs import find_run
from pitchside_ads.data.core.version import DatasetVersion, VersionNotFoundError, verify_version
from pitchside_ads.models.card import MODEL_JSON, ModelCard, display_name_of, write_card
from pitchside_ads.train.metrics import METRICS_CSV, append_epoch
from pitchside_ads.train.overrides import Override, apply_set, merge, parse_set
from pitchside_ads.train.recipe import Recipe, parse_recipe, resolve_dataset
from pitchside_ads.train.registry import TRAINERS, Trainer, TrainJob, TrainResult
from pitchside_ads.train.tracking import Tracker


class PreflightError(PitchsideError):
    """预检发现了问题，训练没有开始。

    Attributes:
        problems: 发现的全部问题，每条一句话。
    """

    def __init__(self, problems: list[str]) -> None:
        super().__init__(
            f"预检发现 {len(problems)} 个问题，训练没有开始",
            hint="按每一条的提示修改配方或环境，改完先预检，再训练",
        )
        self.problems = problems


class TrainError(PitchsideError):
    """训练过程中出了不该出的事，例如数据集版本被改动。"""


@dataclass(frozen=True)
class TrainPlan:
    """预检通过之后的训练计划。

    Attributes:
        recipe: 配方（未合并 --set 的原样）。
        recipe_fp: 配方的指纹。
        version: 锁定的数据集版本。
        config: 实际生效的完整配置；dataset 已锁定成完整的版本编号。
        overrides: 覆盖项。
        trainer_name: 训练器的名字。
        trainer: 训练器。
        job: 交给训练器的输入（data.yaml 暂时指向数据集版本，训练时换成副本）。
    """

    recipe: Recipe
    recipe_fp: str
    version: DatasetVersion
    config: dict[str, Any]
    overrides: list[Override]
    trainer_name: str
    trainer: Trainer
    job: TrainJob


def plan_training(recipe: Recipe, sets: list[str] | None = None) -> TrainPlan:
    """合并参数并预检：数据集版本、配方、训练器、训练器自己的检查，全部问题一次列出。

    Raises:
        ConfigError: --set 写错，或者合并之后配方本身不合法（写错的地方明确，直接报）。
        NotRegisteredError: 没有这个训练器。
        PreflightError: 预检发现的全部问题。
    """
    sets = list(sets or [])
    staged = recipe.to_dict()  # 先把 --set 用到平台负责的段上：训练器的名字、参数也可能被改
    for text in sets:
        apply_set(staged, *parse_set(text))
    final = parse_recipe(staged, name=recipe.name, where=f"{recipe.where}（含 --set）")
    TRAINERS.entry(final.trainer)  # 没有这个训练器：直接报，并提示相近的名字

    problems: list[str] = []
    missing = TRAINERS.missing(final.trainer)
    if missing:
        extra = TRAINERS.entry(final.trainer).meta.get("extra", "")
        how = f"执行 uv sync --extra {extra}" if extra else f"安装 {'、'.join(missing)}"
        raise PreflightError(
            [f"训练器 {final.trainer} 需要 {'、'.join(missing)}，当前环境没有安装。提示：{how}"]
        )
    try:
        params = TRAINERS.check_params(
            final.trainer, final.trainer_params, where=f"{recipe.where} › trainer.params"
        )
    except ConfigError as exc:
        raise PreflightError([f"{exc.message}。提示：{exc.hint}"]) from None
    trainer = TRAINERS.get(final.trainer)(**params)
    config, overrides = merge(trainer.defaults(), recipe.to_dict(), sets)

    version = None
    try:
        version = resolve_dataset(final.dataset)
    except VersionNotFoundError as exc:
        problems.append(f"{exc.message}。提示：{exc.hint}")
    if version is not None:
        problems += [
            f"数据集版本 {version.dataset}@{version.version} 核对没有通过：{p}"
            for p in verify_version(version, deep=True)
        ]
        config["dataset"] = (
            f"{version.dataset}@{version.version}"  # 锁定：复现时不会被 latest 带到别的版本
        )
        data_yaml = version.path / version.info["export"]["data_yaml"]
        classes = tuple(version.info["settings"]["classes"])
        job = TrainJob(version, data_yaml, classes, copy.deepcopy(config["framework"]))
        ratios = version.info["settings"].get("split", {}).get("params", {}).get("ratios")
        if ratios:
            split = version.split()
            for part, ratio in zip(("train", "val", "test"), ratios, strict=True):
                if ratio > 0 and not split.ids(part):
                    problems.append(f"{part} 划分比例大于零但实际没有样本，请补充数据或调整划分")
        problems += trainer.preflight(job)
    if problems:
        raise PreflightError(problems)
    return TrainPlan(
        recipe,
        fingerprint_of(recipe.to_dict()),
        version,
        config,
        overrides,
        final.trainer,
        trainer,
        job,
    )


def run_training(plan: TrainPlan, *, run: Run) -> TrainResult:
    """在一次运行里训练。运行要用 start_run("train", …, config=plan.config) 开启：实际生效的配置在开始时就落盘。

    Raises:
        TrainError: 训练之后数据集版本核对不通过（训练改动了版本）。
        训练器抛出的任何错误：原样抛出，运行记为失败。
    """
    version = plan.version
    run.record_overrides([o.to_dict() for o in plan.overrides])
    run.add_input("dataset", f"{version.dataset}@{version.version}")
    run.add_input("dataset_fp", version.info["fingerprints"]["dataset"])
    run.add_input("data_run", version.info.get("created_by", ""))
    run.add_input("recipe_fp", plan.recipe_fp)

    for key, value in _input_hashes(plan).items():
        run.add_input(key, value)
    tracking = plan.config["tracking"]
    tracker = Tracker(tracking["mlflow"], tracking["experiment"])
    metrics = run.path(METRICS_CSV)
    tracker.start(run, plan.config)  # MLflow 出任何问题都只告警
    try:
        result = _train_and_archive(plan, run, tracker, metrics)
    except BaseException:
        tracker.finish(ok=False, artifacts=[metrics, run.dir / CONFIG_FILE])
        raise
    tracker.finish(ok=True, artifacts=[metrics, run.dir / CONFIG_FILE, run.dir / MODEL_JSON])
    return result


@contextmanager
def _training_copy(plan: TrainPlan, run: Run):
    """默认保留完整副本。训练器或特定配方可选择仅含训练、验证的短期副本。"""
    export = plan.job.data_yaml.parent
    temporary = TRAINERS.entry(plan.trainer_name).meta.get("temporary_train_val", False)
    if not temporary and getattr(plan.trainer, "temporary_train_val", False) is not True:
        dest = run.dir / "data"
        shutil.copytree(export, dest)
        yield dest / plan.job.data_yaml.name
        return

    # 新建唯一临时目录，只在此处准备完整的两份输入。退出上下文仅释放本次副本。
    with TemporaryDirectory(dir=run.dir, prefix="trainval-") as temp:
        dest = Path(temp)
        yaml = dest / plan.job.data_yaml.name
        shutil.copy2(plan.job.data_yaml, yaml)
        hashes = {}
        for part in ("train", "val"):
            shutil.copytree(export / part, dest / part)
            hashes[part] = fingerprint_folder(dest / part)
            if hashes[part] != fingerprint_folder(export / part):
                raise TrainError(f"{part} 副本与发布版本内容不一致")
        if hash_file(yaml) != hash_file(plan.job.data_yaml):
            raise TrainError("训练副本配置与发布版本内容不一致")
        run.summary["training_copy"] = {
            "temporary": True,
            "parts": hashes,
            "yaml_sha256": hash_file(yaml),
        }
        yield yaml


def _train_and_archive(plan: TrainPlan, run: Run, tracker: Tracker, metrics: Path) -> TrainResult:
    version = plan.version
    out = run.dir / "framework"
    out.mkdir(parents=True, exist_ok=True)

    def on_epoch(row: dict[str, Any]) -> None:
        append_epoch(metrics, row)
        tracker.log_epoch(row)

    with _training_copy(plan, run) as copied_yaml:
        job = replace(plan.job, data_yaml=copied_yaml, tracking_uri=tracker.uri)
        result = plan.trainer.train(job, out, on_epoch)
    if result.task != job.task:
        raise TrainError(f"训练器返回任务 {result.task} 与数据集任务 {job.task} 不符")

    problems = verify_version(version, deep=True)
    if problems:
        raise TrainError(
            f"训练之后，数据集版本 {version.version} 核对没有通过：{problems[0]}",
            hint="训练器不应改动数据集版本",
        )
    weights = result.weights.relative_to(run.dir).as_posix()
    run.summary.update(
        trainer=plan.trainer_name, arch=result.arch, metrics=result.metrics, weights=weights
    )
    card = ModelCard(
        ref=run.ref,
        display_name=display_name_of(version.dataset, result.arch, run.run_id),
        arch=result.arch,
        task=result.task,
        classes=list(plan.job.classes),
        imgsz=result.imgsz,
        dataset=f"{version.dataset}@{version.version}",
        dataset_fp=version.info["fingerprints"]["dataset"],
        metrics=result.metrics,
        weights={"best": weights, "md5": hash_file(result.weights, "md5")},
        mlflow_run=run.info.get("mlflow_run"),
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        simulated=TRAINERS.entry(plan.trainer_name).meta.get("simulated", False),
        predictor=TRAINERS.entry(plan.trainer_name).meta.get("predictor", ""),
    )
    write_card(run.dir, card)  # 最后才写：有 model.json 的运行，就是一次成功的训练，也就是一个模型
    return result


def _input_hashes(plan: TrainPlan) -> dict[str, str]:
    files = getattr(plan.trainer, "input_files", lambda: {})()
    return {f"{name}_sha256": hash_file(path) for name, path in files.items()}


def plan_rerun(ref: str) -> tuple[str, TrainPlan]:
    """按一次训练运行实际生效的配置重新计划，数据集锁定在当时的版本编号（pitchside train rerun）。

    读的是运行目录里的 config.yaml，不是配方文件：配方后来改过、latest 后来指向了别的版本，都不影响复现。

    Returns:
        （原运行的引用，训练计划）。

    Raises:
        RunNotFoundError: 找不到这次运行。
        ConfigError: 它不是训练运行，或者没有保存实际生效的配置。
        PreflightError: 当时的数据集版本已经不在、或者核对不通过等。
    """
    record = find_run(ref)
    if record.get("stage") != "train":
        raise ConfigError(
            f"{record['ref']} 不是训练运行", hint="pitchside train rerun 只能复现训练"
        )
    folder = run_dir("train", record["run_id"], record.get("dataset"))
    if not (folder / CONFIG_FILE).is_file():
        raise ConfigError(
            f"{record['ref']} 没有保存实际生效的配置", hint=f"运行目录里缺少 {CONFIG_FILE}"
        )
    config = read_yaml(folder / CONFIG_FILE)
    recipe = parse_recipe(config, name=record["run_id"], where=f"{record['ref']}/{CONFIG_FILE}")
    plan = plan_training(recipe)
    for key, value in _input_hashes(plan).items():
        if key in record["inputs"] and record["inputs"][key] != value:
            raise PreflightError([f"训练输入 {key} 已改变，无法复现该次训练"])
    return record["ref"], plan
