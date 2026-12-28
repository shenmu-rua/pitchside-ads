"""在不复制数据集、运行数据库或别名的情况下交付校准模型。仅使用来源可信的模型包。"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import runs_dir
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval import football_holdout
from pitchside_ads.football.inference import _settings, validation_source
from pitchside_ads.models.card import MODEL_JSON, read_card, write_card
from pitchside_ads.models.catalog import ModelEntry

SCHEMA = "football-local-model-v1"
WEIGHTS = "best.pt"
CALIBRATION = "calibration.json"
MANIFEST = "manifest.json"


@contextmanager
def new_output(destination: Path) -> Iterator[Path]:
    """在目标目录同一文件系统准备所有文件。调用失败时不留半份结果，不覆盖已有目录。"""
    if destination.exists() or destination.is_symlink():
        raise ConfigError(f"输出目录已经存在，请使用新路径 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "payload"
        stage.mkdir()
        yield stage
        if destination.exists() or destination.is_symlink():
            raise ConfigError("写入期间目标目录已存在")
        stage.rename(destination)


def _manifest(path: Path) -> dict:
    return {
        "schema": SCHEMA,
        "sha256": {name: hash_file(path / name) for name in (MODEL_JSON, CALIBRATION, WEIGHTS)},
    }


def _validate_bundle(path: Path, *, selected: dict | None = None) -> tuple[ModelEntry, dict]:
    for name in (MODEL_JSON, CALIBRATION, WEIGHTS, MANIFEST):
        p = path / name
        if p.is_symlink() or not p.is_file() or p.resolve().parent != path.resolve():
            raise ConfigError(f"模型包缺少本地常规文件 {name}")
    manifest = read_json(path / MANIFEST)
    if manifest != _manifest(path):
        raise ConfigError("模型包文件校验失败")
    card = read_card(path)
    frozen = read_json(path / CALIBRATION)
    if (
        card.weights.get("best") != WEIGHTS
        or card.weights.get("sha256") != manifest["sha256"][WEIGHTS]
        or card.aliases
        or card.exports
        or card.thresholds_from != frozen.get("ref")
        or len(card.classes) != 1
        or card.thresholds != {card.classes[0]: frozen.get("threshold")}
    ):
        raise ConfigError("模型卡权重、别名或校准引用不匹配")
    # 后端会对路径字符串做 strip。固定绝对路径，保留目录名前导空格和校验时的定位。
    entry = ModelEntry(card, path.resolve())
    _settings(entry, frozen)
    if selected is not None:
        expected = {
            "model": card.ref,
            "calibration": card.thresholds_from,
            "threshold": frozen["threshold"],
            "dataset_fp": card.dataset_fp,
            "split_fp": frozen["split_fp"],
            "weights_sha256": manifest["sha256"][WEIGHTS],
            "metrics_sha256": manifest["sha256"][CALIBRATION],
        }
        if (
            any(selected.get(k) != v for k, v in expected.items())
            or ("hflip" in selected) != ("hflip" in frozen["params"])
            or selected.get("hflip", True) is not True
        ):
            raise ConfigError("模型包与独立选模记录不一致")
    return entry, frozen


def open_bundle(path: Path, *, choice: Path | None = None) -> tuple[ModelEntry, dict]:
    """核对归档后才构造模型条目。摘要仅验证一致性，不证明第三方权重可信。"""
    try:
        selected = None
        if choice is not None:
            doc = read_json(choice)
            if (
                doc.get("schema") != "football-validation-choice-v1"
                or not isinstance(doc.get("selected"), dict)
                or doc.get("checkpoints_read") is not True
            ):
                raise ConfigError("缺少完整选模记录")
            selected = doc["selected"]
        entry, frozen = _validate_bundle(path, selected=selected)
        if choice is not None and entry.card.dataset in (
            football_holdout.BOARD,
            football_holdout.LOGO,
        ):
            football_holdout.verify_choice(frozen, doc)
        return entry, frozen
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigError("无法读回校准模型包") from exc


def pack(model: str, calibration: str, destination: Path, *, choice: Path | None = None) -> dict:
    """以完整引用定位已归档的验证参数，复制原权重与指标，生成独立校准卡。"""
    if not RUN_REF.fullmatch(model) or not RUN_REF.fullmatch(calibration):
        raise ConfigError("打包须提供完整训练和验证运行引用")
    target, validation = validation_source(model, calibration)
    entry = target.model
    if model != entry.card.ref or calibration != validation["ref"]:
        raise ConfigError("须使用同模型的完整验证引用")
    _settings(entry, validation)
    with new_output(destination) as stage:
        shutil.copyfile(entry.weights, stage / WEIGHTS)
        shutil.copyfile(runs_dir() / calibration / "metrics.json", stage / CALIBRATION)
        card = replace(
            entry.card,
            aliases=[],
            exports=[],
            thresholds={entry.card.classes[0]: validation["threshold"]},
            thresholds_from=calibration,
            weights={
                "best": WEIGHTS,
                "sha256": validation["weights_sha256"],
                "md5": hash_file(stage / WEIGHTS, "md5"),
            },
        )
        write_card(stage, card)
        result = _manifest(stage)
        write_json(stage / MANIFEST, result)
        _, copied = open_bundle(stage, choice=choice)
        if copied != validation:
            raise ConfigError("打包期间校准记录发生变化")
    return result
