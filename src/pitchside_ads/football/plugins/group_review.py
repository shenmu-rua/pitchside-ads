"""独立开发比赛的已完成 eval 记录复算。只处理通用水平框，绝不运行预测器。"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.naming import check_name, is_run_id
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import RUN_FILE
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.data.core.version import load_version, verify_version
from pitchside_ads.eval.metrics import evaluate
from pitchside_ads.football.registry import STAGES
from pitchside_ads.models.prediction import Detection


@dataclass
class _Evidence:
    ref: str
    metric: dict
    split: Split
    samples: list[Sample]
    predictions: dict[str, list[Detection]]
    classes: list[str]
    protocol: str
    files: dict

    def summary(self) -> dict:
        return {
            "run": self.ref,
            "model": self.metric["model"],
            "dataset": self.metric["dataset"],
            "images": self.metric["images"],
            "mAP50": self.metric["mAP50"],
            "mAP50-95": self.metric["mAP50-95"],
            "files": self.files,
        }


def _predictions(path: Path, ids: list[str], classes: list[str]) -> dict[str, list[Detection]]:
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            name = row["image"]
            if name in rows or not isinstance(row["detections"], list):
                raise ConfigError("预测记录重复或格式不对")
            found = [Detection.from_dict(obj) for obj in row["detections"]]
            if any(
                obj.cls not in classes
                or not all(math.isfinite(x) for x in obj.box)
                or obj.area <= 0
                for obj in found
            ):
                raise ConfigError("预测出现未知类别或非法框")
            rows[name] = found
    if list(rows) != ids:
        raise ConfigError("预测记录必须依序完整覆盖测试名单，含空预测")
    return rows


def _load(dataset: str, run_id: str) -> _Evidence:
    from pitchside_ads.eval.football_holdout import check_generic_split

    if not is_run_id(run_id):
        raise ConfigError("请传入完整的 eval 运行编号")
    folder = run_dir("eval", run_id, dataset)
    ref = f"{dataset}/eval/{run_id}"
    run = read_json(folder / RUN_FILE)
    metric = read_json(folder / "metrics.json")
    if (
        run["ref"] != ref
        or run["status"] != "succeeded"
        or run["stage"] != "eval"
        or run["dataset"] != dataset
    ):
        raise ConfigError("运行身份不符或尚未成功")
    if (
        metric["part"] != "test"
        or metric["task"] != "detect"
        or metric["geometry"] != "horizontal_box"
        or metric["simulated"] is not False
        or metric["overlap"] is not None
    ):
        raise ConfigError("仅接受独立开发数据上本版本、真实水平框模型的测试评估")
    if any(run["inputs"][key] != metric[key] for key in ("dataset", "model", "comparable")):
        raise ConfigError("评估输入与指标引用不一致")
    d, _, v = metric["dataset"].partition("@")
    if d != dataset or not re.fullmatch("[0-9a-f]{12}", v):
        raise ConfigError("要求同一开发数据集的完整版本")
    check_generic_split(metric["dataset"], "test")
    version = load_version(dataset, v)
    settings = version.info["settings"]
    policy = settings["split"]
    if (
        policy["method"] not in ("kfold", "match-scene", "match-time")
        or settings["task"] != "detect"
        or not version.info.get("pipeline_version")
    ):
        raise ConfigError("只支持由平台生成的开发比赛划分与水平框任务")
    issues = verify_version(version)
    if issues:
        raise ConfigError(f"数据集版本核对失败：{issues[0]}")
    split = version.split()
    samples = version.samples()
    if (
        split.method != policy["method"]
        or split.params != policy["params"]
        or set(split.assignment) != {s.id for s in samples}
        or len(samples) != len(split.assignment)
    ):
        raise ConfigError("划分参数或样本身份与所绑定版本不符")
    grouped = {}
    for k, part in split.assignment.items():
        match, sep, _ = k.partition("/")
        if not sep or source_part(k) is not None or grouped.setdefault(match, part) != part:
            raise ConfigError("已有分区、比赛身份缺失或跨划分泄漏")
    ids = split.ids("test")
    if not ids or set(grouped.values()) != {"train", "val", "test"}:
        raise ConfigError("三份均须有独立比赛")
    test = [s for s in samples if split.assignment[s.id] == "test"]
    if any(s.status == "unlabeled" for s in test):
        raise ConfigError("评估含未标注图片")
    fps = version.info["fingerprints"]
    comparable = fingerprint_of(
        {
            "dataset": metric["dataset"],
            "part": "test",
            "geometry": "horizontal_box",
            "simulated": False,
            "split_fp": fps["split"],
            "samples": fingerprint_of(ids),
            "params": metric["params"],
        }
    )
    if comparable != metric["comparable"]:
        raise ConfigError("评估的可比较指纹不符")
    classes = settings["classes"]
    predictions = _predictions(folder / "predictions.jsonl", ids, classes)
    recomputed = evaluate(test, predictions, classes)
    if any(metric[k] != x for k, x in recomputed.items()) or any(
        run["summary"][k] != metric[k] for k in ("images", "mAP50", "mAP50-95")
    ):
        raise ConfigError("重算指标与评估记录不一致")
    params = {k: v for k, v in split.params.items() if k != "fold"}
    common = {**settings, "split": {**policy, "params": params}}
    protocol = fingerprint_of(
        {
            "raw": fps["raw"],
            "dataset": fps["dataset"],
            "pipeline": version.info["pipeline_version"],
            "settings": common,
            "params": metric["params"],
            "predictor": metric["predictor"],
        }
    )
    files = {
        name: hash_file(folder / name) for name in (RUN_FILE, "metrics.json", "predictions.jsonl")
    }
    return _Evidence(ref, metric, split, test, predictions, classes, protocol, files)


def _folds(records: list[_Evidence]) -> dict[str, Any]:
    n = records[0].split.params["folds"]
    indexes = [r.split.params["fold"] for r in records]
    if (
        len(records) != n
        or set(indexes) != set(range(n))
        or len({r.metric["model"] for r in records}) != n
    ):
        raise ConfigError("每一折必须有独立模型及唯一评估，不得缺折或重复")
    ordered = sorted(records, key=lambda r: r.split.params["fold"])
    universe = set(ordered[0].split.assignment)
    for part in ("test", "val"):
        counts = Counter(k for r in ordered for k in r.split.ids(part))
        if counts != Counter(universe):
            raise ConfigError("各图必须恰好测试和验证各一次")
    for i, r in enumerate(ordered):
        if r.split.ids("val") != ordered[(i + 1) % n].split.ids("test"):
            raise ConfigError("验证折与相邻测试折不符")
    scores = {}
    for name in ("mAP50", "mAP50-95"):
        values = [r.metric[name] for r in ordered]
        if any(x is None for x in values):
            raise ConfigError("存在无有效目标的折，不能以零代替缺失的 AP")
        scores[name] = {"mean": fmean(values), "population_std": pstdev(values)}
    return {"scores": scores, "folds": [{"fold": i, **r.summary()} for i, r in enumerate(ordered)]}


def _scenes(row: _Evidence) -> dict:
    params = row.split.params
    scenes = {k: s for k, s, part in params["scenes"] if part == "test"}
    report = {}
    for scene in (params["reference"], params["transfer"]):
        members = [s for s in row.samples if scenes[s.id.split("/", 1)[0]] == scene]
        if not members:
            raise ConfigError("某个测试场景没有可用样本")
        report[scene] = evaluate(members, row.predictions, row.classes)
    return report


@STAGES.register(
    "group-review", description="复算已有开发比赛水平框评估，按折汇总或比较不同场景的 AP"
)
class GroupReview:
    """只接收同数据、同预处理、同评估参数的记录。每个评估引用绑定到自己的精确版本。"""

    def __call__(self, dataset: str, run_ids: list[str]) -> dict:
        from pitchside_ads.eval.football_holdout import BOARD, LOGO

        check_name(dataset, "数据集")
        if dataset in (BOARD.partition("@")[0], LOGO.partition("@")[0]) or not run_ids:
            raise ConfigError("需提供独立开发数据集，不允许预注册保留集")
        try:
            rows = [_load(dataset, key) for key in run_ids]
            first = rows[0]
            if any(r.protocol != first.protocol for r in rows):
                raise ConfigError("数据、版本设置或评估参数不一致，不能合并")
            method = first.split.method
            result = {
                "schema": 1,
                "protocol": first.protocol,
                "method": method,
                "geometry": "horizontal_box",
            }
            if method == "kfold":
                return {**result, **_folds(rows)}
            if len(rows) != 1:
                raise ConfigError("时间或场景报告只允许一份评估")
            if method == "match-scene":
                result["scenes"] = _scenes(first)
            return {**result, "overall": first.summary()}
        except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError) as exc:
            raise ConfigError("评估记录或绑定版本不完整，无法复算") from exc
