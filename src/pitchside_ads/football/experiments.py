"""本机足球训练与验证档案。归档摘要只用于回看，不替代选模门禁和逐帧核验。"""

from __future__ import annotations

import hashlib
from fractions import Fraction
from statistics import mean, stdev

from pitchside_ads.common import paths
from pitchside_ads.common.errors import ConfigError, RunNotFoundError
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.common.naming import is_run_id
from pitchside_ads.eval import board_masks, logo_obb
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.football import model_sources
from pitchside_ads.football.experiment_records import (
    BOARD,
    FP,
    INVALID,
    LOGO,
    MIB,
    RECIPES,
    SMOKE,
    STAGES,
    TASKS,
    VERSION,
    Records,
    current_root,
    decode,
    integer,
    number,
    parts,
    require,
)

_SCORES = {BOARD: ("global_iou", "mean_positive_iou"), LOGO: ("AP50-95", "AP50")}
_ARCHIVE_NOTE = "核对归档身份和指标摘要，未读取图片、逐帧预测或权重内容，也未回查 MLflow。"
_EPOCH_NOTE = "逐轮指标来自训练曲线，与专项验证的原图掩膜或四角点指标口径不同。"
_LIVE_NOTE = "运行状态来自本机记录。记录中的运行中状态不能证明进程仍存活。"
_SIM_NOTE = "模拟记录仅供工程检查，不能参与真实验证对比、选模或正式报告。"


def _validation(files, ref):
    folder, rec = files.header(ref, False, validation=True)
    summary, inputs, dataset = rec["summary"], rec["inputs"], rec["dataset"]
    # 先按小型索引拒绝保留测试和不完整的运行，不打开其指标、预测、标签或训练引用。
    require(rec["status"] == "succeeded" and summary.get("part") == "val")
    require("calibration" not in inputs and rec.get("part", "val") == "val")
    model = inputs["model"]
    require(parts(model, False)[0] == dataset)
    raw = files.read(folder / "metrics.json", MIB)
    require(hashlib.sha256(raw).hexdigest() == summary["metrics_sha256"])
    record = decode(raw)
    require(record["part"] == "val" and record["ref"] == ref and record["simulated"] is False)
    require(
        all(
            inputs[k] == record[k]
            for k in ("dataset", "dataset_fp", "model", "split_fp", "weights_sha256", "comparable")
        )
    )
    run, _, card = files.train(model, False)
    require(run["status"] == "succeeded" and record["recipe_fp"] == run["recipe_fp"])
    # 共用已部署的任务、模型卡、几何、验证阈值来源和预测器类型核验。
    model_sources._settings(card, record, "board" if dataset == BOARD else "logo")
    if dataset == BOARD:
        require(FP.fullmatch(inputs["raw_fp"]) and inputs["raw_fp"] == record["raw_fp"])
        require(record["training_commit"] == run["commit"])
        grid = record["thresholds"]
        require(type(grid) is list and 0 < len(grid) <= 500)
        require(all(number(t) and 0 < t < 1 for t in grid) and sorted(set(grid)) == grid)
        require([s["threshold"] for s in record["sweep"]] == grid)
        chosen = board_masks._best(record["sweep"])
        require(all(chosen[k] == record[k] for k in (*_SCORES[BOARD], "images", "threshold")))
        protocol = {
            "schema": board_masks.SCHEMA,
            "part": "val",
            "dataset": record["dataset"],
            "split_fp": record["split_fp"],
            "params": record["params"],
            "thresholds": grid,
        }
    else:
        grid = record["iou_thresholds"]
        protocol = [
            logo_obb.GEOMETRY,
            record["dataset"],
            record["split_fp"],
            "val",
            record["params"],
        ]
    require(fingerprint_of(protocol) == record["comparable"])
    primary, secondary = _SCORES[dataset]
    require(integer(record["images"], 1, 10**9))
    for key in (primary, secondary, "threshold", "images"):
        require(summary[key] == record[key] and type(summary[key]) is type(record[key]))
        if key != "images":
            require(number(record[key]))
    return {
        "ref": ref,
        "model": model,
        "part": "val",
        "task": run["task"],
        "geometry": record["geometry"],
        "simulated": False,
        "dataset": dataset,
        "version": run["version"],
        "dataset_fp": run["dataset_fp"],
        "split_fp": record["split_fp"],
        "raw_fp": inputs.get("raw_fp") if dataset == BOARD else None,
        "grid_fp": fingerprint_of(grid),
        "comparable": record["comparable"],
        "images": record["images"],
        "recipe_fp": run["recipe_fp"],
        "group_fp": run["group_fp"],
        "seed": run["seed"],
        "trainer": run["trainer"],
        "imgsz": run["imgsz"],
        "commit": run["commit"],
        "dirty": run["dirty"],
        "tracking": run["tracking"],
        "threshold": record["threshold"],
        "metric": primary,
        "value": record[primary],
        "secondary_metric": secondary,
        "secondary": record[secondary],
        "metrics_sha256": summary["metrics_sha256"],
    }


def _describe(values):
    return {"mean": float(mean(values)), "stdev": stdev(values) if len(values) > 1 else None}


def _statistic(rows, other, key):
    left = [Fraction(str(r[key])) for r in rows]
    right = [Fraction(str(r[key])) for r in other]
    delta = [b - a for a, b in zip(left, right, strict=True)]
    return {
        "baseline": _describe(left),
        "candidate": _describe(right),
        "delta": _describe(delta),
        "improved": sum(v > 0 for v in delta),
    }


def _compare(left, right):
    shared = (
        "dataset",
        "version",
        "dataset_fp",
        "raw_fp",
        "split_fp",
        "geometry",
        "grid_fp",
        "images",
    )
    first = left[0]
    all_rows = left + right
    if not all(all(row[k] == first[k] for k in shared) for row in all_rows):
        raise ConfigError("两组须采用同一足球数据与划分、验证几何、样本数及阈值网格。")
    for group in (left, right):
        if len({r["seed"] for r in group}) != len(group):
            raise ConfigError("同一组内的随机种子不能重复。")
        if len({(r["recipe_fp"], r["group_fp"], r["comparable"]) for r in group}) != 1:
            raise ConfigError("组内配方、生效配置或验证参数不一致，不能合并统计。")
    if len({r["model"] for r in all_rows}) != len(all_rows):
        raise ConfigError("两组训练对照需要独立的训练运行。")
    a, b = sorted(left, key=lambda r: r["seed"]), sorted(right, key=lambda r: r["seed"])
    seeds = [r["seed"] for r in a]
    if seeds != [r["seed"] for r in b]:
        raise ConfigError("两组随机种子不一致，不能将不同种子的记录配对。")
    notes = [_ARCHIVE_NOTE, "差值为候选减基线，标准差为样本标准差。对比不决定选型或统计显著性。"]
    if len(seeds) == 1:
        notes.append("只有一对种子，无法估计样本标准差。")
    if seeds != list(SEEDS):
        notes.append("种子集合与预登记三种子方案不一致，只列当前配对的描述统计。")
    if a[0]["comparable"] != b[0]["comparable"]:
        notes.append("组间推理参数不同，不能把全部差异归因于训练方式。")
    if any(
        r["tracking"] != "finished" or r["dirty"] is not False or not r["commit"] for r in all_rows
    ):
        notes.append("部分训练的追踪状态、提交号或工作区状态尚未满足正式复核条件。")
    return {
        **{k: first[k] for k in shared},
        "part": "val",
        "simulated": False,
        "seeds": seeds,
        "missing_seeds": sorted(set(SEEDS) - set(seeds)),
        "metric": first["metric"],
        "secondary_metric": first["secondary_metric"],
        "primary": _statistic(a, b, "value"),
        "secondary": _statistic(a, b, "secondary"),
        "pairs": [
            {
                "seed": x["seed"],
                "baseline": x,
                "candidate": y,
                "delta": float(Fraction(str(y["value"])) - Fraction(str(x["value"]))),
                "secondary_delta": float(
                    Fraction(str(y["secondary"])) - Fraction(str(x["secondary"]))
                ),
            }
            for x, y in zip(a, b, strict=True)
        ],
        "limitations": notes,
    }


def _scan(files, datasets, limit, validation):
    refs = []
    for dataset in datasets:
        if validation and dataset not in STAGES:
            continue
        stage = STAGES[dataset] if validation else "train"
        folder = paths.runs_dir() / dataset / stage
        refs.extend(
            (rid, f"{dataset}/{stage}/{rid}")
            for rid in files.names(folder)
            if rid.isascii() and is_run_id(rid)
        )
    rows = []
    for i, (_, ref) in enumerate(sorted(refs, reverse=True)):
        if len(rows) >= limit or i >= max(80, 4 * limit):
            files.truncated = True
            break
        try:
            if validation:
                row = _validation(files, ref)
            else:
                row, _, _ = files.train(ref, datasets == [SMOKE], points=True)
            rows.append(row)
        except INVALID:
            continue
    return rows


def _scope(dataset, simulated):
    if type(simulated) is not bool:
        raise ConfigError("必须明确选择模拟或真实记录。")
    names = [k for k in TASKS if (k == SMOKE) == simulated]
    if dataset is None:
        return names
    if type(dataset) is not str or dataset not in names:
        raise ConfigError("只支持当前类型下的已登记足球数据集。")
    return [dataset]


class FootballExperiments:
    """只读当前本机工作区。调用方须在本机授权入口限制到读权限。"""

    def __init__(self):
        self._root = current_root()

    def _files(self):
        if current_root() != self._root:
            raise ConfigError("工作区已变化，请重新打开本机实验目录。")
        return Records(self._root)

    def catalog(
        self, *, dataset: str | None = None, simulated: bool = False, limit: int = 30
    ) -> dict:
        names = _scope(dataset, simulated)
        if not integer(limit, 1, 100):
            raise ConfigError("运行目录每类最多显示 100 条，至少 1 条。")
        files = self._files()
        recipes, versions = [], []
        for name, (owner, _) in RECIPES.items():
            if owner in names:
                try:
                    _, item = files._recipe(name)
                    recipes.append(item)
                except INVALID:
                    continue
        for owner in names:
            folder = paths.processed_dir(owner)
            candidates = sorted(
                (v for v in files.names(folder) if VERSION.fullmatch(v)), reverse=True
            )
            if len(candidates) > 32:
                files.truncated = True
            for version in candidates[:32]:
                try:
                    versions.append(files.version(owner, version))
                except INVALID:
                    continue
        rows = _scan(files, names, limit, False)
        valid = [] if simulated else _scan(files, names, limit, True)
        titles = {item["recipe_fp"]: item["name"] for item in recipes}
        for row in [*rows, *valid]:
            # 不拆命令行猜测配方名。旧配方已更新时仅保留当时指纹。
            row["recipe"] = titles.get(row["recipe_fp"])
        notes = [
            _SIM_NOTE if simulated else _ARCHIVE_NOTE,
            _LIVE_NOTE,
            _EPOCH_NOTE,
            "仅显示通过本机字段核对的记录。记录缺失、过大或格式不兼容时可能未列出。",
        ]
        if files.truncated:
            notes.append("目录已按数量或读取预算截断，可以按数据集筛选。")
        return {
            "simulated": simulated,
            "datasets": names,
            "versions": versions,
            "recipes": recipes,
            "runs": rows,
            "validations": valid,
            "truncated": files.truncated,
            "limitations": notes,
        }

    def check(
        self,
        recipe: str,
        *,
        seed: int | None = None,
        simulated: bool = False,
        version: str | None = None,
    ) -> dict:
        names = _scope(None, simulated)
        if type(recipe) is not str or recipe not in RECIPES or RECIPES[recipe][0] not in names:
            raise ConfigError("请从当前类型的足球配方中选择。")
        if seed is not None and not integer(seed, 0, 2**32 - 1):
            raise ConfigError("训练种子应为有效的非负整数。")
        if version is not None and (type(version) is not str or not VERSION.fullmatch(version)):
            raise ConfigError("请使用完整的发布版本编号。")
        result = self._files().check(recipe, seed, version)
        if simulated:
            result["limitations"].append(_SIM_NOTE)
        return result

    def curve(self, ref: str, *, simulated: bool = False, limit: int = 150) -> dict:
        _scope(None, simulated)
        if not integer(limit, 1, 500):
            raise ConfigError("曲线须选择 1 至 500 个轮次。")
        files = self._files()
        try:
            row, series, _ = files.train(ref, simulated, points=True)
        except INVALID:
            raise RunNotFoundError("未找到可核对的本机足球训练曲线。") from None
        notes = [_EPOCH_NOTE, _LIVE_NOTE]
        if simulated:
            notes.append(_SIM_NOTE)
        if not series:
            notes.append("暂无完整的逐轮指标。")
        if len(series) > limit:
            notes.append("按轮次顺序仅保留最后指定数量的记录。")
        return {
            "run": row,
            "points": series[-limit:],
            "truncated": len(series) > limit,
            "limitations": notes,
        }

    def compare(self, baseline: list[str], candidate: list[str]) -> dict:
        for group in (baseline, candidate):
            if (
                not isinstance(group, (tuple, list))
                or not 1 <= len(group) <= 8
                or not all(type(r) is str for r in group)
            ):
                raise ConfigError("基线与候选分别需要 1 至 8 条验证运行的完整引用。")
        if len(baseline) != len(candidate):
            raise ConfigError("基线与候选的记录数不同，无法逐种子配对。")
        files = self._files()
        try:
            left = [_validation(files, r) for r in baseline]
            right = [_validation(files, r) for r in candidate]
        except INVALID:
            raise RunNotFoundError("请只选择身份完整、可核对的本机足球专项验证记录。") from None
        return _compare(left, right)
