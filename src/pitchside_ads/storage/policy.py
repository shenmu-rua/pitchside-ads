"""G04 容量预检与 G05 可选的模型保留计划，仅处理显式批准的成功训练。"""

from __future__ import annotations

import math
import re
import stat
from collections import defaultdict
from pathlib import Path

from pitchside_ads.common.fileio import read_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.naming import check_name, is_run_id
from pitchside_ads.common.paths import area_dir, processed_dir, runs_dir
from pitchside_ads.reset.clean import move_to_trash
from pitchside_ads.reset.maintenance import checked, require, workspace
from pitchside_ads.reset.plan import Plan, PlanItem
from pitchside_ads.storage.inputs import _errors
from pitchside_ads.storage.inventory import (
    MAX_MANIFEST,
    MIB,
    capacity,
    digest,
    files_below,
    is_image,
    registration,
    split_ref,
)

_ID = re.compile(r"(?<![0-9])\d{8}-\d{6}-[0-9a-f]{4}(?![0-9a-f])", re.ASCII | re.IGNORECASE)


def _directories(folder):
    if checked(folder, missing=True) is None:
        return
    for child in sorted(folder.iterdir()):
        if stat.S_ISDIR(checked(child, shared=True).st_mode):
            yield child


def _record(path):
    require(checked(path).st_size <= 16 * MIB, "运行元数据超出限制")
    data = read_json(path)
    require(type(data) is dict, "运行元数据格式错误")
    return data


def _training(folder):
    if not folder.name.isascii() or not is_run_id(folder.name):
        return None
    if any(checked(folder / name, missing=True) is None for name in ("model.json", "run.json")):
        return None
    run = _record(folder / "run.json")
    card = _record(folder / "model.json")
    if run.get("status") != "succeeded" or card.get("simulated") is not False:
        return None
    ref = card["dataset"]
    dataset, _ = split_ref(ref)
    require(folder.parent.parent.name == dataset, "模型卡和运行目录不一致")
    registration(ref, folder.name, card["dataset_fp"], restore=True)
    return card


def usage(dataset: str | None = None):
    """仅检查大小与卡片。建议需要再次预览逐字节证据，绝不据此自动回收。"""
    with _errors():
        root = workspace()
        if dataset is not None:
            check_name(dataset, "数据集")
        rows = []
        copies = defaultdict(list)
        for group in _directories(runs_dir()):
            if dataset is not None and group.name != dataset:
                continue
            for stage in _directories(group):
                count = total = png_bytes = 0
                per_run = defaultdict(int)
                for file, info in files_below(stage, shared=True):
                    count += 1
                    total += info.st_size
                    parts = file.relative_to(stage).parts
                    if (
                        stage.name == "train"
                        and len(parts) > 2
                        and parts[1] == "data"
                        and is_image("/".join(parts[2:]))
                    ):
                        per_run[parts[0]] += info.st_size
                        png_bytes += info.st_size
                rows.append(
                    {
                        "dataset": group.name,
                        "stage": stage.name,
                        "logical_bytes": total,
                        "files": count,
                        "training_png_bytes": png_bytes,
                    }
                )
                for rid, size in sorted(per_run.items()):
                    card = _training(stage / rid)
                    if card and card.get("aliases") == []:
                        copies[card["dataset"]].append({"run_id": rid, "bytes": size})
        suggestions = [
            {"dataset": ref, "action": "preview_training_png", "runs": entries}
            for ref, entries in sorted(copies.items())
            if len(entries) > 1
        ]
        return {
            "rows": rows,
            "run_logical_bytes": sum(r["logical_bytes"] for r in rows),
            "available_bytes": capacity(root, 0)["available_bytes"],
            "suggestions": suggestions,
        }


def preflight(ref: str, *, copies: int = 1, train_val: bool = False, reserve_mib: int = 64):
    """只按发布目录元数据估算额外训练副本。框架缓存和模型需进一步预留。"""
    with _errors():
        root = workspace()
        dataset, version = split_ref(ref)
        require(
            type(copies) is int
            and 1 <= copies <= 256
            and type(train_val) is bool
            and type(reserve_mib) is int
            and reserve_mib >= 0,
            "副本数或预留空间无效",
        )
        folder = processed_dir(dataset) / version
        info = _record(folder / "dataset.json")
        require(
            info["dataset"] == dataset
            and info["version"] == version
            and info["export"]["data_yaml"] == "export/yolo/data.yaml",
            "必须指定有效的 YOLO 发布版",
        )
        export = folder / "export/yolo"
        count = total = 0
        checked(export / "data.yaml")
        for file, details in files_below(export, shared=True):
            if train_val and file.relative_to(export).parts[0] not in ("train", "val", "data.yaml"):
                continue
            total += details.st_size
            count += 1
        return {
            "dataset": ref,
            "copies": copies,
            "train_val_only": train_val,
            "files_per_copy": count,
            "bytes_per_copy": total,
            **capacity(root, (total + 4096 * count) * copies, reserve_mib * MIB),
        }


def _references(root):
    """保护正文、配置和其他模型卡、运行记录、输入归档的完整编号引用。"""
    found = set()

    def read(path, *, owner=None):
        require(checked(path).st_size <= MAX_MANIFEST, "引用文件超限，停止拟订保留计划")
        ids = {i.lower() for i in _ID.findall(path.read_text(encoding="utf-8-sig"))}
        if owner:
            ids.discard(owner)
        found.update(ids)

    for file in root.glob("*.md"):
        read(file)
    for folder in (root / "docs", area_dir("configs")):
        if checked(folder, missing=True) is not None:
            for file, _ in files_below(folder, shared=True):
                if file.suffix.lower() in {
                    ".md",
                    ".txt",
                    ".json",
                    ".yaml",
                    ".yml",
                    ".toml",
                    ".csv",
                    ".rst",
                    ".tex",
                }:
                    read(file)
    for dataset in _directories(runs_dir()):
        for stage in _directories(dataset):
            for folder in _directories(stage):
                for name in ("run.json", "model.json", "config.yaml"):
                    file = folder / name
                    if checked(file, missing=True) is not None:
                        read(file, owner=folder.name if stage.name == "train" else None)
    for folder in _directories(area_dir(".pitchside") / "input-archives"):
        manifest = folder / "manifest.json"
        if checked(manifest, missing=True) is not None:
            read(manifest)
    return found


def _choices(ids):
    require(
        type(ids) in (list, tuple)
        and all(type(i) is str and i.isascii() and is_run_id(i) for i in ids)
        and len(set(ids)) == len(ids),
        "请使用互异且完整的训练编号",
    )
    return set(ids)


def _rank(ref, metric, keep, lower, allow, protect):
    root = workspace()
    dataset, version = split_ref(ref)
    require(
        type(keep) is int
        and keep >= 1
        and type(lower) is bool
        and type(metric) is str
        and 1 <= len(metric) <= 128
        and metric.isprintable(),
        "指标、保留数或排序方向无效",
    )
    allowed = _choices(allow)
    pins = _choices(protect)
    refs = _references(root)
    published = _record(processed_dir(dataset) / version / "dataset.json")
    require(
        published["dataset"] == dataset and published["version"] == version, "数据版本登记不一致"
    )
    fp = published["fingerprints"]["dataset"]
    groups = defaultdict(list)
    omitted = []
    for folder in _directories(runs_dir() / dataset / "train"):
        card = _training(folder)
        if not card or card["dataset"] != ref:
            continue
        rid = folder.name
        value = card["metrics"].get(metric)
        require(card["dataset_fp"] == fp, "同一数据版本存在不一致的数据指纹")
        if type(value) not in (int, float) or not math.isfinite(value):
            omitted.append({"run_id": rid, "reason": "missing_metric"})
            continue
        require(
            type(card["classes"]) is list
            and card["classes"]
            and all(type(label) is str for label in card["classes"]),
            "模型类别记录无效",
        )
        key = (card["task"], tuple(card["classes"]))
        reasons = []
        if rid in pins or rid in refs:
            reasons.append("reference")
        if card.get("aliases") != []:
            reasons.append("alias")
        if any(
            card.get(k)
            for k in (
                "exports",
                "thresholds",
                "thresholds_from",
                "pinned",
                "protected",
                "paper_ref",
                "published",
            )
        ):
            reasons.append("model_card")
        best = card.get("weights", {}).get("best")
        if (
            not isinstance(best, str)
            or not best.startswith("framework/")
            or any(p in ("", ".", "..") or ":" in p or "\\" in p for p in best.split("/"))
        ):
            reasons.append("invalid_weights")
        else:
            weight = checked(folder / best, missing=True)
            if weight is None or not stat.S_ISREG(weight.st_mode) or not weight.st_size:
                reasons.append("missing_weights")
        if allowed and rid not in allowed:
            reasons.append("not_approved")
        groups[key].append((value, rid, folder, reasons))

    ordered = []
    items = []
    for (task, classes), entries in sorted(groups.items()):
        entries.sort(key=lambda row: (row[0] if lower else -row[0], row[1]))
        cutoff = entries[min(keep, len(entries)) - 1][0]
        for score, rid, folder, reasons in entries:
            if (lower and score <= cutoff) or (not lower and score >= cutoff):
                reasons.append("top")
            row = {
                "task": task,
                "classes": list(classes),
                "score": score,
                "run_id": rid,
                "protected": reasons,
                "run_sha256": hash_file(folder / "run.json"),
                "card_sha256": hash_file(folder / "model.json"),
            }
            if not reasons:
                records = [
                    (f.relative_to(folder).as_posix(), st.st_size, st.st_mtime_ns)
                    for f, st in files_below(folder)
                ]
                row["file_inventory_sha256"] = digest(records)
                size = sum(r[1] for r in records)
                items.append(
                    PlanItem("runs", folder.relative_to(root).as_posix(), len(records), size)
                )
            ordered.append(row)
    plan = Plan(f"dataset:{dataset}", tuple(items))
    report = {
        "dataset": ref,
        "metric": metric,
        "keep": keep,
        "lower_is_better": lower,
        "allow": sorted(allowed),
        "protect": sorted(pins),
        "ranking": ordered,
        "not_ranked": omitted,
        "move": [i.rel for i in items],
        "logical_bytes": plan.size,
        "reclaimed_bytes": 0,
    }
    return plan, {**report, "sha256": digest(report), "applied": False}


def retain(
    ref: str,
    metric: str,
    keep: int,
    *,
    lower: bool = False,
    allow=(),
    protect=(),
    apply: str | None = None,
):
    """不自动操作候选。只将逐项明确批准、且二次核对仍符合规则的完整运行移到回收区。"""
    with _errors():

        def current():
            return _rank(ref, metric, keep, lower, allow, protect)

        plan, report = current()
        if apply is None:
            return report
        require(
            type(apply) is str
            and apply == report["sha256"]
            and bool(plan.items)
            and _choices(allow) == {Path(i.rel).name for i in plan.items},
            "请先明确列出每个允许移动的候选，再使用相同条件的最新预览摘要",
        )

        def recheck():
            require(current() == (plan, report), "运行、引用或保留计划发生变化")

        batch = move_to_trash(
            plan, command=f"pitchside storage retain {ref} --apply {apply}", validate=recheck
        )
        return {**report, "applied": True, "trash_id": batch.id}
