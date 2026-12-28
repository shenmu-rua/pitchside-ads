"""单类标志验证实验的三种子配对、分场景诊断和 AP 曲线。不读运行目录。"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from math import isclose
from statistics import mean, stdev

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval.football_selection import SEEDS
from pitchside_ads.eval.logo_errors import BINS, diagnose
from pitchside_ads.eval.logo_obb import GEOMETRY, _best_f1
from pitchside_ads.eval.metrics import IOU_THRESHOLDS, RECALL_POINTS, ImageMatch, average_precision

MEASURES = ("AP50", "AP50-95", "F1", "precision", "recall", "tp", "fp", "fn", "threshold")
CATEGORIES = ("game", *BINS)
SCORES = ("AP50", "AP50-95", "F1", "recall50", "recall75", "tp50", "fp50", "fn50")
NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,23}")
HASH = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Validation:
    """只由核验脚本验证回调生成。合成单元测试可直接构造同样的记录。"""

    seed: int
    config_fp: str
    train_code: dict
    eval_code: dict
    metrics_sha256: str
    metrics: dict
    rows: list[dict]
    sizes: dict[str, tuple[int, int]]


def _require(ok, why):
    if not ok:
        raise ConfigError(why)


def _close(left, right):
    return (left is None and right is None) or (
        type(left) in (int, float)
        and type(right) in (int, float)
        and isclose(left, right, abs_tol=1e-12, rel_tol=0)
    )


def _curve(rows, metric):
    """按平台稳定排序求 101 点精确率包络，另与原始 AP 计算及归档数字交叉核对。"""
    matches = []
    ranked = []
    for row in rows:
        ds = row["detections"]
        _require(
            all(
                d["match50"] in ("tp", "fp")
                and type(d["score"]) in (int, float)
                and 0 <= d["score"] <= 1
                for d in ds
            )
            and not any(g["ignored"] for g in row["ground_truth"]),
            "PR 只支持无忽略项的有效单类记录",
        )
        scores = [d["score"] for d in ds]
        hits = [d["match50"] == "tp" for d in ds]
        matches.append(
            ImageMatch(scores, [hits], [[False] * len(scores)], len(row["ground_truth"]))
        )
        ranked.extend(zip(scores, hits, strict=True))
    count = sum(m.gt_count for m in matches)
    _require(
        count and count == metric["instances"] and len(rows) == metric["images"],
        "真值数或验证图数不符",
    )
    _require(_best_f1(matches) == metric["threshold"], "归档 F1 阈值不符")
    ranked.sort(key=lambda x: -x[0])
    recall, precision = [], []
    hit = 0
    for index, (_, ok) in enumerate(ranked, 1):
        hit += ok
        recall.append(hit / count)
        precision.append(hit / index)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    precision.append(0.0)
    curve = [precision[bisect_left(recall, r)] for r in RECALL_POINTS]
    _require(
        _close(mean(curve), average_precision(matches)) and _close(mean(curve), metric["AP50"]),
        "曲线和 AP50 不一致",
    )
    return curve


def _conditions(a: Validation):
    m = a.metrics
    _require(
        m.get("part") == "val"
        and m.get("simulated") is False
        and m.get("task") == "obb"
        and m.get("geometry") == GEOMETRY
        and m.get("operator") == ">="
        and m.get("selection") == "max(F1@0.50, threshold)"
        and m.get("iou_thresholds") == list(IOU_THRESHOLDS)
        and m["ref"] == m["thresholds_from"]
        and m["ref"].startswith("football-logo-ee/obb-eval/")
        and RUN_REF.fullmatch(m["ref"])
        and m["model"].startswith("football-logo-ee/train/")
        and RUN_REF.fullmatch(m["model"])
        and m["dataset"].startswith("football-logo-ee@")
        and m["params"]["imgsz"] == m["imgsz"] > 0
        and all(
            HASH.fullmatch(x)
            for x in (a.metrics_sha256, m["weights_sha256"], m["predictions_sha256"])
        )
        and all(
            isinstance(v, str) and v.strip()
            for v in (a.config_fp, m["recipe_fp"], m["dataset_fp"], m["split_fp"])
        ),
        "需要来自完整核验的单类标志真实验证归档和阈值来源",
    )
    keys = ("geometry", "dataset", "split_fp", "part", "params")
    _require(m["comparable"] == fingerprint_of([m[k] for k in keys]), "可比较指纹与评估参数不符")
    names = [r["image"] for r in a.rows]
    _require(
        names
        and len(set(names)) == len(names)
        and set(names) == set(a.sizes)
        and all(
            re.fullmatch(r"val/[0-9]+/[^/\\]+", s)
            and all(type(v) is int and v > 0 for v in a.sizes[s])
            and len(a.sizes[s]) == 2
            for s in names
        ),
        "验证图片身份、顺序或尺寸不完整",
    )
    truth = fingerprint_of([(r["image"], a.sizes[r["image"]], r["ground_truth"]) for r in a.rows])
    return {
        k: m[k]
        for k in (
            *keys,
            "dataset_fp",
            "comparable",
            "device",
            "imgsz",
            "half",
            "task",
            "operator",
            "iou_thresholds",
            "selection",
        )
    } | {"truth_fp": truth}


def _agreement(counts, archived):
    _require(
        all(
            counts[k] == archived[v]
            for k, v in (
                ("images", "images"),
                ("gt", "instances"),
                ("tp50", "tp"),
                ("fp50", "fp"),
                ("fn50", "fn"),
            )
        ),
        "分场或全体计数不符",
    )
    for key in ("AP50", "AP50-95"):
        v = archived[key]
        _require(
            (v is None and not counts["gt"])
            or (counts["gt"] and type(v) in (int, float) and 0 <= v <= 1),
            "分场 AP 非法",
        )
    t, f, n = counts["tp50"], counts["fp50"], counts["fn50"]
    divisor = 2 * t + f + n
    _require(
        _close(archived["precision"], counts["precision50"])
        and _close(archived["recall"], counts["recall50"])
        and _close(archived["F1"], 2 * t / divisor if divisor else None),
        "精确率、召回率或 F1 不一致",
    )


def _one(a: Validation):
    m = a.metrics
    curve = _curve(a.rows, m)
    details = diagnose(a.rows, a.sizes, m["threshold"], m["imgsz"])
    _agreement(details["all"], m)
    games = details["games"]
    _require(set(games) == set(m["by_game"]), "分场归档缺失或多出比赛")
    for game, c in games.items():
        pair = m["by_game"][game]
        _agreement(c, pair)
        c.update({k: pair[k] for k in ("AP50", "AP50-95", "F1")})
    return {
        "seed": a.seed,
        "train_code": a.train_code,
        "eval_code": a.eval_code,
        "config_fp": a.config_fp,
        "metrics_sha256": a.metrics_sha256,
        **{
            k: m[k]
            for k in (
                "ref",
                "model",
                "weights_sha256",
                "predictions_sha256",
                "arch",
                "predictor",
                "recipe_fp",
                "images",
                "instances",
                *MEASURES,
            )
        },
        "curve": curve,
        "scenes": {"game": games, **details["by_gt"]},
        "misses": details["all"]["misses"],
        "fp_types": details["all"]["fp_types"],
        "_reasons": [v["reason"] for v in details["objects"]],
    }


def _stat(numbers):
    present = [x for x in numbers if x is not None]
    return {
        "mean": mean(present) if len(present) == len(SEEDS) else None,
        "sd": stdev(present) if len(present) == len(SEEDS) else None,
        "n": len(present),
    }


def _paired(values, baseline):
    pairs = [None if None in (a, b) else a - b for a, b in zip(values, baseline, strict=True)]
    return {**_stat(values), "delta": _stat(pairs), "paired": pairs}


def _scenes(runs, baseline):
    rows = []
    for category in CATEGORIES:
        bins = runs[0]["scenes"][category]
        for label in bins:
            group = [v["scenes"][category][label] for v in runs]
            ref = [v["scenes"][category][label] for v in baseline]
            first = group[0]
            _require(
                all(
                    r["gt"] == first["gt"] and r.get("images") == first.get("images")
                    for r in (*group, *ref)
                ),
                "场景支持数不一致",
            )
            metrics = {
                k: _paired([v[k] for v in group], [v[k] for v in ref]) for k in SCORES if k in first
            }
            reasons = {
                key: {cause: _stat([v[key][cause] for v in group]) for cause in first[key]}
                for key in ("misses", "fp_types")
                if key in first
            }
            rows.append(
                {
                    "dimension": category,
                    "level": label,
                    "gt": first["gt"],
                    "images": first.get("images"),
                    "stats": metrics,
                    **reasons,
                }
            )
    weakest = {}
    for category in CATEGORIES:
        eligible = [row for row in rows if row["dimension"] == category and row["gt"]]
        minimum = min(row["stats"]["recall50"]["mean"] for row in eligible)
        weakest[category] = [
            {"level": r["level"], "gt": r["gt"], "recall50": minimum}
            for r in eligible
            if _close(r["stats"]["recall50"]["mean"], minimum)
        ]
    return rows, weakest


def _group(runs, ref):
    scene, weak = _scenes(runs, ref)
    curve = [_stat(v) for v in zip(*(r["curve"] for r in runs), strict=True)]
    stats = {key: _paired([v[key] for v in runs], [v[key] for v in ref]) for key in MEASURES}
    counts = {"recovered": [], "lost": []}
    for current, base in zip(runs, ref, strict=True):
        pairs = list(zip(current["_reasons"], base["_reasons"], strict=True))
        counts["recovered"].append(sum(x == "tp" and y != "tp" for x, y in pairs))
        counts["lost"].append(sum(x != "tp" and y == "tp" for x, y in pairs))
    consistent = sum(
        all(reason != "tp" for reason in record)
        for record in zip(*(r["_reasons"] for r in runs), strict=True)
    )
    causes = {
        metric: {key: _stat([r[metric][key] for r in runs]) for key in runs[0][metric]}
        for metric in ("misses", "fp_types")
    }
    return {
        "runs": [{k: v for k, v in r.items() if k != "_reasons"} for r in runs],
        "stats": stats,
        "curve": curve,
        "scenes": scene,
        "weakest_recall50": weak,
        "missed_by_all_seeds": consistent,
        "paired_objects": counts,
        **causes,
    }


def build_report(groups: dict[str, list[Validation]], *, baseline: str) -> dict:
    """输入已经逐图核验的纯验证归档。禁止用此表替代正式选模或测试。"""
    _require(
        baseline in groups
        and all(NAME.fullmatch(k) for k in groups)
        and len(set(k.casefold() for k in groups)) == len(groups),
        "组名不合法、重复或缺少基线",
    )
    protocol = None
    prepared = {}
    used = {key: set() for key in ("ref", "model", "weights_sha256")}
    for group, records in groups.items():
        _require(
            len(records) == len(SEEDS)
            and all(type(v.seed) is int for v in records)
            and sorted(v.seed for v in records) == list(SEEDS),
            "每组须完整覆盖预登记种子且不能重复",
        )
        config = None
        current = []
        for v in sorted(records, key=lambda a: a.seed):
            conditions = _conditions(v)
            m = v.metrics
            if protocol is None:
                protocol = conditions
            _require(
                fingerprint_of(protocol) == fingerprint_of(conditions),
                "数据、真值、分区、设备或评估条件不同，不能合表",
            )
            identity = (v.config_fp, m["recipe_fp"], m["arch"], m["predictor"])
            if config is None:
                config = identity
            _require(config == identity, "组内训练配方或架构不一致")
            for key, taken in used.items():
                _require(m[key] not in taken, "验证、模型或权重被重复引用")
                taken.add(m[key])
            current.append(_one(v))
        prepared[group] = current
    names = [baseline, *(k for k in groups if k != baseline)]
    result = {name: _group(prepared[name], prepared[baseline]) for name in names}
    return {
        "schema": "football-logo-validation-v1",
        "baseline": baseline,
        "seeds": list(SEEDS),
        "protocol": protocol,
        "recall_points": list(RECALL_POINTS),
        "groups": result,
        "scope": "validation_only",
        "uses_holdout": False,
    }
