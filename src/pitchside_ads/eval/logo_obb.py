"""足球广告栏标志 OBB 试验。逐裁剪图用凸四边形几何和平台的 COCO 匹配核验定位。

在按比赛隔离的验证集上以 IoU 0.50 最大化 F1。测试只读该方案。AP 始终用低置信度
预筛后的完整排序，避免被 F1 阈值截断。不识别品牌，也不评估自动裁剪的召回率。
"""

from __future__ import annotations

import re
from itertools import groupby
from typing import TYPE_CHECKING

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.run import RUN_FILE, start_run
from pitchside_ads.common.runs import find_run
from pitchside_ads.data.core.model import Sample, Split
from pitchside_ads.eval import football_holdout
from pitchside_ads.eval.gate import EvalTarget, check_gate
from pitchside_ads.eval.metrics import (
    IOU_THRESHOLDS,
    MAX_DETS,
    GroundTruth,
    ImageMatch,
    average_precision,
    match_shapes,
)
from pitchside_ads.eval.service import EvalParams
from pitchside_ads.models.predictor import PREDICTORS, load_predictor

if TYPE_CHECKING:
    import numpy as np

STAGE = "obb-eval"
GEOMETRY = "convex_quad_crop_pixels_v1"


def _quad(points: tuple[float, ...]) -> np.ndarray:
    import cv2
    import numpy as np

    if len(points) != 8:
        raise ConfigError("需要四个顶点，不能用水平外接框替代")
    quad = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad) or cv2.contourArea(quad) <= 0:
        raise ConfigError("顶点须按顺序组成非退化的凸四边形")
    return quad


def _cross(a: list[float], b: list[float], p: list[float]) -> float:
    """有向边 ab 与向量 ap 的叉积。"""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def quad_iou(a: np.ndarray, b: np.ndarray, *, crowd: bool = False) -> float:
    """连续坐标下按凸四边形各边依次裁切，避免近重合时单精度求交漏掉整块区域。"""
    import cv2

    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    # tolist 转为 Python 双精度浮点数。统一裁切边方向，使内部位于各有向边的左侧。
    polygon, clip = a.tolist(), b.tolist()
    if _cross(clip[0], clip[1], clip[2]) < 0:
        clip.reverse()
    for i, end in enumerate(clip):
        if len(polygon) < 3:
            return 0.0
        start = clip[i - 1]
        kept = []
        prev = polygon[-1]
        d0 = _cross(start, end, prev)
        for point in polygon:
            d1 = _cross(start, end, point)
            if (d0 >= 0) != (d1 >= 0):
                t = d0 / (d0 - d1)
                kept.append([prev[j] + t * (point[j] - prev[j]) for j in (0, 1)])
            if d1 >= 0:
                kept.append(point)
            prev, d0 = point, d1
        polygon = kept
    # 以交集的第一个顶点为原点作三角剖分，退化为点或线时面积为零。
    twice = sum(_cross(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1))
    intersection = min(abs(twice) / 2, area_a, area_b)
    return intersection / (area_a if crowd else area_a + area_b - intersection)


def ranked_logos(image: str, detections: list) -> list:
    """原始四角点，先按分数稳定排序并截取上限。匹配与推理使用一致的几何检查。"""
    found = sorted(detections, key=lambda d: -d[1])[:MAX_DETS]
    if any(cls != "logo" or not 0 <= score <= 1 for cls, score, _ in found):
        raise ConfigError(f"{image} 的预测类别或置信度无效")
    return [(points, score, _quad(points)) for _, score, points in found]


def _match(sample: Sample, detections: list) -> tuple[ImageMatch, dict]:
    import cv2

    gts = []
    for obj in sample.objects:
        if obj.cls != "logo" or len(obj.polygons) != 1:
            raise ConfigError(f"{sample.id} 需要逐实例的 logo 四角标注")
        gts.append(GroundTruth(_quad(obj.polygons[0]), obj.difficult or obj.crowd, obj.crowd))
    found = ranked_logos(sample.id, detections)
    dets = [(quad, score) for _, score, quad in found]
    match = match_shapes(gts, dets, area=cv2.contourArea, iou=quad_iou)
    row = {
        "image": sample.id,
        "ground_truth": [
            {"quad": o.polygons[0], "ignored": o.difficult or o.crowd} for o in sample.objects
        ],
        "detections": [
            {"quad": points, "score": score, "match50": "ignored" if ig else "tp" if tp else "fp"}
            for (points, score, _), tp, ig in zip(found, match.tp[0], match.ignored[0], strict=True)
        ],
    }
    return match, row


def _best_f1(matches: list[ImageMatch]) -> float:
    """按不同置信度从高到低整组纳入，平手保留较高阈值。"""
    total = sum(m.gt_count for m in matches)
    ranked = [
        (score, ok)
        for m in matches
        for score, ok, ig in zip(m.scores, m.tp[0], m.ignored[0], strict=True)
        if not ig
    ]
    if not total or not ranked:
        raise ConfigError("验证集没有有效标注或预测，无法校准 F1 阈值")
    ranked.sort(reverse=True)
    tp = count = 0
    best, threshold = -1.0, 0.0
    for score, group in groupby(ranked, key=lambda row: row[0]):
        for _, ok in group:
            count += 1
            tp += ok
        f1 = 2 * tp / (total + count)
        if f1 > best:
            best, threshold = f1, score
    if best <= 0:
        raise ConfigError("验证集在 IoU 0.50 下没有正确定位，不生成可测试的阈值")
    return threshold


def _summarize(matches: list[ImageMatch], frames: list[dict], threshold: float) -> dict:
    ap = [average_precision(matches, t) for t in range(len(IOU_THRESHOLDS))]
    tp = fp = fn = 0
    for m, row in zip(matches, frames, strict=True):
        active = [d["match50"] for d in row["detections"] if d["score"] >= threshold]
        hits, false = active.count("tp"), active.count("fp")
        row.update(tp=hits, fp=false, fn=m.gt_count - hits)
        tp += hits
        fp += false
        fn += m.gt_count - hits
    return {
        "images": len(frames),
        "instances": tp + fn,
        "AP50": ap[0],
        "AP50-95": sum(ap) / len(ap) if ap[0] is not None else None,
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def _game_id(sid: str) -> str:
    """已通过目录与文件名检查的裁剪图，按比赛号的整数值合并前导零。"""
    return str(int(sid.split("/")[1]))


def _games(split: Split) -> dict[str, list[str]]:
    """按比赛目录校验分组并交叉核对图名中的比赛号。"""
    owners = {}
    if split.method != "preset" or set(split.assignment.values()) != {"train", "val", "test"}:
        raise ConfigError("须保留非空的训练、验证、测试三份预设划分")
    for sid, part in split.assignment.items():
        match = re.fullmatch(r"(train|val|test)/([0-9]+)/\2_[0-9]+_[0-9]+\.png", sid)
        if not match or match[1] != part:
            raise ConfigError(f"{sid} 的划分、比赛目录或裁剪图名不一致")
        game = _game_id(sid)
        if owners.setdefault(game, part) != part:
            raise ConfigError(f"比赛 {game} 跨划分，不能评估")
    return {p: sorted(k for k, v in owners.items() if v == p) for p in ("train", "val", "test")}


def _identity(target: EvalTarget) -> dict:
    card, version = target.model.card, target.version
    settings, fps = version.info["settings"], version.info["fingerprints"]
    if (
        card.simulated
        or not card.predictor
        or PREDICTORS.entry(card.predictor).meta.get("simulated")
        or version.dataset != "football-logo-ee"
        or card.classes != ["logo"]
        or card.task != "obb"
        or settings.get("task") != "obb"
        or settings.get("source", {}).get("format") != "yolo"
        or settings.get("split", {}).get("method") != "preset"
    ):
        raise ConfigError("仅支持真实 football-logo-ee 单类 logo 旋转框模型")
    train = read_json(target.model.dir / RUN_FILE)
    split = version.split()
    if (
        train["ref"] != card.ref
        or train["stage"] != "train"
        or train["status"] != "succeeded"
        or train["inputs"].get("dataset") != card.dataset
        or train["inputs"].get("dataset_fp") != card.dataset_fp
        or fps["dataset"] != card.dataset_fp
        or target.other_data
        or sorted(s.id for s in target.samples) != split.ids(target.part)
        or any(s.status == "unlabeled" for s in target.samples)
    ):
        raise ConfigError("训练记录、版本或标注与模型卡不符")
    return {
        "geometry": GEOMETRY,
        "model": card.ref,
        "weights_sha256": hash_file(target.model.weights),
        "predictor": card.predictor,
        "arch": card.arch,
        "imgsz": card.imgsz,
        "dataset": card.dataset,
        "dataset_fp": card.dataset_fp,
        "split_fp": fps["split"],
        "recipe_fp": train["inputs"].get("recipe_fp"),
        "games": _games(split),
    }


def _freeze(key: str, identity: dict) -> dict:
    run = find_run(key)
    path = get_workspace() / run["dir"] / "metrics.json"
    if (
        run["stage"] != STAGE
        or run["status"] != "succeeded"
        or run["summary"].get("part") != "val"
        or not path.is_file()
        or hash_file(path) != run["summary"].get("metrics_sha256")
    ):
        raise ConfigError("须指定成功且结果完整的 OBB 验证运行")
    frozen = read_json(path)
    if (
        frozen["part"] != "val"
        or frozen["ref"] != run["ref"]
        or frozen["thresholds_from"] != run["ref"]
        or frozen["threshold"] != run["summary"]["threshold"]
        or not path.with_name("predictions.jsonl").is_file()
        or frozen.get("predictions_sha256") != hash_file(path.with_name("predictions.jsonl"))
        or not frozen.get("tp")
        or frozen.get("operator") != ">="
        or frozen.get("iou_thresholds") != list(IOU_THRESHOLDS)
        or any(frozen.get(k) != v for k, v in identity.items())
    ):
        raise ConfigError("验证运行的模型、数据版本或阈值发生变化")
    return frozen


def evaluate_logo_obb(
    model: str, *, part: str = "val", calibration: str | None = None, device: str = ""
) -> dict:
    """只在 val 选择阈值，test 禁止调参，不改写模型卡和别名。"""
    if not ((part == "val" and calibration is None) or (part == "test" and calibration)):
        raise ConfigError("仅验证集可以校准，测试集必须指定 --calibration")
    target = check_gate(model, part="val")
    identity = _identity(target)
    frozen = _freeze(calibration, identity) if calibration else None
    if frozen:
        params = frozen["params"]
        if device and device != params["device"]:
            raise ConfigError("测试设备须与验证时一致")
        decision = football_holdout.authorize(frozen, STAGE)
        target = check_gate(model, part="test")
        if _identity(target) != identity:
            raise ConfigError("核对校准期间，模型或数据版本发生变化")
    else:
        defaults = EvalParams()
        params = {
            "conf": defaults.conf,
            "iou": defaults.iou,
            "max_det": MAX_DETS,
            "batch": 1,
            "rect": True,
            "imgsz": identity["imgsz"],
            "device": device,
        }
    config = {
        **identity,
        "task": "obb",
        "simulated": False,
        "part": part,
        "params": params,
        "iou_thresholds": list(IOU_THRESHOLDS),
        "operator": ">=",
        "half": False,
    }
    with start_run(STAGE, dataset=target.version.dataset, config=config) as run:
        for key in ("model", "weights_sha256", "dataset", "dataset_fp", "split_fp"):
            run.add_input(key, identity[key])
        if frozen:
            run.add_input("calibration", frozen["ref"])
        runner = load_predictor(target.model, **params)
        predict = getattr(runner, "predict_quads", None)
        if not callable(predict):
            raise ConfigError("预测器不支持原生四角点")
        if frozen:
            football_holdout.claim(run, decision)
        matches, frames = [], []
        for sample in target.samples:
            match, row = _match(sample, predict(target.images / sample.id))
            if frozen and runner.obb_device != frozen["device"]:
                raise ConfigError("实际设备与验证时不一致")
            matches.append(match)
            frames.append(row)
        if hash_file(target.model.weights) != identity["weights_sha256"]:
            raise ConfigError("评估过程中模型权重已变化")
        threshold = frozen["threshold"] if frozen else _best_f1(matches)
        result = _summarize(matches, frames, threshold)
        by_game = {}
        for game in identity["games"][part]:
            selected = [
                (m, f) for m, f in zip(matches, frames, strict=True) if _game_id(f["image"]) == game
            ]
            by_game[game] = _summarize(
                [m for m, _ in selected], [f for _, f in selected], threshold
            )
        comparable = fingerprint_of(
            [GEOMETRY, identity["dataset"], identity["split_fp"], part, params]
        )
        run.add_input("comparable", comparable)
        report = {
            **config,
            **result,
            "ref": run.ref,
            "device": runner.obb_device,
            "comparable": comparable,
            "by_game": by_game,
            "selection": "frozen" if frozen else "max(F1@0.50, threshold)",
            "thresholds_from": frozen["ref"] if frozen else run.ref,
        }
        predictions = run.path("predictions.jsonl")
        write_jsonl(predictions, frames)
        report["predictions_sha256"] = hash_file(predictions)
        output = run.path("metrics.json")
        write_json(output, report)
        run.summary.update(**result, part=part, metrics_sha256=hash_file(output))
        return report
