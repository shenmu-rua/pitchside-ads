"""SoccerNet 可见广告栏像素评估。以原始索引 1 为真值，避免多边形近似和水平框误差。

单类分割每帧共用一份预测结果，按置信度合并实例或按像素概率二值化。同一版本的验证集最大化总交/总并，
平手取较高阈值。测试只加载成功的验证记录，不写模型卡。没有空帧时不能估计无栏误检率。
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_folder, fingerprint_of, hash_file
from pitchside_ads.common.paths import get_workspace, raw_source_dir
from pitchside_ads.common.run import RUN_FILE, start_run
from pitchside_ads.common.runs import find_run
from pitchside_ads.data.core.config import load_dataset_config
from pitchside_ads.data.core.fingerprints import raw_fingerprint
from pitchside_ads.data.core.model import Sample
from pitchside_ads.data.core.origin import source_part
from pitchside_ads.eval import football_holdout
from pitchside_ads.eval.gate import EvalTarget, check_gate
from pitchside_ads.eval.service import EvalParams
from pitchside_ads.models.predictor import PREDICTORS, load_predictor

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)
STAGE = "mask-eval"
SCHEMA = "soccernet-board-union-v1"


def _source(target: EvalTarget) -> tuple[Path, dict]:
    """check_gate 已核对权重、版本、导出、类别顺序。另核对训练记录和评估所用的原始索引图。"""
    entry, version = target.model, target.version
    card = entry.card
    fps, settings = version.info["fingerprints"], version.info["settings"]
    if (
        card.simulated
        or not card.predictor
        or PREDICTORS.entry(card.predictor).meta.get("simulated")
        or card.task != "segment"
        or card.classes != ["board"]
        or settings.get("task") != "segment"
        or settings.get("source", {}).get("format") != "soccernet_board"
    ):
        raise ConfigError("须使用真实的 SoccerNet 单类 board 分割模型")
    train = read_json(entry.dir / RUN_FILE)
    if (
        train["status"] != "succeeded"
        or train["ref"] != card.ref
        or train["stage"] != "train"
        or train["inputs"].get("dataset") != card.dataset
        or train["inputs"].get("dataset_fp") != card.dataset_fp
        or card.dataset_fp != fps["dataset"]
        or target.other_data
    ):
        raise ConfigError("模型卡与训练记录或数据指纹不一致")
    split = version.split()
    if (
        settings["split"]["method"] != "preset"
        or split.method != "preset"
        or set(split.assignment.values()) != {"train", "val", "test"}
        or any(source_part(sid) != part for sid, part in split.assignment.items())
        or sorted(s.id for s in target.samples) != split.ids(target.part)
        or any(s.status == "unlabeled" for s in target.samples)
    ):
        raise ConfigError("须使用完整、有标注的官方预设划分")
    raw = raw_source_dir(load_dataset_config(version.dataset).source.dir)
    if raw_fingerprint(raw) != fps["raw"]:
        raise ConfigError("原始数据指纹已变化，无法使用原始掩膜评估")
    labels = raw / "labels"
    if {p.relative_to(labels).as_posix() for p in labels.glob("*/*.png")} != set(split.assignment):
        raise ConfigError("预设划分与原始索引掩膜清单不一致")
    return labels, {
        "schema": SCHEMA,
        "model": card.ref,
        "arch": card.arch,
        "recipe_fp": train["inputs"].get("recipe_fp"),
        "training_commit": train["code"].get("git_commit"),
        "predictor": card.predictor,
        "weights_sha256": hash_file(entry.weights),
        "dataset": card.dataset,
        "dataset_fp": card.dataset_fp,
        "raw_fp": fps["raw"],
        "split_fp": fps["split"],
        "imgsz": card.imgsz,
    }


def _label(path: Path, sample: Sample) -> tuple[np.ndarray, str]:
    """索引 2、3 只用于按整帧分组，不断言与目标相交。"""
    import numpy as np

    with Image.open(path) as image:
        if (
            image.mode != "P"
            or image.size != (sample.width, sample.height)
            or image.getextrema()[1] > 3
        ):
            raise ConfigError(f"{sample.id} 缺少与原图同尺寸的 0–3 索引掩膜")
        indices = np.asarray(image)
    truth = indices == 1
    scene = "board" if truth.any() else "empty"
    for index, label in ((2, "net"), (3, "occlusion")):
        if (indices == index).any():
            scene += f"+{label}"
    return truth, scene


def _instance_levels(shape, instances, thresholds):
    import numpy as np

    levels = np.zeros(shape, dtype=np.uint8)
    for cls, score, mask in instances:
        if (
            cls != "board"
            or not isinstance(mask, np.ndarray)
            or mask.shape != shape
            or not 0 <= score <= 1
            or mask.dtype not in (np.uint8, np.bool_)
            or mask.max() > 1
        ):
            raise ConfigError("预测须为置信度有效、与原图同尺寸的 board 二值掩膜")
        level = bisect_right(thresholds, score)
        if level:
            np.maximum(levels, level, out=levels, where=mask.astype(bool, copy=False))

    return levels


def _check_probabilities(shape, probabilities):
    import numpy as np

    if (
        not isinstance(probabilities, np.ndarray)
        or probabilities.shape != shape
        or probabilities.dtype not in (np.float32, np.float64)
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ConfigError("预测须为与原图同尺寸、范围 [0, 1] 的有限浮点概率图")


def binary_union(shape, output, threshold: float, *, dense: bool):
    """正式推理的原图二值并集。与验证共用输入检查和 ≥ 规则，不需要真实标注。"""
    if not dense:
        return _instance_levels(shape, output, [threshold]) > 0
    _check_probabilities(shape, output)
    return output >= output.dtype.type(threshold)


def _score_frame(
    truth: np.ndarray,
    instances: list[tuple[str, float, np.ndarray]],
    thresholds: Sequence[float],
) -> tuple[np.ndarray, list[dict]]:
    """每个像素存覆盖它的最高分所通过的阈值个数。直方图后缀和即各阈值的并集面积。"""
    levels = _instance_levels(truth.shape, instances, thresholds)
    return _summarize_levels(truth, levels, thresholds)


def _score_probabilities(truth: np.ndarray, probabilities: np.ndarray, thresholds: Sequence[float]):
    """不生成 19 份二值图。浮点阈值转换为和模型概率相同的精度，等号保留。"""
    import numpy as np

    _check_probabilities(truth.shape, probabilities)
    grid = np.asarray(thresholds, dtype=probabilities.dtype)
    levels = np.searchsorted(grid, probabilities, side="right").astype(np.uint8)
    return _summarize_levels(truth, levels, thresholds)


def _probability_model(identity: dict) -> bool:
    """从注册的能力决定如何抽取并集，保持旧实例评估的配置不变。"""
    name = identity.get("predictor")
    return bool(name and PREDICTORS.entry(name).meta.get("mask_kind") == "probability")


def _dense_keys(params: dict) -> set[str]:
    """兼容单次预测旧记录。显式保存的镜像字段只能为布尔真值。"""
    if not isinstance(params, dict) or ("hflip" in params and params["hflip"] is not True):
        raise ConfigError("镜像校准参数 hflip 无效")
    return {"device", "imgsz"} | ({"hflip"} if "hflip" in params else set())


def _mask_adapter(runner, dense: bool):
    method = "predict_probabilities" if dense else "predict_masks"
    predict = getattr(runner, method, None)
    if not callable(predict):
        raise ConfigError("当前预测器不支持原图掩膜")
    return predict, _score_probabilities if dense else _score_frame


def _summarize_levels(truth: np.ndarray, levels: np.ndarray, thresholds: Sequence[float]):
    import numpy as np

    def counts(pixels):
        hist = np.bincount(pixels, minlength=len(thresholds) + 1)
        return hist[:0:-1].cumsum()[::-1].tolist()

    target = int(truth.sum())
    rows = []
    for pred, hit in zip(counts(levels.ravel()), counts(levels[truth]), strict=True):
        union = target + pred - hit
        rows.append(
            {
                "target_pixels": target,
                "predicted_pixels": pred,
                "intersection": hit,
                "union": union,
                "iou": hit / union if union else None,
            }
        )
    return levels, rows


def _metrics(rows: list[dict]) -> dict:
    """全局 IoU 包含空帧误检像素。正帧平均只取有栏面的帧，空对空不计为满分。"""
    positives = [r for r in rows if r["target_pixels"]]
    empty = len(rows) - len(positives)
    false_positives = sum(not r["target_pixels"] and r["predicted_pixels"] > 0 for r in rows)
    hit = sum(r["intersection"] for r in rows)
    union = sum(r["union"] for r in rows)
    pred = sum(r["predicted_pixels"] for r in rows)
    target = sum(r["target_pixels"] for r in rows)
    return {
        "images": len(rows),
        "positive_images": len(positives),
        "empty_images": empty,
        "empty_false_positives": false_positives,
        "empty_fp_rate": false_positives / empty if empty else None,
        "missed_positive_images": sum(r["intersection"] == 0 for r in positives),
        "intersection": hit,
        "union": union,
        "false_positive_pixels": pred - hit,
        "false_negative_pixels": target - hit,
        "global_iou": hit / union if union else None,
        "mean_positive_iou": sum(r["iou"] for r in positives) / len(positives)
        if positives
        else None,
        "pixel_precision": hit / pred if pred else None,
        "pixel_recall": hit / target if target else None,
    }


def _by_scene(rows: list[dict]) -> dict:
    scenes = {}
    for name in sorted({r["scene"] for r in rows}):
        group = [r for r in rows if r["scene"] == name]
        if group[0]["target_pixels"]:
            example = min(group, key=lambda r: r["iou"])
        else:
            example = max(group, key=lambda r: r["predicted_pixels"])
        scenes[name] = {**_metrics(group), "worst_image": example["image"]}
    return scenes


def _best(sweep: list[dict]) -> dict:
    if not sweep[0]["positive_images"]:
        raise ConfigError("验证集没有含广告栏的正帧，无法选择阈值")
    return max(sweep, key=lambda r: (r["global_iou"], r["threshold"]))


def _calibration(key: str, identity: dict) -> dict:
    """仅接受平台成功运行过的同模型、同版本验证结果，校验摘要并复核选择规则。"""
    run = find_run(key)
    source = get_workspace() / run["dir"] / "metrics.json"
    if (
        run["stage"] != STAGE
        or run["status"] != "succeeded"
        or run["summary"].get("part") != "val"
        or not source.is_file()
        or hash_file(source) != run["summary"].get("metrics_sha256")
    ):
        raise ConfigError("须指定成功且结果完整的掩膜验证运行")
    record = read_json(source)
    if (
        record["ref"] != run["ref"]
        or record["part"] != "val"
        or record["thresholds_from"] != run["ref"]
        or any(record.get(k) != v for k, v in identity.items())
        or record["threshold"] != _best(record["sweep"])["threshold"]
        or record["threshold"] != run["summary"]["threshold"]
    ):
        raise ConfigError("校准记录的模型、数据版本、划分或阈值不一致")
    params = record.get("params")
    if (
        not isinstance(params, dict)
        or (
            _probability_model(identity)
            and (
                set(params) != _dense_keys(params)
                or type(params.get("imgsz")) is not int
                or params["imgsz"] != identity["imgsz"]
                or not isinstance(params.get("device"), str)
            )
        )
        or (not _probability_model(identity) and "hflip" in params)
    ):
        raise ConfigError("校准记录的掩膜推理参数不一致")
    # 首版归档只有指标摘要。新记录同时绑定逐帧明细和入选阈值下的全部 PNG。
    if "predictions_sha256" in record or "masks_fp" in record:
        rows, masks = source.parent / "predictions.jsonl", source.parent / "masks"
        if (
            not rows.is_file()
            or not masks.is_dir()
            or hash_file(rows) != record.get("predictions_sha256")
            or fingerprint_folder(masks) != record.get("masks_fp")
        ):
            raise ConfigError("校准记录的逐帧预测或掩膜已变化")
    return record


def evaluate_board_masks(
    model: str,
    *,
    part: str = "val",
    calibration: str | None = None,
    thresholds: Sequence[float] | None = None,
    nms_iou: float | None = None,
    max_det: int | None = None,
    device: str = "",
    hflip: bool | None = None,
) -> dict[str, Any]:
    """验证集上选阈值，测试集仅执行冻结的单个阈值。原始训练模型卡及别名保持不变。"""
    if hflip is not None and (part != "val" or type(hflip) is not bool):
        raise ConfigError("水平镜像参数只接受验证阶段的布尔值，测试从校准归档继承")
    provided_nms = nms_iou is not None or max_det is not None
    if part == "val":
        if calibration is not None or not thresholds or not all(0 < t < 1 for t in thresholds):
            raise ConfigError("验证时只接受 (0, 1) 内的候选置信度，不接受校准记录")
        grid = sorted(set(thresholds))
        nms_iou = EvalParams().iou if nms_iou is None else nms_iou
        max_det = EvalParams().max_det if max_det is None else max_det
        if len(grid) > 255 or not 0 < nms_iou <= 1 or type(max_det) is not int or max_det < 1:
            raise ConfigError("最多 255 个阈值，NMS IoU 须在 (0, 1]，max_det 须为正整数")
    elif (
        part != "test"
        or not calibration
        or any(v is not None for v in (thresholds, nms_iou, max_det))
    ):
        raise ConfigError("测试集只能使用验证运行冻结的阈值与 NMS 参数")

    # 先拿验证身份核对校准。未通过之前不向评估器提供测试样本。
    target = check_gate(model, part="val")
    labels, identity = _source(target)
    dense = _probability_model(identity)
    if hflip and not dense:
        raise ConfigError("只有稠密像素概率模型能做水平镜像平均")
    if dense and provided_nms:
        raise ConfigError("像素概率模型不使用 NMS 或实例数上限")
    if part == "test":
        frozen = _calibration(calibration, identity)
        grid = [frozen["threshold"]]
        params = frozen["params"]
        if device and device != params["device"]:
            raise ConfigError("测试推理设备须与校准时一致")
        decision = football_holdout.authorize(frozen, STAGE)
        target = check_gate(model, part="test")
        if _source(target) != (labels, identity):
            raise ConfigError("核对校准期间，模型或数据版本发生变化")
    elif dense:
        params = {"device": device, "imgsz": identity["imgsz"]}
        if hflip:
            params["hflip"] = True
    else:
        # 框架按 > conf 预筛，设置得比最小候选低，以便完整保留等于候选阈值的实例。
        params = {
            "conf": grid[0] / 2,
            "iou": nms_iou,
            "max_det": max_det,
            "device": device,
            "imgsz": identity["imgsz"],
            "batch": 1,
            "rect": True,
        }

    config = {
        **identity,
        "part": part,
        "params": params,
        "thresholds": grid,
        "retina_masks": not dense,
        "half": False,
        "operator": ">=",
    }
    with start_run(STAGE, dataset=target.version.dataset, config=config) as run:
        for name in ("model", "dataset", "dataset_fp", "raw_fp", "split_fp", "weights_sha256"):
            run.add_input(name, identity[name])
        if part == "test":
            run.add_input("calibration", frozen["ref"])
        runner = load_predictor(target.model, **params)
        predict, score = _mask_adapter(runner, dense)
        if part == "test":
            football_holdout.claim(run, decision)
        scores = [[] for _ in grid]
        with TemporaryDirectory(dir=run.dir) as work:
            for index, sample in enumerate(target.samples):
                truth, scene = _label(labels / sample.id, sample)
                levels, results = score(truth, predict(target.images / sample.id), grid)
                if part == "test" and runner.mask_device != frozen["device"]:
                    raise ConfigError("实际推理设备与验证时不一致")
                Image.fromarray(levels).save(Path(work) / f"{index}.png")
                for rows, result in zip(scores, results, strict=True):
                    rows.append({"image": sample.id, "scene": scene, **result})
            sweep = [
                {"threshold": t, **_metrics(rows)} for t, rows in zip(grid, scores, strict=True)
            ]
            chosen = _best(sweep) if part == "val" else sweep[0]
            selected = grid.index(chosen["threshold"])
            frames = scores[selected]
            write_jsonl(run.path("predictions.jsonl"), frames)
            # 所有阈值共享同一份对齐后的结果。只归档最终二值并集，测试集不生成候选结果。
            for index, row in enumerate(frames):
                with Image.open(Path(work) / f"{index}.png") as levels:
                    levels.point(lambda k: 255 if k > selected else 0).save(
                        run.path("masks", row["image"])
                    )

        if hash_file(target.model.weights) != identity["weights_sha256"]:
            raise ConfigError("评估过程中模型权重已变化")
        comparable = fingerprint_of(
            {
                "schema": SCHEMA,
                "part": part,
                "dataset": identity["dataset"],
                "split_fp": identity["split_fp"],
                "params": params,
                "thresholds": grid,
            }
        )
        run.add_input("comparable", comparable)
        report = {
            **config,
            **chosen,
            "ref": run.ref,
            "task": "segment",
            "geometry": "visible_board_mask_union",
            "simulated": False,
            "device": runner.mask_device,
            "comparable": comparable,
            "thresholds_from": run.ref if part == "val" else frozen["ref"],
            "selection": "max(global_iou, threshold)" if part == "val" else "frozen",
            "scenes": _by_scene(frames),
            "predictions_sha256": hash_file(run.dir / "predictions.jsonl"),
            "masks_fp": fingerprint_folder(run.dir / "masks"),
        }
        if part == "val":
            report["sweep"] = sweep
        output = run.path("metrics.json")
        write_json(output, report)
        run.summary.update(**chosen, part=part, metrics_sha256=hash_file(output))
        logger.info(
            "%s 的 %d 帧原图掩膜评估已归档，阈值 %s", part, len(frames), chosen["threshold"]
        )
        return report
