"""冻结模型在逐帧复核的无栏全帧上的补充核对。独立存档，禁止扫阈值或合并官方指标。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_yaml, write_json, write_jsonl
from pitchside_ads.common.fingerprint import fingerprint_of, hash_file
from pitchside_ads.common.paths import area_dir
from pitchside_ads.common.run import start_run
from pitchside_ads.eval import board_masks, football_holdout
from pitchside_ads.eval.gate import check_gate
from pitchside_ads.models.predictor import load_predictor

STAGE = "mask-negatives"
SCHEMA = "exposure-board-negatives-v1"
MANIFEST = "football-board-negatives.yaml"
MANIFEST_DATASET = football_holdout.BOARD
# 锁定来源、文件名、逐帧 SHA-256、分辨率和复核说明。变更清单需明确重新立项。
MANIFEST_FP = "fp1:sha256:b68f06aee7f3fca339397135b6aee5c6a49aa9a6dc05aad4d25d5003e99cf069"


def _inputs() -> tuple[dict, Path]:
    """在加载预测器前核对全部原图。只读清单内的 JPEG，不使用标志标注。"""
    manifest = read_yaml(area_dir("configs") / "sources" / MANIFEST)
    if fingerprint_of(manifest) != MANIFEST_FP:
        raise ConfigError("无栏补充样本清单与冻结版本不符")
    root = area_dir("cache") / "sources" / "exposure" / manifest["split"] / "images"
    for frame in manifest["frames"]:
        image = root / f"{frame['stem']}.jpg"
        if not image.is_file() or hash_file(image) != frame["sha256"]:
            raise ConfigError(f"{image.name} 缺失或 SHA-256 不符")
        with Image.open(image) as im:
            if (
                im.format != "JPEG"
                or list(im.size) != manifest["size"]
                or im.getexif().get(274, 1) != 1
            ):
                raise ConfigError(f"{image.name} 格式、分辨率或方向不符")
    return manifest, root


def _counts(rows: list[dict]) -> dict:
    """一帧中通过冻结阈值的掩膜并集非空即计一次。"""
    return {
        "images": len(rows),
        "empty_false_positives": sum(r["false_positive"] for r in rows),
        "false_positive_pixels": sum(r["predicted_pixels"] for r in rows),
    }


def evaluate_board_negatives(model: str, *, calibration: str) -> dict:
    """仅读取已成功的掩膜验证运行。禁止改设备、调阈值或写回模型卡。"""
    if not calibration:
        raise ConfigError("须给出冻结的掩膜验证运行")
    target = check_gate(model, part="val")
    _, identity = board_masks._source(target)
    if identity["dataset"] != MANIFEST_DATASET:
        raise ConfigError("固定无栏清单仅供对应发布版本的获选分割模型核验")
    frozen = board_masks._calibration(calibration, identity)
    params = frozen["params"]
    threshold = frozen["threshold"]
    dense = board_masks._probability_model(identity)
    retina_masks = not dense
    expected = board_masks._dense_keys(params) if dense else {"imgsz", "device"}
    if not dense:
        expected.update(("conf", "iou", "batch", "max_det", "rect"))
    if (
        frozen.get("simulated") is not False
        or frozen.get("retina_masks") is not retina_masks
        or frozen.get("half") is not False
        or frozen.get("operator") != ">="
        or set(params) != expected
        or params["imgsz"] != identity["imgsz"]
        or not 0 <= params.get("conf", 0) < threshold < 1
    ):
        raise ConfigError("验证运行的掩膜推理设置不一致")
    decision = football_holdout.authorize(frozen, STAGE)
    manifest, root = _inputs()
    config = {
        **identity,
        "schema": SCHEMA,
        "calibration_schema": identity["schema"],
        "part": "external-negatives",
        "selection": "frozen",
        "thresholds_from": frozen["ref"],
        "threshold": threshold,
        "params": params,
        "retina_masks": not dense,
        "half": False,
        "operator": ">=",
        "manifest_fp": MANIFEST_FP,
        "calibration_fp": fingerprint_of(frozen),
        "device": frozen["device"],
    }
    with start_run(STAGE, dataset=target.version.dataset, config=config) as run:
        for key in (
            "model",
            "dataset",
            "dataset_fp",
            "raw_fp",
            "split_fp",
            "weights_sha256",
            "manifest_fp",
            "calibration_fp",
        ):
            run.add_input(key, config[key])
        run.add_input("calibration", frozen["ref"])
        write_json(run.path("manifest.json"), manifest)
        runner = load_predictor(target.model, **params)
        predict, score = board_masks._mask_adapter(runner, dense)
        import numpy as np

        truth = np.zeros(tuple(reversed(manifest["size"])), dtype=bool)
        rows = []
        football_holdout.claim(run, decision)
        for frame in manifest["frames"]:
            stem = frame["stem"]
            path = root / f"{stem}.jpg"
            levels, [result] = score(truth, predict(path), [threshold])
            if runner.mask_device != frozen["device"]:
                raise ConfigError("实际推理设备与验证时不一致")
            mask = run.path("masks", f"{stem}.png")
            Image.fromarray(levels * 255).save(mask)
            rows.append(
                {
                    **frame,
                    "match": stem.partition("_")[0],
                    "image": path.name,
                    "predicted_pixels": result["predicted_pixels"],
                    "false_positive": result["predicted_pixels"] > 0,
                    "mask_sha256": hash_file(mask),
                }
            )
        if hash_file(target.model.weights) != identity["weights_sha256"]:
            raise ConfigError("评估过程中模型权重已变化")
        _inputs()
        predictions = run.path("predictions.jsonl")
        write_jsonl(predictions, rows)
        counts = _counts(rows)
        report = {
            **config,
            **counts,
            "ref": run.ref,
            "task": "segment",
            "geometry": "visible_board_mask_union",
            "simulated": False,
            "predictions_sha256": hash_file(predictions),
            "matches": {
                match: _counts([r for r in rows if r["match"] == match])
                for match in sorted({r["match"] for r in rows})
            },
            "scope": "逐帧筛选的无栏帧含同镜头近邻帧，仅报告本清单计数，不估算总体误报率。",
        }
        output = run.path("metrics.json")
        write_json(output, report)
        run.summary.update(
            **counts, part=config["part"], threshold=threshold, metrics_sha256=hash_file(output)
        )
        return report
