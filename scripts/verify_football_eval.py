"""在 CPU 上复核既有 mask-eval / obb-eval 归档，不创建运行，不加载预测器。

分割仅保存入选阈值的掩膜。该档逐像素重算，其余候选仅核对统计关系和选优。
早期分割记录缺少预测摘要，可传入另存的 --masks-fp 与 --predictions-sha256。
"""

from pathlib import Path

import click
from PIL import Image

from pitchside_ads.common.errors import ConfigError, ExitCode, PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml
from pitchside_ads.common.fingerprint import (
    canonical_json,
    fingerprint_folder,
    fingerprint_of,
    hash_file,
)
from pitchside_ads.common.paths import run_dir
from pitchside_ads.common.run import CONFIG_FILE, RUN_FILE
from pitchside_ads.common.runs import RUN_REF
from pitchside_ads.eval import board_masks, football_holdout, logo_obb
from pitchside_ads.eval.gate import EvalTarget, GateError, check_gate
from pitchside_ads.eval.metrics import IOU_THRESHOLDS, MAX_DETS
from pitchside_ads.eval.service import METRICS, PREDICTIONS, EvalParams
from pitchside_ads.models.card import read_card


def _check(ok, message):
    if not ok:
        raise ConfigError(message)


def _same(actual: dict, expected: dict, label: str):
    # JSON 归档把元组转为数组。严格区分布尔值与整数，避免 False == 0。
    _check(isinstance(actual, dict), f"{label} 应为对象")
    if canonical_json(actual) != canonical_json(expected):
        fields = sorted(
            k
            for k in actual.keys() | expected.keys()
            if k not in actual
            or k not in expected
            or canonical_json(actual[k]) != canonical_json(expected[k])
        )
        raise ConfigError(f"{label} 不一致，涉及 {', '.join(fields)}")


def _run(ref: str, stages: tuple[str, ...]) -> tuple[Path, dict]:
    _check(isinstance(ref, str) and RUN_REF.fullmatch(ref), "须指定完整运行引用")
    dataset, stage, run_id = ref.split("/")
    _check(stage in stages, f"运行阶段应为 {' 或 '.join(stages)}")
    folder = run_dir(stage, run_id, dataset)
    info = read_json(folder / RUN_FILE)
    _check(
        (info["ref"], info["dataset"], info["stage"], info["run_id"])
        == (ref, dataset, stage, run_id)
        and info["status"] == "succeeded"
        and info["error"] is None,
        f"{ref} 的身份或完成状态不符",
    )
    return folder, info


def _target(model: str, part: str, dataset: str, release: str) -> EvalTarget:
    folder, train = _run(model, ("train",))
    card = read_card(folder)
    summary = train["summary"]
    _check(
        train["dataset"] == dataset
        and card.ref == model
        and card.dataset == release
        and summary.get("arch", card.arch) == card.arch
        and summary.get("weights", card.weights["best"]) == card.weights["best"]
        and (folder / card.weights["best"]).resolve().is_relative_to(folder.resolve()),
        "模型卡身份或权重路径不符",
    )
    target = check_gate(model, part=part)
    _check(target.model.dir == folder and target.version.dataset == dataset, "模型与数据集归属不符")
    return target


def _sweep(report: dict, result: dict, *, sizes: list[tuple[int, int]]):
    grid, sweep = report["thresholds"], report["sweep"]
    _check(
        0 < len(grid) <= 255
        and grid == sorted(set(grid))
        and all(0 < t < 1 for t in grid)
        and [r["threshold"] for r in sweep] == grid,
        "候选阈值与扫描记录不一致",
    )
    target = result["intersection"] + result["false_negative_pixels"]
    positive, empty = result["positive_images"], result["empty_images"]
    _check(positive and target, "验证集没有含广告栏的正帧")
    # sizes 每项为（真值前景数，整帧像素数）。完全漏掉的正帧至少损失最小的几块真值，
    # 无栏帧只有报出正像素的那些帧才可能贡献 FP。各帧分辨率可以不同。
    foreground = sorted(n for n, _ in sizes if n)
    empty_sizes = sorted((size for n, size in sizes if not n), reverse=True)
    background = sum(size - n for n, size in sizes if n)
    previous = None
    for row in sweep:
        hit, fp = row["intersection"], row["false_positive_pixels"]
        missed, false = row["missed_positive_images"], row["empty_false_positives"]
        mean_iou = row["mean_positive_iou"]
        _check(
            all(type(v) is int and v >= 0 for v in (hit, fp, missed, false))
            and missed <= positive
            and positive - missed <= hit <= target - sum(foreground[:missed])
            and false <= min(empty, fp)
            and fp <= background + sum(empty_sizes[:false])
            and type(mean_iou) in (int, float)
            and 0 <= mean_iou <= (positive - missed) / positive
            and bool(mean_iou) == bool(hit)
            and (hit < target or fp > 0 or mean_iou == 1),
            "候选统计超出范围",
        )
        if previous:
            # 阈值升高只会删除像素。每多漏一帧至少失去一个 TP，每少误报一帧至少失去一个 FP。
            lost_hit = previous["intersection"] - hit
            lost_fp = previous["false_positive_pixels"] - fp
            prior_iou = previous["mean_positive_iou"]
            _check(
                0 <= missed - previous["missed_positive_images"] <= lost_hit
                and 0 <= previous["empty_false_positives"] - false <= lost_fp
                and (lost_hit > 0 or mean_iou >= prior_iou)
                and (lost_fp > 0 or mean_iou <= prior_iou),
                "候选统计不符合掩膜包含关系",
            )
        _same(
            row,
            {
                **result,
                "threshold": row["threshold"],
                "intersection": hit,
                "false_positive_pixels": fp,
                "false_negative_pixels": target - hit,
                "union": target + fp,
                "global_iou": hit / (target + fp),
                "pixel_precision": hit / (hit + fp) if hit + fp else None,
                "pixel_recall": hit / target,
                "empty_false_positives": false,
                "empty_fp_rate": false / empty if empty else None,
                "missed_positive_images": missed,
                "mean_positive_iou": row["mean_positive_iou"],
            },
            "候选统计",
        )
        previous = row
    _same(board_masks._best(sweep), result, "最优阈值或入选指标")


def _masks(target, labels, folder, rows, report, *, on_mask=None):
    import numpy as np

    root = folder / "masks"
    files = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    _check(files == {s.id for s in target.samples}, "预测掩膜文件与划分清单不一致")
    threshold = report["threshold"]
    frames = []
    for sample, row in zip(target.samples, rows, strict=True):
        truth, scene = board_masks._label(labels / sample.id, sample)
        with Image.open(root / sample.id) as image:
            _check(
                image.format == "PNG"
                and image.mode == "L"
                and image.size == (sample.width, sample.height)
                and image.n_frames == 1,
                f"{sample.id} 的掩膜格式或尺寸不符",
            )
            pixels = np.asarray(image)
        _check(((pixels == 0) | (pixels == 255)).all(), f"{sample.id} 的掩膜非二值")
        prediction = pixels == 255
        _, [counts] = board_masks._score_frame(truth, [("board", 1.0, prediction)], [threshold])
        frame = {"image": sample.id, "scene": scene, **counts}
        _same(row, frame, sample.id)
        if on_mask is not None:
            on_mask(frame.copy(), truth, prediction)
        frames.append(frame)
    result = {"threshold": threshold, **board_masks._metrics(frames)}
    extra = {
        "geometry": "visible_board_mask_union",
        "task": "segment",
        "simulated": False,
        "scenes": board_masks._by_scene(frames),
    }
    if target.part == "val":
        sizes = [
            (frame["target_pixels"], sample.width * sample.height)
            for frame, sample in zip(frames, target.samples, strict=True)
        ]
        _sweep(report, result, sizes=sizes)
        extra.update(selection="max(global_iou, threshold)", sweep=report["sweep"])
    else:
        _check(report["thresholds"] == [threshold], "测试集只能使用冻结阈值")
    keys = ("schema", "part", "dataset", "split_fp", "params", "thresholds")
    extra["comparable"] = fingerprint_of({k: report[k] for k in keys})
    return result, extra


def _quads(target, rows, report):
    matches, frames = [], []
    for sample, row in zip(target.samples, rows, strict=True):
        dets = [("logo", d["score"], d["quad"]) for d in row["detections"]]
        _check(
            len(dets) <= MAX_DETS
            and all(
                type(score) in (float, int)
                and score >= report["params"]["conf"]
                and all(type(p) in (float, int) for p in quad)
                for _, score, quad in dets
            ),
            f"{sample.id} 的预测数量、分数或四角点无效",
        )
        match, frame = logo_obb._match(sample, dets)
        matches.append(match)
        frames.append(frame)
    threshold = logo_obb._best_f1(matches) if target.part == "val" else report["threshold"]
    result = logo_obb._summarize(matches, frames, threshold)
    for frame, row in zip(frames, rows, strict=True):
        _same(row, frame, frame["image"])
    by_game = {}
    for game in report["games"][target.part]:
        pairs = [
            (m, f)
            for m, f in zip(matches, frames, strict=True)
            if logo_obb._game_id(f["image"]) == game
        ]
        by_game[game] = logo_obb._summarize([m for m, _ in pairs], [f for _, f in pairs], threshold)
    keys = ("geometry", "dataset", "split_fp", "part", "params")
    extra = {"by_game": by_game, "comparable": fingerprint_of([report[k] for k in keys])}
    if target.part == "val":
        extra["selection"] = "max(F1@0.50, threshold)"
    return result, extra


def _configuration(target: EvalTarget, info: dict, config: dict, report: dict):
    part = target.part
    is_mask = info["stage"] == board_masks.STAGE
    labels = None
    dense = False
    if is_mask:
        labels, identity = board_masks._source(target)
        dense = board_masks._probability_model(identity)
        options = {"thresholds": config["thresholds"], "retina_masks": not dense}
    else:
        identity = logo_obb._identity(target)
        options = {"task": "obb", "simulated": False, "iou_thresholds": list(IOU_THRESHOLDS)}
    sha = identity["weights_sha256"]
    _check(target.model.card.weights.get("sha256", sha) == sha, "模型卡权重 SHA-256 不符")
    params = config["params"]
    _check(
        isinstance(params["device"], str)
        and isinstance(report["device"], str)
        and report["device"],
        "缺少推理设备记录",
    )
    expected_params = {
        "batch": 1,
        "imgsz": identity["imgsz"],
        "rect": True,
        "device": params["device"],
    }
    source = info["ref"]
    if part == "test":
        source = info["inputs"]["calibration"]
        frozen = _verify(source, calibration_for=identity["model"])
        _check(
            frozen["threshold"] == report["threshold"] and frozen["device"] == report["device"],
            "测试阈值或实际设备偏离验证记录",
        )
        expected_params = frozen["params"]
    elif dense:
        expected_params = {"imgsz": identity["imgsz"], "device": params["device"]}
        if "hflip" in board_masks._dense_keys(params):
            expected_params["hflip"] = True
    elif is_mask:
        _check(
            0 < params["iou"] <= 1
            and type(params["max_det"]) is int
            and params["max_det"] >= 1
            and config["thresholds"],
            "分割评估参数无效",
        )
        expected_params.update(
            conf=config["thresholds"][0] / 2, iou=params["iou"], max_det=params["max_det"]
        )
    else:
        defaults = EvalParams()
        expected_params.update(conf=defaults.conf, iou=defaults.iou, max_det=MAX_DETS)
    _same(
        config,
        {
            **identity,
            **options,
            "part": part,
            "params": expected_params,
            "operator": ">=",
            "half": False,
        },
        CONFIG_FILE,
    )
    expected = {**config, "ref": info["ref"], "device": report["device"], "thresholds_from": source}
    if part == "test":
        expected["selection"] = "frozen"
    return labels, expected


def _verify(
    ref: str,
    *,
    calibration_for: str | None = None,
    mask_part=None,
    on_mask=None,
    on_logo_val=None,
    logo_holdout: bool = False,
) -> dict:
    folder, info = _run(ref, (board_masks.STAGE, logo_obb.STAGE))
    inputs, summary = info["inputs"], info["summary"]
    model, part = inputs["model"], summary["part"]
    _check(part in ("val", "test"), "评估划分无效")
    if on_logo_val is not None:
        _check(
            info["stage"] == logo_obb.STAGE and part == "val",
            "三种子标志诊断只允许 obb-eval 验证运行",
        )
    if mask_part is not None or on_mask is not None:
        _check(
            info["stage"] == board_masks.STAGE and part == mask_part,
            "须提供所选分区的 mask-eval 运行",
        )
    if calibration_for is not None:
        _check(part == "val" and model == calibration_for, "须引用同模型的验证运行")
    metrics_sha = hash_file(folder / METRICS)
    _check(metrics_sha == summary["metrics_sha256"], "metrics.json 摘要不符")
    report = read_json(folder / METRICS)
    config = read_yaml(folder / CONFIG_FILE)
    _check(
        report["ref"] == ref
        and report["part"] == config["part"] == part
        and report["model"] == config["model"] == model
        and report["dataset"] == config["dataset"] == inputs["dataset"],
        "归档的运行、划分、模型或版本不一致",
    )
    # 先核对执行凭据和全部输入，避免未获授权的归档触发测试样本读取或真值回调。
    is_mask = info["stage"] == board_masks.STAGE
    keys = ["model", "dataset", "dataset_fp", "split_fp", "weights_sha256", "comparable"]
    if is_mask:
        keys.append("raw_fp")
    lineage = {k: report[k] for k in keys}
    if part == "test":
        lineage["calibration"] = report["thresholds_from"]
        lineage.update(football_holdout.audit(report, info))
    _same(inputs, lineage, "运行输入")
    if logo_holdout:
        _check(
            part == "test"
            and info["stage"] == logo_obb.STAGE
            and inputs["dataset"] == football_holdout.LOGO
            and report["selection"] == "frozen"
            and type(report["threshold"]) in (int, float)
            and "choice_fp" in lineage
            and "choice_commit" in lineage,
            "仅可诊断预注册标志版本已计次的冻结测试运行",
        )
    target = _target(model, part, info["dataset"], inputs["dataset"])
    labels, expected = _configuration(target, info, config, report)
    # 旧分割记录没有文件摘要。缺少任一新字段时不能冒充完整的新记录。
    path = folder / PREDICTIONS
    hashes = {"predictions_sha256": hash_file(path)}
    if is_mask:
        hashes["masks_fp"] = fingerprint_folder(folder / "masks")
    archived = not is_mask or bool(hashes.keys() & report.keys())
    if archived:
        for key, value in hashes.items():
            _check(report.get(key) == value, f"{key} 摘要不符")
        expected.update(hashes)
    rows = read_jsonl(path)
    # 公共 JSONL 读取器允许跳过末行残片；成功运行的最终归档不应含残片。
    with path.open("rb") as stream:
        _check(len(rows) == len(target.samples) == sum(1 for _ in stream), "预测记录行数不符")
    if is_mask:
        result, extra = _masks(target, labels, folder, rows, report, on_mask=on_mask)
    else:
        result, extra = _quads(target, rows, report)
    _same(report, {**expected, **result, **extra}, METRICS)
    _same(summary, {**result, "part": part, "metrics_sha256": metrics_sha}, "运行摘要")
    if on_logo_val is not None or logo_holdout:
        sizes = {s.id: (s.width, s.height) for s in target.samples}
        if logo_holdout:
            from pitchside_ads.eval.logo_errors import holdout_summary

            summary = {**summary, "diagnosis": holdout_summary(rows, sizes, report)}
        else:
            on_logo_val(rows, sizes, report)
    return {
        "ok": True,
        "ref": ref,
        **lineage,
        **summary,
        **hashes,
        "archived_hashes": archived,
        "params": config["params"],
        "device": report["device"],
        "thresholds_from": report["thresholds_from"],
    }


def verify(
    ref: str,
    *,
    masks_fp: str | None = None,
    predictions_sha256: str | None = None,
    mask_part: str | None = None,
    on_mask=None,
    on_logo_val=None,
) -> dict:
    """复核完整引用及其校准来源。可按指定分区逐帧旁读，校准复核不触发回调。

    on_mask 接收逐帧记录和两个原图布尔掩膜。on_logo_val 只接受验证归档，
    接收完整复算后的旋转框记录、尺寸与指标。仅在本函数成功返回后才可发布分析结果。
    """
    result = _verify(ref, mask_part=mask_part, on_mask=on_mask, on_logo_val=on_logo_val)
    if masks_fp is not None:
        _check(masks_fp == result.get("masks_fp"), "外部 masks_fp 不符")
    if predictions_sha256 is not None:
        _check(predictions_sha256 == result["predictions_sha256"], "外部 predictions_sha256 不符")
    return result


@click.command()
@click.argument("ref")
@click.option("--masks-fp", help="单独保留的掩膜目录指纹，用于复核旧版分割记录。")
@click.option("--predictions-sha256", help="单独保留的 predictions.jsonl 文件摘要。")
def main(ref, masks_fp, predictions_sha256):
    """只读核验完整引用 REF 的专项评估归档，向标准输出写一行 JSON。"""
    try:
        result = verify(ref, masks_fp=masks_fp, predictions_sha256=predictions_sha256)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ImportError,
    ) as exc:
        message = "，".join(exc.problems) if isinstance(exc, GateError) else str(exc)
        click.echo(canonical_json({"ok": False, "ref": ref, "error": message}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()
