"""只读复核 mask-negatives 归档。仅用 CPU 核对文件和像素，不加载预测器或领取测试凭据。"""

from pathlib import Path

import click
from PIL import Image
from select_football import LEGACY
from verify_football_eval import _check, _run, _same
from verify_football_eval import verify as verify_evaluation

from pitchside_ads.common.errors import ExitCode, PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of, hash_file
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.eval import board_masks, board_negatives, football_holdout
from pitchside_ads.eval.gate import GateError
from pitchside_ads.eval.service import METRICS, PREDICTIONS

_INPUTS = (
    "model",
    "dataset",
    "dataset_fp",
    "raw_fp",
    "split_fp",
    "weights_sha256",
    "manifest_fp",
    "calibration_fp",
)


def _configuration(info: dict) -> dict:
    """从已逐像素复核、同模型同数据的验证归档重建全部冻结设置。"""
    inputs = info["inputs"]
    source = inputs["calibration"]
    folder, val = _run(source, (board_masks.STAGE,))
    _check(
        val["dataset"] == info["dataset"] and val["inputs"]["model"] == inputs["model"],
        "须使用同一模型和数据集的验证归档",
    )
    checked = verify_evaluation(source, mask_part="val", **LEGACY.get(source, {}))
    _check(checked["archived_hashes"] or source in LEGACY, "验证归档缺少预测摘要")
    frozen = read_json(folder / METRICS)
    _check(hash_file(folder / METRICS) == checked["metrics_sha256"], "复核期间验证记录已变化")
    keys = (
        "model",
        "arch",
        "recipe_fp",
        "training_commit",
        "predictor",
        "weights_sha256",
        "dataset",
        "dataset_fp",
        "raw_fp",
        "split_fp",
        "imgsz",
        "params",
        "threshold",
        "device",
    )
    settings = {key: frozen[key] for key in keys}
    _check(settings["dataset"] == board_negatives.MANIFEST_DATASET, "无栏清单与数据发布版本不匹配")
    _check(
        0 <= settings["params"].get("conf", 0) < settings["threshold"] < 1
        and settings["params"]["imgsz"] == settings["imgsz"],
        "验证归档的尺寸或冻结阈值不符",
    )
    return {
        **settings,
        "schema": board_negatives.SCHEMA,
        "calibration_schema": board_masks.SCHEMA,
        "part": "external-negatives",
        "selection": "frozen",
        "thresholds_from": source,
        "retina_masks": not board_masks._probability_model(frozen),
        "half": False,
        "operator": ">=",
        "manifest_fp": board_negatives.MANIFEST_FP,
        "calibration_fp": fingerprint_of(frozen),
    }


def _counts(pixels: list[int]) -> dict:
    return {
        "images": len(pixels),
        "empty_false_positives": sum(n > 0 for n in pixels),
        "false_positive_pixels": sum(pixels),
    }


def _replay(folder: Path) -> tuple[dict, dict]:
    manifest, _ = board_negatives._inputs()
    _same(read_json(folder / "manifest.json"), manifest, "归档清单")
    frames = manifest["frames"]
    stems = {r["stem"] for r in frames}
    size = tuple(manifest["size"])
    _check(
        len(frames) == len(stems) == len({r["sha256"] for r in frames}) == 8
        and len({s.partition("_")[0] for s in stems}) == 2
        and len(size) == 2
        and all(type(n) is int and n > 0 for n in size),
        "无栏清单应含两场比赛的八张不同原图及有效尺寸",
    )
    root = folder / "masks"
    _check(
        root.is_dir()
        and root.resolve() == folder.resolve() / "masks"
        and {p.name for p in root.iterdir()} == {f"{stem}.png" for stem in stems},
        "无栏掩膜文件与清单不一致",
    )
    path = folder / PREDICTIONS
    rows = read_jsonl(path)
    with path.open("rb") as stream:
        _check(len(rows) == len(frames) == sum(1 for _ in stream), "逐帧记录行数不符")
    by_match: dict[str, list[int]] = {}
    for frame, row in zip(frames, rows, strict=True):
        stem = frame["stem"]
        match = stem.partition("_")[0]
        mask = root / f"{stem}.png"
        _check(mask.is_file() and not mask.is_symlink(), f"{stem} 的掩膜文件无效")
        with Image.open(mask) as image:
            _check(
                image.format == "PNG"
                and image.mode == "L"
                and image.n_frames == 1
                and image.size == size
                and "transparency" not in image.info
                and image.getexif().get(274, 1) == 1,
                f"{stem} 的掩膜格式、尺寸或方向不符",
            )
            hist = image.histogram()
        pixels = hist[255]
        _check(hist[0] + pixels == size[0] * size[1], f"{stem} 的掩膜非二值")
        _same(
            row,
            {
                **frame,
                "match": match,
                "image": f"{stem}.jpg",
                "predicted_pixels": pixels,
                "false_positive": pixels > 0,
                "mask_sha256": hash_file(mask),
            },
            f"{stem} 的逐帧记录",
        )
        by_match.setdefault(match, []).append(pixels)
    counts = _counts([n for values in by_match.values() for n in values])
    return counts, {key: _counts(values) for key, values in by_match.items()}


def verify(ref: str) -> dict:
    """仅复核既有成功运行，核对选模提交和执行凭据后才打开补充样本。"""
    folder, info = _run(ref, (board_negatives.STAGE,))
    report = read_json(folder / METRICS)
    sha = hash_file(folder / METRICS)
    _check(info["summary"]["metrics_sha256"] == sha, "metrics.json 摘要不符")
    config = _configuration(info)
    _same(read_yaml(folder / CONFIG_FILE), config, CONFIG_FILE)
    _same({k: report[k] for k in config}, config, "冻结参数")
    lineage = {k: config[k] for k in _INPUTS}
    lineage["calibration"] = config["thresholds_from"]
    lineage.update(football_holdout.audit(report, info))
    _same(info["inputs"], lineage, "运行输入")
    predictions_sha = hash_file(folder / PREDICTIONS)
    _check(report["predictions_sha256"] == predictions_sha, "predictions.jsonl 摘要不符")
    counts, matches = _replay(folder)
    _same(
        report,
        {
            **config,
            **counts,
            "ref": ref,
            "task": "segment",
            "geometry": "visible_board_mask_union",
            "simulated": False,
            "predictions_sha256": predictions_sha,
            "matches": matches,
            "scope": "逐帧筛选的无栏帧含同镜头近邻帧，仅报告本清单计数，不估算总体误报率。",
        },
        METRICS,
    )
    summary = {
        **counts,
        "part": config["part"],
        "threshold": config["threshold"],
        "metrics_sha256": sha,
    }
    _same(info["summary"], summary, "运行摘要")
    return {
        "ok": True,
        "ref": ref,
        **lineage,
        **summary,
        "thresholds_from": config["thresholds_from"],
        "params": config["params"],
        "device": config["device"],
        "predictions_sha256": predictions_sha,
        "matches": matches,
        "scope": report["scope"],
    }


@click.command()
@click.argument("ref")
def main(ref):
    """按完整运行引用 REF 复核无栏补充评估，输出一行 JSON。"""
    try:
        result = verify(ref)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        ImportError,
        Image.DecompressionBombError,
    ) as exc:
        message = "，".join(exc.problems) if isinstance(exc, GateError) else str(exc)
        click.echo(canonical_json({"ok": False, "ref": ref, "error": message}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()
