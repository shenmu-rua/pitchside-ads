"""只读诊断一份验证归档和训练标签。只检查白名单分区，不调用会遍历全版本的 gate。"""

from pathlib import Path

import click
from PIL import Image
from select_football import LEGACY
from verify_football_eval import _check, _run, _same, _sweep

from pitchside_ads.common.errors import ExitCode, PitchsideError
from pitchside_ads.common.fileio import read_json, read_jsonl, read_yaml
from pitchside_ads.common.fingerprint import canonical_json, fingerprint_of, hash_file
from pitchside_ads.common.paths import raw_source_dir
from pitchside_ads.common.run import CONFIG_FILE
from pitchside_ads.eval import board_geometry as geometry
from pitchside_ads.eval import board_masks
from pitchside_ads.eval.football_holdout import BOARD
from pitchside_ads.eval.service import METRICS, PREDICTIONS

# 仅绑定公开版训练和验证索引图。分区内按文件名、长度、SHA-256 生成指纹。
LABEL_FP = {
    "train": "fp1:sha256:55840989f0879cf7a20bd445fcb7ff93c7ad4931f01740abdc5cb99bf1f3cc86",
    "valid": "fp1:sha256:4afe142f0df25250ad33f076b9f9ea65bc42178ef24ffe8cf749e68addd611ce",
}
IMGSZ = 960


def _files(root: Path) -> list[Path]:
    _check(root.is_dir() and not root.is_symlink() and not root.is_junction(), "无效的掩膜目录")
    files = sorted(root.iterdir())
    _check(
        files and all(p.is_file() and not p.is_symlink() and p.suffix == ".png" for p in files),
        "掩膜目录只能包含 PNG 原件",
    )
    return files


def _labels(part: str) -> list[Path]:
    _check(part in ("train", "valid"), "仅允许读取训练和验证索引图")
    paths = _files(raw_source_dir(BOARD.partition("@")[0]) / "labels" / part)
    _check(
        fingerprint_of([[p.name, p.stat().st_size, hash_file(p)] for p in paths]) == LABEL_FP[part],
        f"{part} 标签指纹不符",
    )
    return paths


def _read(path: Path, mode: str):
    _, np = geometry._libraries()
    with Image.open(path) as img:
        _check(
            img.format == "PNG"
            and img.mode == mode
            and img.n_frames == 1
            and img.getexif().get(274, 1) == 1,
            f"{path.name} 掩膜格式或方向不符",
        )
        values = np.asarray(img)
    if mode == "L":
        _check(((values == 0) | (values == 255)).all(), f"{path.name} 掩膜非二值")
        return values == 255
    _check(values.max() <= 3, f"{path.name} 标签索引超出 0–3")
    return values


def _archive(ref):
    folder, info = _run(ref, (board_masks.STAGE,))
    _check(
        info["summary"]["part"] == "val"
        and info["inputs"]["dataset"] == BOARD
        and info["dataset"] == BOARD.partition("@")[0],
        "只接受当前发布版的 mask-eval 验证归档",
    )
    report = read_json(folder / METRICS)
    _check(
        hash_file(folder / METRICS) == info["summary"]["metrics_sha256"], "metrics.json 摘要不符"
    )
    _check(
        report["part"] == "val"
        and report["dataset"] == BOARD
        and report["ref"] == ref
        and report["thresholds_from"] == ref
        and report["schema"] == board_masks.SCHEMA
        and report["task"] == "segment"
        and report["geometry"] == "visible_board_mask_union"
        and report["simulated"] is False
        and report["selection"] == "max(global_iou, threshold)",
        "须使用真实模型的验证集入选并集掩膜",
    )
    keys = ("model", "dataset", "dataset_fp", "raw_fp", "split_fp", "weights_sha256", "comparable")
    _same(info["inputs"], {k: report[k] for k in keys}, "运行输入")
    config = read_yaml(folder / CONFIG_FILE)
    config_keys = (
        "schema",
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
        "part",
        "params",
        "thresholds",
        "operator",
        "half",
        "retina_masks",
    )
    _same(config, {k: report[k] for k in config_keys}, CONFIG_FILE)
    path = folder / PREDICTIONS
    rows = read_jsonl(path)
    with path.open("rb") as stream:
        _check(len(rows) == sum(1 for _ in stream), "逐图记录包含残行")
    root = folder / "masks"
    _check(
        root.resolve() == folder.resolve() / "masks"
        and {p.name for p in root.iterdir()} == {"valid"},
        "归档只能包含验证掩膜",
    )
    masks = _files(root / "valid")
    hashes = {
        "masks_fp": fingerprint_of(
            [[f"valid/{p.name}", p.stat().st_size, hash_file(p)] for p in masks]
        ),
        "predictions_sha256": hash_file(path),
    }
    # 首次验证没有内置摘要。只承认项目已登记的该次历史摘要。
    recorded = {k: report[k] for k in hashes if k in report}
    _same(recorded or LEGACY.get(ref, {}), hashes, "归档预测摘要")
    if ref in LEGACY:
        _same(LEGACY[ref], hashes, "独立保存的历史摘要")
    return info, report, rows, masks, hashes


def _validation(ref, seed):
    info, report, rows, masks, hashes = _archive(ref)
    labels = _labels("valid")
    _check(
        [p.name for p in masks] == [p.name for p in labels] and len(rows) == len(labels),
        "验证标签、预测掩膜与逐图记录清单不一致",
    )
    data = geometry.BoardGeometry(predictions=True)
    rotations = geometry.RotationStudy(imgsz=IMGSZ, seed=seed)
    sizes = []
    for path, mask, row in zip(labels, masks, rows, strict=True):
        image = f"valid/{path.name}"
        source = _read(path, "P")
        prediction = _read(mask, "L")
        data.add(source, prediction)
        rotations.add(source)
        truth = source == 1
        size = int(truth.sum())
        sizes.append((size, truth.size))
        scene = "board" if size else "empty"
        if (source == 2).any():
            scene += "+net"
        if (source == 3).any():
            scene += "+occlusion"
        overlap = int((truth & prediction).sum())
        pred = int(prediction.sum())
        union = size + pred - overlap
        _same(
            row,
            {
                "image": image,
                "scene": scene,
                "target_pixels": size,
                "predicted_pixels": pred,
                "intersection": overlap,
                "union": union,
                "iou": overlap / union if union else None,
            },
            image,
        )
    scores = {"threshold": report["threshold"], **board_masks._metrics(rows)}
    _sweep(report, scores, sizes=sizes)
    _same({k: report[k] for k in scores}, scores, METRICS)
    _same(report["scenes"], board_masks._by_scene(rows), "验证分组")
    summary = info["summary"]
    _same(
        summary, {**scores, "metrics_sha256": summary["metrics_sha256"], "part": "val"}, "验证摘要"
    )
    return {
        "archive": {
            "ref": ref,
            "model": report["model"],
            "imgsz": report["imgsz"],
            "metrics_sha256": summary["metrics_sha256"],
            **hashes,
            **scores,
        },
        "val": {**data.report(), "label_fp": LABEL_FP["valid"], "angles": rotations.report()},
    }


def analyze(ref: str | None, *, trials: int = 16, seed: int = 2026, grid: bool = False) -> dict:
    """无引用时只读取训练标签。旋转模拟保持 960 的固定比较尺度。"""
    if grid and ref is not None:
        raise ValueError("重采样只在单独读取训练标签时启用")
    study = geometry.LabelRoundTrip() if grid else None
    cv2, np = geometry._libraries()
    rotations = geometry.RotationStudy(imgsz=IMGSZ, trials=trials, seed=seed)
    result = {
        "ok": True,
        "schema": geometry.SCHEMA,
        "dataset": BOARD,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__},
    }
    if ref is not None:
        result.update(_validation(ref, seed))
    data = geometry.BoardGeometry(predictions=False)
    for path in _labels("train"):
        source = _read(path, "P")
        data.add(source)
        rotations.add(source)
        if study is not None:
            study.add(source)
    result["train"] = {**data.report(), "label_fp": LABEL_FP["train"], "angles": rotations.report()}
    if study is not None:
        result["train"]["label_roundtrip"] = study.report()
    return result


@click.command()
@click.argument("ref", required=False)
@click.option("--grid", is_flag=True, help="配合 --train-only 检查三种长边的标签重采样误差。")
@click.option("--train-only", is_flag=True, help="只看训练标签。此时不填 REF。")
@click.option(
    "--trials",
    default=16,
    type=click.IntRange(min=0),
    show_default=True,
    help="每张训练图每组的模拟次数，0 跳过增强。",
)
@click.option(
    "--seed",
    default=2026,
    type=click.IntRange(0, 2**32 - 1),
    show_default=True,
    help="仅用于几何模拟。",
)
def main(ref, train_only, trials, seed, grid):
    """用 CPU 分析完整验证运行 REF 的几何误差和训练角度覆盖。输出单行 JSON。"""
    if grid and not train_only:
        raise click.UsageError("--grid 只与 --train-only 一起使用")
    if train_only != (ref is None):
        raise click.UsageError("请指定验证运行 REF，或单独使用 --train-only")
    try:
        result = analyze(ref, trials=trials, seed=seed, grid=grid)
    except (
        PitchsideError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        Image.DecompressionBombError,
    ) as exc:
        click.echo(canonical_json({"ok": False, "ref": ref, "error": str(exc)}))
        raise click.exceptions.Exit(ExitCode.USER_ERROR) from exc
    click.echo(canonical_json(result))


if __name__ == "__main__":
    main()
