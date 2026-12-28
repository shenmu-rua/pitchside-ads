"""固定校准模型，在发布验证集对应原图上核对栏面切片。"""

from collections import defaultdict
from pathlib import Path

import click
from calibrate_football_brands import DATASET, VERSION, validation_frames
from PIL import Image, ImageChops

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import raw_source_dir
from pitchside_ads.data.core.version import load_version, verify_version
from pitchside_ads.eval.board_vote import load_vote, review_delta, supplemental_candidates
from pitchside_ads.eval.tile_study import board_variants, evaluate_frame, summarize
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.model_sources import FootballModels
from pitchside_ads.football.plugins.board_logos import LogoCandidate, LogoFrame
from pitchside_ads.football.registry import STAGES


def manual(image, regions, predictor):
    candidates = []
    for i, region in enumerate(regions):
        crop = image.crop(region)
        for row in predictor.predict(crop, crop.size):
            quad = tuple(value + region[k % 2] for k, value in enumerate(row["quad"]))
            candidates.append(LogoCandidate(i, quad, row["score"], 1.0, (), patch=crop))
    return LogoFrame(tuple(regions), tuple(candidates), 0, 0)


def study(
    source,
    config,
    device,
    sizes,
    min_ratio,
    context_pixels,
    mask_mode,
    vote_choice=None,
    review_base="baseline",
):
    if not vote_choice and review_base != "baseline":
        raise ConfigError("复核主结果选项仅适用于三种子对照")
    if vote_choice and mask_mode != "baseline":
        raise ConfigError("三种子对照不与翻转叠加")
    raw = raw_source_dir(DATASET)
    version = load_version(DATASET, VERSION)
    if problems := verify_version(version, deep=True, raw=raw):
        raise ConfigError(str(problems))
    groups = defaultdict(list)
    for row in validation_frames(raw / "source.json", version.split().assignment):
        groups[row["source_image"]].append(row)
    models = FootballModels(config.resolve())
    snapshot = models.snapshot(board="bundle:board-main", logo="bundle:logo-main", device=device)
    fp = version.info["fingerprints"]
    if any(snapshot["logo"][key + "_fp"] != fp[key] for key in ("dataset", "split")):
        raise ConfigError("验证划分或数据指纹不一致")
    stages = {
        str(size): STAGES.get("board-logos")(
            tile_size=size, edge_review=True, edge_recheck=True, context_pixels=context_pixels
        )
        for size in sizes
    }
    visibility = STAGES.get("board-visibility")(min_area_ratio=min_ratio)
    loaded = models.load(snapshot)
    vote = load_vote(models, snapshot, loaded, read_json(vote_choice)) if vote_choice else None
    reports = defaultdict(list)
    for name, rows in sorted(groups.items()):
        path = source / name
        with Image.open(path) as im:
            image = im.convert("RGB")
        truth = []
        regions = []
        for row in rows:
            rect = row["crop_xyxy"]
            with Image.open(raw / "images" / row["id"]) as crop:
                if (
                    list(image.size) != row["source_size"]
                    or row["scale"] != 1
                    or row["match"] != rows[0]["match"]
                    or crop.size != (rect[2] - rect[0], rect[3] - rect[1])
                    or ImageChops.difference(image.crop(rect), crop.convert("RGB")).getbbox()
                ):
                    raise ConfigError("原图和验证裁片不对应")
            regions.append(rect)
            truth.extend([v for pt in o["corners"] for v in pt] for o in row["objects"])
        if vote:
            masks = vote.predict(image, visibility)
        else:
            masks = {
                mask_mode: board_variants(
                    image, loaded.board, visibility, flip=mask_mode != "baseline"
                )[mask_mode]
            }
        cases = [("manual", None, masks[mask_mode])]
        for mode, mask in masks.items():
            cases.extend(
                (f"{mode}-{size}" if vote else size, stage, mask) for size, stage in stages.items()
            )
        for key, stage, mask in cases:
            result = (
                stage(image, mask, loaded.logo) if stage else manual(image, regions, loaded.logo)
            )
            evidence = evaluate_frame(
                truth,
                regions,
                mask,
                result,
                min_coverage=stage.min_coverage
                if stage
                else next(iter(stages.values())).min_coverage,
            )
            reports[key].append(
                dict(
                    image=name,
                    match=rows[0]["match"],
                    source_sha256=hash_file(path),
                    regions=regions,
                    **evidence,
                )
            )
    (vote or loaded).verify()
    report = dict(
        schema="football-tile-vote-study-v1" if vote else "football-tile-study-v1",
        **({"vote": vote.evidence} if vote else {}),
        part="val",
        version=VERSION,
        models=snapshot,
        min_ratio=min_ratio,
        context_pixels=context_pixels,
        mask_mode=mask_mode,
        diagnostic_only=True,
        summary={k: summarize(v) for k, v in reports.items()},
        frames=dict(reports),
    )
    if vote:
        report["review_base"] = review_base
        report["supplement"] = {}
        for size in stages:
            queue = []
            for base, expanded in zip(
                reports[f"{review_base}-{size}"], reports[f"all_union-{size}"], strict=True
            ):
                if base["source_sha256"] != expanded["source_sha256"]:
                    raise ConfigError("原图摘要不符")
                extra = supplemental_candidates(base["detections"], expanded["detections"])
                queue.append(
                    dict(image=base["image"], source_sha256=base["source_sha256"], candidates=extra)
                )
            report["supplement"][size] = dict(
                queue=queue,
                checks=[
                    review_delta(base, row["candidates"])
                    for base, row in zip(reports[f"{review_base}-{size}"], queue, strict=True)
                ],
            )
    return report


@click.command()
@click.argument("target", type=click.Path(path_type=Path))
@click.option(
    "--source", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True
)
@click.option(
    "--config", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True
)
@click.option("--device", default="cpu")
@click.option("--sizes", type=click.IntRange(min=4), multiple=True, default=(960, 480, 320))
@click.option("--min-ratio", type=float, required=True)
@click.option(
    "--review-base",
    type=click.Choice(["baseline", "anchored"]),
    default="baseline",
    help="生成额外待复核框时保留的主结果，默认保留原模型",
)
@click.option(
    "--vote-choice",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="同时核对入选组的三个种子",
)
@click.option(
    "--mask-mode", type=click.Choice(["baseline", "consistent", "union"]), default="baseline"
)
@click.option("--context-pixels", type=click.IntRange(min=0), default=0)
def main(target, **kwargs):
    """读取原图及已冻结模型，输出到新的本机目录。"""
    with new_output(target) as root:
        report = study(**kwargs)
        if "supplement" in report:
            write_json(
                root / "review-only.json",
                {size: r["queue"] for size, r in report["supplement"].items()},
            )
        write_json(root / "report.json", report)
        for k, v in report["summary"].items():
            click.echo(f"{k} {v['total']}")


if __name__ == "__main__":
    main()
