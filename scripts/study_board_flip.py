"""复核冻结的无栏开发窗口与完整正帧。"""

from pathlib import Path

import click
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import raw_source_dir
from pitchside_ads.data.core.version import load_version, verify_version
from pitchside_ads.eval.board_vote import MODES, load_vote
from pitchside_ads.eval.tile_study import board_variants
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.model_sources import FootballModels
from pitchside_ads.football.registry import STAGES

PIN = "df5248ab195c6ba9c922ed68841e92c8ef4cbcc77e961c9402bcfeed2c31b113"


def measure(config, windows, device, min_ratio, vote_choice=None):
    import numpy as np

    if hash_file(windows) != PIN:
        raise ConfigError("无栏窗口清单摘要不符")
    raw = raw_source_dir("football-board-sn")
    version = load_version("football-board-sn", "f0ada83eb26d")
    if problems := verify_version(version, deep=True, raw=raw):
        raise ConfigError(str(problems))
    models = FootballModels(config.resolve())
    snap = models.snapshot(board="bundle:board-main", device=device)
    if any(
        snap["board"][k + "_fp"] != version.info["fingerprints"][k] for k in ("dataset", "split")
    ):
        raise ConfigError("栏面模型与验证划分不符")
    rows = read_json(windows)
    expected = {k for k, v in version.split().assignment.items() if v == "val"}
    if len(rows) != len(expected) or {r["image"] for r in rows} != expected:
        raise ConfigError("验证清单不符")
    gate = STAGES.get("board-visibility")(min_area_ratio=min_ratio)
    loaded = models.load(snap)
    vote = load_vote(models, snap, loaded, read_json(vote_choice)) if vote_choice else None

    def variants(frame):
        if vote:
            return vote.predict(frame, gate)
        return board_variants(frame, loaded.board, gate, flip=True)

    records = []
    for row in rows:
        key = row["image"]
        with Image.open(raw / "images" / key) as src, Image.open(raw / "labels" / key) as label:
            image = src.convert("RGB")
            truth = np.asarray(label) == 1
        if int(truth.sum()) != row["target_pixels"] or image.size != (1920, 1080):
            raise ConfigError("原始标签或分辨率不符")
        results = {}
        for mode, mask in variants(image).items():
            results[mode] = dict(
                pixels=int(mask.sum()),
                intersection=int((mask & truth).sum()),
                union=int((mask | truth).sum()),
            )
        x, y = row["x"], row["y"]
        if x is not None:
            if truth[y : y + 540, x : x + 960].any():
                raise ConfigError("无栏窗口含正例")
            patch = image.crop((x, y, x + 960, y + 540)).resize(
                image.size, Image.Resampling.BILINEAR
            )
            for mode, mask in variants(patch).items():
                results[mode]["negative"] = int(mask.sum())
        records.append(dict(image=key, scene=row["scene"], results=results))
    (vote or loaded).verify()
    return dict(
        schema="football-board-vote-study-v1" if vote else "football-board-flip-study-v1",
        **({"vote": vote.evidence} if vote else {}),
        models=snap,
        part="val",
        min_ratio=min_ratio,
        windows_sha256=PIN,
        records=records,
        diagnostic_only=True,
    )


@click.command()
@click.argument("target", type=click.Path(path_type=Path))
@click.option(
    "--windows", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True
)
@click.option(
    "--config", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True
)
@click.option("--device", default="cpu")
@click.option(
    "--vote-choice",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="指定冻结选模表时改做三种子对照",
)
@click.option("--min-ratio", type=float, required=True)
def main(target, **kwargs):
    """使用冻结验证窗口，输出配对像素计数。"""
    with new_output(target) as root:
        report = measure(**kwargs)
        write_json(root / "report.json", report)
        for mode in MODES if kwargs["vote_choice"] else ("baseline", "consistent", "union"):
            rows = [r["results"][mode] for r in report["records"]]
            click.echo(
                dict(
                    mode=mode,
                    positive=sum(r["pixels"] > 0 for r in rows),
                    false_positive=sum(r.get("negative", 0) > 0 for r in rows),
                    iou=sum(r["intersection"] for r in rows) / sum(r["union"] for r in rows),
                )
            )


if __name__ == "__main__":
    main()
