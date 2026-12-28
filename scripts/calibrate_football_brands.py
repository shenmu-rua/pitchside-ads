"""仅用冻结的足球标志验证裁剪，诊断文字图库的拒识边界。"""

from pathlib import Path

import click

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, write_json
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.common.paths import pretrained_dir, raw_source_dir
from pitchside_ads.data.core.version import load_version, verify_version
from pitchside_ads.football.bundle import new_output
from pitchside_ads.football.registry import STAGES

DATASET = "football-logo-ee"
VERSION = "2f4c5d36ca44"
SOURCE_SHA = "6a83dbce31aa1c11b21b156d57f3fbe36e22121ad2584b0b82bf7b553667eeef"
KNOWN = {600: "unibet", 50: "bauhaus", 270: "infracom", 112: "craft"}
EXTRA = {
    "unibet": ("UNIBET", "#121212"),
    "bauhaus": ("BAUHAUS", "#BF0017"),
    "infracom": ("InfraCom", "#E86F12"),
    "craft": ("CRAFT", "#132D51"),
}


def measure(rows, gate):
    known = sum(r["truth"] is not None for r in rows)
    accepted = [
        r
        for r in rows
        if gate and r["score"] >= gate[0] and r["margin"] > 0 and r["margin"] >= gate[1]
    ]
    correct = sum(r["best"] == r["truth"] for r in accepted)
    outside = sum(r["truth"] is None for r in accepted)
    return dict(
        known=known,
        outside=len(rows) - known,
        correct=correct,
        wrong_known=len(accepted) - correct - outside,
        false_accept=outside,
        rejected=len(rows) - len(accepted),
    )


def fit(rows):
    """只接受开发样本上两类误认均为零的阈值，最大化正确数。"""
    if not any(r["truth"] is None for r in rows) or not any(r["truth"] for r in rows):
        return None
    choices = []
    for score in sorted({r["score"] for r in rows}):
        for margin in sorted({r["margin"] for r in rows}):
            counts = measure(rows, (score, margin))
            if counts["correct"] and not counts["false_accept"] and not counts["wrong_known"]:
                choices.append((counts["correct"], score, margin))
    return max(choices)[1:] if choices else None


def diagnose(rows):
    folds = []
    for match in sorted({r["match"] for r in rows}):
        gate = fit([r for r in rows if r["match"] != match])
        folds.append(
            dict(
                held_out=match, gate=gate, **measure([r for r in rows if r["match"] == match], gate)
            )
        )
    gate = fit(rows)
    return dict(ungated=measure(rows, (-1, 0)), gate=gate, fitted=measure(rows, gate), folds=folds)


def validation_frames(source, assignment):
    if hash_file(source) != SOURCE_SHA:
        raise ConfigError("回映文件摘要不符")
    frames = [f for f in read_json(source)["frames"] if f["id"].startswith("val/")]
    expected = {key for key, value in assignment.items() if value == "val"}
    if len(expected) != len(frames) or expected != {f["id"] for f in frames}:
        raise ConfigError("回映清单与发布版验证划分不一致")
    return frames


def run(root, device, font, *, standard_only=False):
    import numpy as np
    from build_demo_gallery import EXTRA_NAMES, NAMES, build
    from PIL import Image

    from pitchside_ads.football.plugins.board_logos import _rectify

    if set(NAMES) | set(EXTRA_NAMES) != set(
        [
            "crypto.com",
            "byjus",
            "vivo",
            "qatar-airways",
            "budweiser",
            "hisense",
            "hyundai",
            "coca-cola",
            "adidas",
            "visa",
            "kia",
            "mcdonalds",
            "wanda",
            "mengniu",
            "qatar-energy",
            "mastercard",
            "heineken",
            "pepsi",
            "playstation",
            "fedex",
            "turkish-airlines",
            "emirates",
            "oppo",
            "nike",
            "puma",
        ]
    ):
        raise ConfigError("图库品牌集合变动，必须重新复核库外标注")
    raw = raw_source_dir(DATASET)
    version = load_version(DATASET, VERSION)
    if problems := verify_version(version, deep=True, raw=raw):
        raise ConfigError(str(problems))
    frames = validation_frames(raw / "source.json", version.split().assignment)
    rows = []
    crops = []
    exclusions = []
    for frame in frames:
        image = raw / "images" / frame["id"]
        exclusions.append(hash_file(image))
        with Image.open(image) as im:
            pixels = np.asarray(im.convert("RGB"))
        for obj in frame["objects"]:
            quad = (np.array(obj["corners"]) - frame["crop_xyxy"][:2]).astype("float32")
            crops.append(_rectify(pixels, quad))
            rows.append(
                dict(
                    match=frame["match"],
                    image=frame["id"],
                    line=obj["source_line"],
                    source_brand=obj["brand_id"],
                    truth=KNOWN.get(obj["brand_id"]),
                )
            )
    weights = pretrained_dir() / "dinov2-small.bin"
    results = {}
    for label, additional in [("demo", {}), ("development", EXTRA)]:
        directory = root / label
        directory.mkdir()
        build(
            directory,
            font,
            weights,
            extra_brands=True,
            narrow=not standard_only,
            additional=additional,
        )
        gallery = directory / "gallery.json"
        lookup = STAGES.get("brand-dino")(
            gallery=str(gallery.absolute()),
            gallery_sha256=hash_file(gallery),
            weights=str(weights.absolute()),
            device=device,
            excluded_sha256=tuple(exclusions),
        )
        samples = [
            dict(
                r,
                truth=r["truth"] if additional else None,
                best=m.best_id,
                score=m.score,
                margin=m.margin,
            )
            for r, m in zip(rows, lookup.match(crops), strict=True)
        ]
        diagnosis = diagnose(samples)
        results[label] = dict(evidence=lookup.evidence(), rows=samples, **diagnosis)
        click.echo(f"{label} {diagnosis}")
    write_json(
        root / "report.json",
        dict(
            schema="football-brand-development-v1",
            dataset=DATASET,
            version=VERSION,
            part="val",
            fingerprints=version.info["fingerprints"],
            source_sha256=SOURCE_SHA,
            deployable=False,
            results=results,
        ),
    )


@click.command()
@click.argument("target", type=click.Path(path_type=Path))
@click.option("--device", default="cpu")
@click.option("--font", default="arialbd.ttf")
@click.option("--standard-only", is_flag=True, help="保留同一组品牌，排除低分辨率窄版模板")
def main(target, device, font, standard_only):
    """在新目录中输出开发诊断，始终保持自动确认关闭。"""
    with new_output(target) as root:
        run(root, device, font, standard_only=standard_only)


if __name__ == "__main__":
    main()
