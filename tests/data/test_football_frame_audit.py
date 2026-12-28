"""质检插件的选择、缓存、版本及离线合成对照。"""

from __future__ import annotations

import random

import pytest
from PIL import Image, ImageDraw, ImageFilter

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fingerprint import fingerprint_of
from pitchside_ads.data.core.config import parse_dataset_config
from pitchside_ads.data.core.frame_quality import Signature, SimilarFrames, measure
from pitchside_ads.data.core.model import Box, Obj, Sample, Split
from pitchside_ads.data.pipeline import reconcile_config, settings_of
from pitchside_ads.data.validate.cache import ConclusionCache
from pitchside_ads.data.validate.registry import CHECKS, Context, Exported
from pitchside_ads.data.validate.runner import run_pre
from pitchside_ads.data.validate.snapshot import take_snapshot


def _config(**checks):
    return parse_dataset_config(
        {
            "name": "frames",
            "classes": ["board"],
            "source": {"dir": "frames", "format": "voc"},
            "checks": checks,
        },
        name="frames",
        where="test",
    )


def test_new_checks_are_strictly_opt_in(monkeypatch):
    names = {"near-duplicates", "box-outliers", "image-quality"}
    assert names <= set(CHECKS.names())
    old = _config()
    default = settings_of(old)
    assert not names.intersection(default["checks"]["chosen"])
    problems, notes = reconcile_config(old)
    assert not problems and not any(n in line for n in names for line in notes)
    chosen = settings_of(_config(**{n: {} for n in names}))
    assert names <= chosen["checks"]["chosen"].keys()
    changed = settings_of(_config(**{"image-quality": {"params": {"min_sharpness": 16}}}))
    assert len({fingerprint_of(x) for x in (default, chosen, changed)}) == 3
    monkeypatch.setattr(
        CHECKS, "_entries", {k: v for k, v in CHECKS._entries.items() if k not in names}
    )
    assert settings_of(old) == default


@pytest.mark.parametrize(
    ("check", "params"),
    [
        ("image-quality", {"min_sharpness": float("nan")}),
        ("image-quality", {"min_brightness": 100, "max_brightness": 100}),
        ("near-duplicates", {"max_hamming": 13}),
        ("near-duplicates", {"max_color_mae": -1}),
        ("near-duplicates", {"max_examples": 0}),
        ("box-outliers", {"min_count": 2}),
        ("box-outliers", {"min_score": float("inf")}),
        ("box-outliers", {"top_k": 0}),
    ],
)
def test_bad_parameters(check, params):
    with pytest.raises(ConfigError):
        CHECKS.get(check)(**CHECKS.check_params(check, params, where="test"))


def test_clear_and_blurry_display():
    image = Image.new("L", (100, 60), 100)
    draw = ImageDraw.Draw(image)
    for x in range(0, 100, 5):
        draw.line((x, 0, x, 59), fill=210)
    assert (
        measure(image).sharpness > 20 > measure(image.filter(ImageFilter.GaussianBlur(4))).sharpness
    )
    assert measure(Image.new("L", (2, 1), 200)).sharpness == 0


def test_precheck_and_cache(tmp_path):
    rows = []
    for i, gray in enumerate((10, 245, 90, 90)):
        name = f"{i}.png"
        Image.new("RGB", (16, 9), (gray, gray, gray)).save(tmp_path / name)
        rows.append(Sample(name, 16, 9, "no_objects"))
    snapshot = take_snapshot(rows, tmp_path, tmp_path / "s", "hash")
    cfg = _config(**{"image-quality": {}})
    with ConclusionCache(tmp_path / "cache.db") as cache:
        first = run_pre(snapshot, cfg, conclusions=cache)
        previous = cache.hits
        second = run_pre(snapshot, cfg, conclusions=cache)
        assert cache.hits >= previous + len(rows)
    assert not first.failed and first.issues == second.issues
    selected = [(i.sample, i.code) for i in first.issues if i.check == "image-quality"]
    assert ("0.png", "too_dark") in selected and ("1.png", "too_bright") in selected
    assert {name for name, code in selected if code == "blurry"} == {s.id for s in rows}
    assert not any(i.check == "image-quality" for i in run_pre(snapshot, _config()).issues)


def test_hamming_index_matches_exhaustive():
    rng = random.Random(411)
    colors = bytes(192)
    for n in (0, 1, 6, 12):
        index = SimilarFrames(n, 4)
        bits = rng.getrandbits(128)
        for i in range(55):
            frame = bits
            for bit in rng.sample(range(128), i % 17):
                frame ^= 1 << bit
            index.add(str(i), Signature(frame, colors))
        actual = [k for k, _, _ in index.find(Signature(bits, colors))]
        assert sorted(actual) == sorted(
            k for k, v in index.signatures.items() if (bits ^ v.bits).bit_count() <= n
        )
        assert not list(index.find(Signature(bits, bytes([32]) * 192)))


def test_cross_split_review_pair_count_before_and_after(tmp_path):
    rows = []
    for i, c in enumerate((95, 96, 97, 220, 95)):
        name = f"{i}.png"
        Image.new("RGB", (40, 20), (c, c, c)).save(tmp_path / name)
        rows.append(Sample(name, 40, 20, "no_objects"))
    snap = take_snapshot(rows, tmp_path, tmp_path / "s", "fp")
    check = CHECKS.get("near-duplicates")(max_examples=1)

    def inspect(parts):
        split = Split("manual", {}, dict(zip([r.id for r in rows], parts, strict=True)))
        return list(check.inspect(Exported(split, tmp_path), Context(("board",), snap)))

    before = inspect(["train", "val", "train", "test", "val"])
    assert [x.code for x in before] == ["cross_split_near", "near_pair_count"]
    # 0-1、1-2、2-4 相似。0-4 字节相同，留给原生 duplicates。
    assert "3 对" in before[-1].message and "列出 1 对" in before[-1].message
    assert all(x.severity != "error" and not x.action for x in before)
    [after] = inspect(["train", "train", "train", "test", "train"])
    assert after.code == "near_pair_count" and "0 对" in after.message


def test_outliers_fit_train_only_and_rank(tmp_path):
    rows = []
    for i in range(20):
        box = Box(1, 1, 11, 11)
        if i == 0:
            box = Box(1, 1, 201, 3)
        if i == 1:
            box = Box(1, 1, 50, 30)
        if i >= 8:
            box = Box(1, 1, 301, 2)
        rows.append(Sample(f"{i}.png", 320, 160, "labeled", (Obj("board", box),)))
    rows.append(Sample("rare.png", 320, 160, "labeled", (Obj("rare", Box(1, 1, 5, 5)),)))
    snap = take_snapshot(rows, tmp_path, tmp_path / "s", "fp")
    split = Split(
        "manual",
        {},
        {r.id: "train" if i < 8 or r.id == "rare.png" else "val" for i, r in enumerate(rows)},
    )
    check = CHECKS.get("box-outliers")(min_count=8, top_k=1)
    issues = list(check.inspect(Exported(split, tmp_path), Context(("board", "rare"), snap)))
    assert [(i.code, i.sample) for i in issues] == [
        ("box_reference_small", ""),
        ("box_outlier", "0.png"),
    ]
    assert issues[-1].target == 0 and not issues[-1].action
