"""在可手算的合成像素上验证可见质量，并与品牌核算交叉核对。"""

import json
from dataclasses import asdict
from math import prod

import pytest
from PIL import Image, ImageFilter

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.exposure import Candidate, Observation, Rules
from pitchside_ads.football.registry import STAGES


def stage(**params):
    name = "visibility-quality"
    return STAGES.get(name)(**STAGES.check_params(name, params, where="test"))


def box(x1, y1, x2, y2):
    return x1, y1, x2, y1, x2, y2, x1, y2


@pytest.fixture
def np():
    pytest.importorskip("cv2")
    return pytest.importorskip("numpy")


@pytest.fixture
def ramp(np):
    pixels = np.broadcast_to(np.arange(80, dtype=np.uint8) * 2, (48, 80))
    return Image.fromarray(pixels).convert("RGB"), np.ones((48, 80), bool)


def test_registry():
    assert STAGES.template("visibility-quality") == {"full_edge_rms": 32.0, "min_support": 1}
    assert set(STAGES.entry("visibility-quality").meta["requires"]) == {"cv2", "numpy"}


@pytest.mark.parametrize(
    "params",
    [
        {"full_edge_rms": 0},
        {"full_edge_rms": float("nan")},
        {"full_edge_rms": float("inf")},
        {"min_support": -1},
        {"min_support": True},
        {"confidence": 0.5},
    ],
)
def test_bad_settings(params):
    with pytest.raises(ConfigError):
        stage(**params)


def test_mask_only_reduces_visible_area_on_uniform_gradient(ramp):
    image, mask = ramp
    rules = Rules(full_area_ratio=1)
    quad = box(8, 8, 72, 40)
    measure = stage(full_edge_rms=4)
    base = measure(image, mask, quad, rules=rules)
    mask[8:40, 40:48] = False
    partial = measure(image, mask, quad, rules=rules)
    assert base.position == partial.position == 1
    assert base.edge_rms == partial.edge_rms == 2
    assert base.clarity == partial.clarity == 0.5
    assert partial.coverage == 7 / 8 and partial.quad_px == 2048
    assert partial.visible_px == 1792
    assert partial.quality == pytest.approx(base.quality * 7 / 8)
    assert partial.support_pixels == (30 + 22) * 30
    assert not partial.insufficient_support and not partial.calibrated
    assert (
        json.loads(json.dumps(asdict(partial), allow_nan=False))["parameters"]["rules_version"]
        == rules.version
    )


def test_hidden_texture_and_masks_do_not_forge_detail(ramp, np):
    image, mask = ramp
    pixels = np.full_like(np.asarray(image), 40)
    pixels[10:30, 20:40] = np.random.default_rng(42).integers(0, 256, (20, 20, 3))
    mask[10:30, 20:40] = False
    q = stage()(Image.fromarray(pixels), mask, box(0, 0, 80, 48), rules=Rules())
    assert q.coverage < 1 and q.support_pixels > 0 and q.edge_rms == q.quality == 0


def test_blur_reduces_gradient_without_counting_frame_borders(np):
    stripes = ((np.arange(80) // 4) % 2 * 255).astype(np.uint8)
    image = Image.fromarray(np.broadcast_to(stripes, (48, 80))).convert("RGB")
    measure = stage(full_edge_rms=128)
    mask = np.ones((48, 80), bool)
    quad = box(0, 0, 80, 48)
    sharp = measure(image, mask, quad, rules=Rules())
    blur = measure(image.filter(ImageFilter.GaussianBlur(2)), mask, quad, rules=Rules())
    assert sharp.support_pixels == (80 - 2) * (48 - 2)
    assert 0 < blur.clarity < sharp.clarity < 1


def test_subpixel_offscreen_small_and_empty_regions(ramp):
    image, mask = ramp
    measure = stage()
    q = measure(image, mask, box(-0.5, 3.5, 9.5, 13.5), rules=Rules())
    assert q.coverage == pytest.approx(0.95) and q.visible_px == pytest.approx(95)
    for quad in (box(3, 3, 5, 15), box(100, 100, 110, 120)):
        q = measure(image, mask, quad, rules=Rules())
        assert q.insufficient_support and q.quality == q.clarity == 0
    mask[:] = False
    q = measure(image, mask, box(0, 0, 80, 48), rules=Rules())
    assert q.area_ratio == q.visible_px == q.quality == 0


def test_measured_candidates_match_exposure_segment(ramp):
    image, mask = ramp
    rules = Rules(
        min_score=0, min_area_ratio=0, min_clarity=0, full_area_ratio=0.75, min_duration_ms=0
    )
    quad = box(4, 4, 30, 19)

    class Logos:
        task = "obb"

        def predict(self, crop, size):
            return [{"quad": list(quad), "score": 0.45}]

    (logo,) = STAGES.get("board-logos")()(image, mask, Logos()).candidates
    q = stage(full_edge_rms=5)(image, mask, logo.quad, rules=rules, other_brands=1)
    cs = tuple(
        Candidate(str(i), brand, score, q.area_ratio, q.position, q.clarity, "img")
        for i, (brand, score) in enumerate([("A", 0.9), ("A", 0.1), ("B", 0.7)])
    )
    obs = Observation(0, 1000, "cut", True, cs)
    report = STAGES.get("exposure")()("video", [obs], rules)
    segment = report["brands"][0]["intervals"][0]["segments"][0]
    assert segment["quality"] == q.quality
    assert segment["weights"] == q.weights
    assert q.weights["clutter"] == 0.8
    assert q.quality == pytest.approx(prod(q.weights.values()))


def test_rigid_reflection_preserves_quality_and_bounds(np, ramp):
    import cv2

    image, mask = ramp
    rng = np.random.default_rng(2)
    measure = stage()
    rules = Rules(full_area_ratio=0.8)
    mask[8:15, 18:41] = False
    mirrored = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    for _ in range(35):
        points = cv2.boxPoints(
            (
                tuple(rng.uniform((6, 6), (74, 42))),
                tuple(rng.uniform(6, 23, 2)),
                rng.uniform(-90, 90),
            )
        )
        q = measure(image, mask, tuple(points.ravel()), rules=rules)
        points[:, 0] = 80 - points[:, 0]
        other = measure(mirrored, mask[:, ::-1], tuple(points.ravel()), rules=rules)
        assert q.position == pytest.approx(other.position, abs=1e-6)
        assert q.quality == pytest.approx(other.quality, abs=1e-6)
        assert all(
            0 <= x <= 1
            for x in (
                q.quality,
                q.coverage,
                q.position,
                q.clarity,
                q.area_ratio,
                *q.weights.values(),
            )
        )


def test_bad_inputs(ramp):
    image, mask = ramp
    quad = box(1, 1, 20, 20)
    for img, m, q, n in [
        (image.convert("L"), mask, quad, 0),
        (image, mask.T, quad, 0),
        (image, mask, (0, 0, 2, 2), 0),
        (image, mask, quad, True),
        (image, mask, quad, -1),
    ]:
        with pytest.raises(ConfigError):
            stage()(img, m, q, rules=Rules(), other_brands=n)
