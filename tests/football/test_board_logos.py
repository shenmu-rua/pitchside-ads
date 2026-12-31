"""只用合成帧验证原图几何，不加载模型、视频或正式数据。"""

import importlib.util

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.registry import STAGES

NAME = "board-logos"

LAYOUT = dict(columns=[0, 0.25, 0.5, 0.75, 1], top=0, bottom=0.25, contrast=0.3)


@pytest.mark.parametrize(
    "bad",
    [
        {"columns": [0, 0.5, 0.5, 0.75, 1]},
        {"columns": [0, 1]},
        {"contrast": False},
        {"contrast": 0},
        {"bottom": -1},
        {"top": float("nan")},
        {"top": 0.25},
    ],
)
def test_invalid_scoreboard(bad):
    with pytest.raises(ConfigError):
        stage(scoreboard=LAYOUT | bad)


def test_scoreboard_requires_full_layout_and_preserves_other_ads(np):
    image = Image.new("RGB", (120, 80), "black")
    image.paste("red", (30, 0, 60, 20))
    image.paste("white", (90, 0, 120, 20))
    gate = STAGES.get("scoreboard")(**LAYOUT)
    assert gate(image) == (0, 0, 120, 20)
    assert gate(image.resize((1, 1))) is None
    mask = np.ones((80, 120), dtype=bool)

    def run(**params):
        return stage(**params)(
            image, mask, Predictor([box(5, 4, 24, 16), box(5, 14, 24, 26)])
        ).candidates

    assert all(c.patch for c in run())
    ad, team = run(scoreboard=LAYOUT, edge_review=True)
    assert team.reasons == ("scoreboard",) and team.patch is None
    assert ad.patch is not None and not ad.reasons
    image.paste("black", (90, 0, 120, 20))
    assert gate(image) is None and all(c.patch for c in run(scoreboard=LAYOUT))


def stage(**options):
    return STAGES.get(NAME)(**STAGES.check_params(NAME, options, where="football"))


class Predictor:
    task = "obb"

    def __init__(self, *batches):
        self.batches = iter(batches)
        self.calls = []

    def predict(self, crop, size):
        assert crop.mode == "RGB" and crop.size == size
        self.calls.append(crop)
        return next(self.batches)


def box(x1, y1, x2, y2, score=0.9):
    return {"score": score, "quad": [x1, y1, x2, y1, x2, y2, x1, y2]}


@pytest.fixture
def np():
    pytest.importorskip("cv2")
    return pytest.importorskip("numpy")


def test_discovery_and_optional_dependencies(monkeypatch):
    assert STAGES.entry(NAME).meta["extra"] == "infer"
    assert not STAGES.broken
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert set(STAGES.missing(NAME)) == {"cv2", "numpy"}
    assert stage().max_tiles == 16


@pytest.mark.parametrize(
    "options",
    [
        {"tile_size": 3},
        {"min_side": True},
        {"min_area": 0},
        {"max_tiles": -1},
        {"overlap": float("nan")},
        {"overlap": 1},
        {"duplicate_iou": 0},
        {"min_coverage": 1.01},
        {"unknown": 5},
        {"edge_recheck": 1},
        {"detail_recheck": 1},
        {"detail_min_aspect": True},
        {"detail_min_aspect": 1.99},
        {"detail_min_aspect": float("inf")},
        {"context_pixels": True},
        {"context_pixels": -1},
        {"context_pixels": 21, "tile_size": 20},
    ],
)
def test_bad_parameters(options):
    with pytest.raises(ConfigError):
        stage(**options)


def test_detail_is_opt_in_supplemental_and_only_on_empty_long_boards(np):
    image = Image.new("RGB", (100, 60))
    mask = np.zeros((60, 100), bool)
    mask[10:30, 10:90] = True
    detail = stage(detail_recheck=True)
    expected = ((10, 10, 90, 30),)
    assert stage()(image, mask, Predictor([]), supplemental=True).tiles == expected
    assert detail(image, mask, Predictor([])).tiles == expected
    found = detail(image, mask, Predictor([box(10, 3, 30, 16)]), supplemental=True)
    assert found.tiles == expected and found.candidates[0].patch is not None
    small = mask.copy()
    small[:, 50:] = False
    assert len(detail(image, small, Predictor([]), supplemental=True).tiles) == 1


def test_detail_view_mapping_duplicates_and_scoreboard(np):
    image = Image.new("RGB", (100, 60))
    mask = np.zeros((60, 100), bool)
    mask[10:30, 10:90] = True
    p = Predictor(
        [],
        [box(24, 8, 36, 23), box(0, 0, 8, 4)],
        [box(4, 8, 16, 23, score=0.8), box(1, 8, 40, 20)],
        [box(10, 6, 30, 21)],
    )
    result = stage(detail_recheck=True, edge_review=True)(
        image, mask, p, supplemental=True, excluded_rect=(55, 0, 90, 60)
    )
    assert result.tiles == ((10, 10, 90, 30), (10, 5, 50, 35), (30, 5, 70, 35), (50, 5, 90, 35))
    candidate, duplicate = result.candidates
    assert candidate.patch.size == (12, 15) and candidate.tile_index == 1
    assert candidate.quad == tuple(box(34, 13, 46, 28)["quad"])
    assert duplicate.patch is None and duplicate.reasons == ("duplicate",)


def test_detail_budget_respects_vertical_clipping_and_skipped_tiles(np):
    mask = np.ones((80, 20), bool)
    p = Predictor([], [], [])
    result = stage(detail_recheck=True, max_tiles=3)(
        Image.new("RGB", (20, 80)), mask, p, supplemental=True
    )
    assert result.tiles == ((0, 0, 20, 80), (0, 0, 20, 40), (0, 20, 20, 60))
    assert result.skipped_tiles == 1


@pytest.mark.parametrize("vertical", [False, True])
def test_wide_detail_budget_spans_both_ends_and_tightens_local_mask(np, vertical):
    # 三个原始窗口。原始首片已有命中，仍须覆盖远端。六个计划细片只容两片。
    mask = np.zeros((60, 220), bool)
    mask[10:22, 10:115] = True
    mask[18:30, 105:210] = True
    if vertical:
        mask = mask.T
    image = Image.new("RGB", mask.shape[::-1])
    detail = stage(tile_size=100, max_tiles=5, detail_recheck=True)
    main = detail(image, mask, Predictor([box(2, 2, 10, 10)], [], []))
    p = Predictor([box(2, 2, 10, 10)], [], [], [], [box(4, 4, 12, 12)])
    result = detail(image, mask, p, supplemental=True)
    assert result.tiles[:3] == main.tiles
    assert result.candidates[0] == main.candidates[0]
    assert len(p.calls) == 5 and result.skipped_tiles == 4
    if vertical:
        assert result.tiles[3:] == ((7, 10, 25, 60), (15, 160, 33, 210))
        assert result.candidates[1].quad == tuple(box(19, 164, 27, 172)["quad"])
    else:
        assert result.tiles[3:] == ((10, 7, 60, 25), (160, 15, 210, 33))
        assert result.candidates[1].quad == tuple(box(164, 19, 172, 27)["quad"])
    assert result.candidates[1].patch.size == (8, 8)


@pytest.mark.parametrize("budget", [3, 4])
def test_wide_detail_when_budget_exhausted_or_one_slot_remains(np, budget):
    image = Image.new("RGB", (200, 20))
    mask = np.ones((20, 200), bool)
    p = Predictor([], [], [], [box(6, 4, 22, 15)])
    result = stage(tile_size=100, max_tiles=budget, detail_recheck=True)(
        image, mask, p, supplemental=True, excluded_rect=(75, 0, 125, 20)
    )
    assert not result.candidates
    assert len(p.calls) == budget
    assert result.skipped_tiles == 9 - budget
    if budget == 4:
        assert result.tiles[-1] == (75, 0, 125, 20)


def test_context_is_clipped_and_centers_remain_in_original_window(np):
    pixels = Image.new("RGB", (60, 40))
    mask = np.zeros((40, 60), bool)
    mask[4:20, 20:40] = True
    predictor = Predictor([box(8, 4, 24, 16), box(24, 5, 32, 15), box(0, 4, 6, 10)])
    frame = stage(context_pixels=8)(pixels, mask, predictor)
    assert frame.tiles == ((12, 0, 48, 28),)
    assert predictor.calls[0].size == (36, 28)
    assert len(frame.candidates) == 1
    assert frame.candidates[0].quad == tuple(box(20, 4, 36, 16)["quad"])
    assert frame.candidates[0].patch is not None


def test_context_does_not_expand_mask_or_spend_extra_budget(np):
    mask = np.zeros((30, 50), bool)
    mask[10:20, :40] = True
    predictor = Predictor([box(0, 0, 20, 24)])
    frame = stage(tile_size=20, max_tiles=1, context_pixels=10)(
        Image.new("RGB", (50, 30)), mask, predictor
    )
    assert frame.tiles == ((0, 0, 30, 30),) and frame.skipped_tiles == 2
    assert "low_coverage" in frame.candidates[0].reasons
    assert frame.candidates[0].patch is None


def test_input_contract(np):
    pixels = Image.new("RGB", (32, 16))
    mask = np.ones((16, 32), bool)
    with pytest.raises(ConfigError, match="RGB"):
        stage()(pixels.convert("L"), mask, Predictor())
    for invalid in (mask.T, mask[..., None], mask.astype(np.uint8)):
        with pytest.raises(ConfigError, match="bool"):
            stage()(pixels, invalid, Predictor())
    with pytest.raises(ConfigError, match="OBB"):
        stage()(pixels, mask, object())
    with pytest.raises(ConfigError, match="四角"):
        stage()(pixels, mask, Predictor([{"quad": [1, 1, 8, 8], "score": 0.8}]))
    with pytest.raises(ConfigError, match="凸四边形"):
        stage()(pixels, mask, Predictor([box(1, 1, 1, 2)]))
    with pytest.raises(ConfigError, match="置信度"):
        stage()(pixels, mask, Predictor([box(0, 0, 8, 8, float("nan"))]))


def test_empty_noise_and_blank_sign(np):
    pixels = Image.new("RGB", (80, 40))
    mask = np.zeros((40, 80), bool)
    predictor = Predictor([])
    empty = stage()(pixels, mask, predictor)
    assert empty.tiles == empty.candidates == ()
    assert not predictor.calls and not empty.ignored_components
    mask[2:4, 3:5] = True
    mask[6:8, 3:77] = True
    noise = stage()(pixels, mask, predictor)
    assert noise.ignored_components == 2
    assert not noise.tiles and not predictor.calls
    mask[15:23, 10:18] = True
    result = stage()(pixels, mask, predictor)
    assert result.tiles == ((10, 15, 18, 23),)
    assert result.candidates == () and len(predictor.calls) == 1


def test_budget_prioritizes_large_components_and_reports_unseen_tiles(np):
    mask = np.zeros((100, 170), bool)
    mask[::4, ::4] = True
    mask[81:91, 10:160] = True
    pixels = Image.new("RGB", (170, 100))
    # 单像素噪声故意通过面积过滤，每个点仍不能单独触发一次前向。
    predictor = Predictor([], [], [])
    result = stage(min_area=1, min_side=1, tile_size=80, overlap=0.25, max_tiles=3)(
        pixels, mask, predictor
    )
    assert len(predictor.calls) == len(result.tiles) == 3
    assert result.skipped_tiles > 900
    assert result.ignored_components == 0
    assert all(top >= 80 and right - left == 80 for left, top, right, _ in result.tiles)


def test_vertical_tiling_and_capped_step(np):
    mask = np.ones((26, 10), bool)
    pixels = Image.new("RGB", (10, 26))
    result = stage(tile_size=12, overlap=0.25)(pixels, mask, Predictor([], [], []))
    assert result.tiles == ((0, 0, 10, 12), (0, 7, 10, 19), (0, 14, 10, 26))
    capped = stage(tile_size=12, overlap=0.999, max_tiles=1)(pixels, mask, Predictor([]))
    assert capped.skipped_tiles == 14
    assert capped.tiles == result.tiles[:1]


@pytest.mark.parametrize("reverse", [True, False])
def test_tight_crop_pixel_identity_and_vertex_order(np, reverse):
    pixels = np.arange(24 * 48 * 3, dtype=np.uint8).reshape(24, 48, 3)
    image = Image.fromarray(pixels)
    mask = np.zeros((24, 48), bool)
    mask[4:20, 10:42] = True
    mask[6:8, 11:14] = False
    vertices = [(26, 13), (5, 13), (5, 3), (26, 3)]
    if reverse:
        vertices.reverse()
    predictor = Predictor([{"score": 0.8, "quad": [v for p in vertices for v in p]}])
    result = stage()(image, mask, predictor)
    assert result.tiles == ((10, 4, 42, 20),)
    np.testing.assert_array_equal(np.asarray(predictor.calls[0]), pixels[4:20, 10:42])
    (candidate,) = result.candidates
    assert candidate.quad == tuple(v for x, y in vertices for v in (x + 10, y + 4))
    assert candidate.coverage == 1 and not candidate.reasons
    assert candidate.patch.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(candidate.patch), pixels[7:17, 15:36])


def test_fractional_overlap_occlusion_and_offscreen_denominator(np):
    image = Image.new("RGB", (48, 24))
    mask = np.ones((24, 48), bool)
    mask[2:20, 8:10] = False
    rows = [
        box(0.5, 4, 10.5, 14),
        box(7.5, 4, 11.5, 14),
        box(-5, 4, 5, 14),
        box(18, 4, 21, 14),
        box(49, 4, 59, 14),
    ]
    result = stage(min_coverage=0.8)(image, mask, Predictor(rows))
    good, hole, outside, tiny, missed = result.candidates
    assert good.coverage == pytest.approx(0.8)
    assert type(good.coverage) is float
    assert type(hole.coverage) is float
    assert good.patch is not None and not good.reasons
    assert hole.coverage == outside.coverage == pytest.approx(0.5)
    assert hole.reasons == ("low_coverage",)
    assert outside.quad[0] == -5
    assert set(outside.reasons) == {"outside_frame", "low_coverage", "tile_edge"}
    assert tiny.reasons == ("too_small",)
    assert missed.coverage == 0
    assert all(c.patch is None for c in result.candidates[1:])


def test_edge_recheck_requires_independent_full_detection_and_budget(np):
    image = Image.new("RGB", (100, 80))
    mask = np.zeros((80, 100), dtype=bool)
    mask[30:50, 20:80] = True
    initial = [box(-1, 2, 19, 18)]
    follow = [box(15, 18, 35, 34), box(46, 18, 65, 34), box(15, 2, 35, 12)]
    result = stage(edge_recheck=True)(image, mask, Predictor(initial, follow))
    assert len(result.tiles) == 2
    assert len(result.candidates) == 2
    assert result.candidates[0].patch is not None
    assert result.candidates[0].tile_index == 1
    assert result.candidates[1].reasons == ("tile_edge", "duplicate")
    for config, skipped in [({}, 0), ({"edge_recheck": True, "max_tiles": 1}, 1)]:
        result = stage(**config)(image, mask, Predictor(initial))
        assert result.candidates[0].patch is None
        assert result.skipped_tiles == skipped


def test_diamond_coverage_uses_quad_not_bounding_box(np):
    image = Image.new("RGB", (24, 24))
    mask = np.ones((24, 24), bool)
    mask[2:12, 2:12] = False
    # 菱形左上 1/4 被遮挡，另扣右下角的一个完整像素。
    mask[13, 13] = False
    row = {"score": 0.8, "quad": [2, 12, 12, 2, 22, 12, 12, 22]}
    (candidate,) = stage()(image, mask, Predictor([row])).candidates
    assert candidate.coverage == pytest.approx(149 / 200)


def test_overlapping_tiles_prefer_complete_candidate_then_score(np):
    mask = np.ones((16, 36), bool)
    image = Image.new("RGB", (36, 16))
    split = stage(tile_size=24, overlap=0.5)
    result = split(image, mask, Predictor([box(12, 2, 20, 14, 0.8)], [box(0, 2, 8, 14, 0.95)]))
    assert result.tiles == ((0, 0, 24, 16), (12, 0, 36, 16))
    good, edge = result.candidates
    assert good.quad == edge.quad
    assert good.patch is not None and good.tile_index == 0
    assert good.duplicate_of is None
    assert edge.reasons == ("tile_edge", "duplicate")
    assert edge.patch is None and edge.duplicate_of == 0
    result = split(image, mask, Predictor([box(13, 2, 21, 14, 0.8)], [box(1, 2, 9, 14, 0.85)]))
    winner, other = result.candidates
    assert winner.tile_index == 1 and winner.score == 0.85
    assert other.reasons == ("duplicate",) and other.duplicate_of == 0


def test_intersecting_rotated_logos_with_identical_bounds_remain_distinct(np):
    mask = np.ones((16, 36), bool)
    image = Image.new("RGB", (36, 16))
    split = stage(tile_size=24, overlap=0.5, min_side=1)
    a = {"score": 0.8, "quad": [13, 2, 15, 2, 23, 12, 21, 12]}
    b = {"score": 0.8, "quad": [9, 2, 11, 2, 3, 12, 1, 12]}
    first, second = split(image, mask, Predictor([a], [b])).candidates
    assert first.tile_index == 0 and second.tile_index == 1
    assert first.patch is not None and second.patch is not None


def test_rectification_preserves_color_and_orientation_on_trapezoid(np):
    pixels = np.zeros((40, 60, 3), np.uint8)
    pixels[:20, :30] = (255, 0, 0)
    pixels[:20, 30:] = (0, 255, 0)
    pixels[20:, 30:] = (0, 0, 255)
    pixels[20:, :30] = (255, 255, 0)
    image = Image.fromarray(pixels)
    row = {"score": 0.8, "quad": [44, 32, 13, 28, 5, 6, 53, 10]}
    (candidate,) = stage()(image, np.ones((40, 60), bool), Predictor([row])).candidates
    patch = np.asarray(candidate.patch)
    assert tuple(patch[2, 2]) == (255, 0, 0)
    assert tuple(patch[2, -3]) == (0, 255, 0)
    assert tuple(patch[-3, -3]) == (0, 0, 255)
    assert tuple(patch[-3, 2]) == (255, 255, 0)


def test_random_quads_match_sum_of_visible_pixel_intersections(np):
    import cv2

    from pitchside_ads.eval.logo_obb import quad_iou

    # 独立基准逐个可见像素裁切求交，与逐边积分的实现无关。
    rng = np.random.default_rng(7)
    image = Image.new("RGB", (16, 12))
    split = stage(max_tiles=1)
    for _ in range(36):
        mask = np.ones((12, 16), bool)
        mask[2:-2, 2:-2] = rng.random((8, 12)) > 0.5
        center = tuple(rng.uniform((-3, -2), (19, 14)))
        size = tuple(rng.uniform(2, 15, 2))
        q = cv2.boxPoints((center, size, rng.uniform(-90, 90)))
        if rng.random() > 0.5:
            q = q[::-1].copy()
        expected = sum(
            quad_iou(
                q,
                np.array([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], dtype=np.float32),
                crowd=True,
            )
            for y, x in zip(*np.nonzero(mask), strict=True)
        )
        row = {"score": 0.1, "quad": q.ravel().tolist()}
        (candidate,) = split(image, mask, Predictor([row])).candidates
        assert candidate.coverage == pytest.approx(expected, abs=1e-10)


def test_predictor_failure_is_not_a_blank_frame(np):
    class Broken(Predictor):
        def predict(self, crop, size):
            raise RuntimeError("预测失败")

    with pytest.raises(RuntimeError, match="预测失败"):
        stage()(Image.new("RGB", (16, 16)), np.ones((16, 16), bool), Broken())


@pytest.mark.parametrize("offset", [39, 40])
def test_template_gate_requires_a_real_obb_and_keeps_name_only(tmp_path, np, monkeypatch, offset):
    import json

    from pitchside_ads.football.mark_search import gallery_digest

    path = tmp_path / "gallery.json"
    png = tmp_path / "mark.png"
    rng = np.random.default_rng(19)
    mark = rng.integers(0, 255, (22, 62, 3), dtype=np.uint8)
    Image.fromarray(mark).save(png)
    item = {"filename": png.name, "sha256": gallery_digest(png), "brand": "Example"}
    path.write_text(json.dumps({"items": [item]}))
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_MARKS", str(path))
    gate = stage(marks_sha256=gallery_digest(path))
    image = Image.new("RGB", (240, 24))
    image.paste(Image.fromarray(mark), (offset, 1))
    mask = np.ones((24, 240), dtype=bool)

    # An unrelated OBB on the slogan must not survive. A targeted retry may recover the mark.
    class Retry:
        task = "obb"

        def predict(self, crop, size):
            if size == image.size:
                return [box(130, 1, 210, 22)]
            return [box(21, 1, 82, 22)]

    assert not gate(image, mask, Predictor([], [])).candidates
    result = gate(image, mask, Retry())
    assert len(result.candidates) == 1
    assert result.candidates[0].template_hint == "Example"
    monkeypatch.delenv("PITCHSIDE_FOOTBALL_MARKS")
    local = stage(marks_sha256=gallery_digest(path), marks_file=str(path))
    assert local(image, mask, Retry()).candidates[0].template_hint == "Example"
    monkeypatch.setenv("PITCHSIDE_FOOTBALL_MARKS", str(path))
    assert max(result.candidates[0].quad[::2]) < 110
    # The OBB encloses only the word in a compound graphic. It must be contained.
    word_only = gate(image, mask, Predictor([box(63, 2, 99, 21)]))
    assert len(word_only.candidates) == 1
    assert min(word_only.candidates[0].quad[::2]) < 45
    assert not gate(image, mask, Predictor([box(64, 1, 126, 22)], [])).candidates
    assert not gate(image, np.zeros_like(mask), Predictor()).candidates
    assert not gate.support
    assert not gate(image, mask, Retry(), excluded_rect=(0, 0, 110, 24)).candidates
    fast = stage(marks_sha256=gallery_digest(path), match_marks=True)
    detected = fast(image, mask, Retry()).candidates[0]
    matched = fast.match_template(detected)
    assert matched.brand_id == "Example"
    assert matched.score == detected.template_score and matched.score != detected.score
    assert not fast(image, mask, Predictor([], [])).candidates
    assert not fast(image, mask, Retry(), excluded_rect=(0, 0, 110, 24)).candidates
    from dataclasses import replace

    assert fast.match_template(replace(detected, review_reason="tile_edge")).brand_id is None
    assert fast.match_template(replace(detected, template_score=None)).brand_id is None
    path.write_text(json.dumps({"items": [item, {**item, "brand": "Other"}]}))
    ambiguous = stage(marks_sha256=gallery_digest(path), match_marks=True)
    assert not ambiguous(image, mask, Retry()).candidates
    # Only the same brand on an independently detected, disjoint patch can help.
    twin = image.copy()
    twin.paste(Image.fromarray(mark), (offset + 110, 1))
    boxes = [box(x, 1, x + 61, 22) for x in (offset, offset + 110)]

    def repeated(frame, name):
        hits = [
            (0.93, "Example", tuple(boxes[0]["quad"]), True),
            (0.69, name, tuple(boxes[1]["quad"]), False),
        ]
        monkeypatch.setattr(fast.marks, "search", lambda *a, **kw: hits)
        return fast(frame, mask, Predictor(boxes)).candidates[1]

    recovered = repeated(twin, "Example")
    assert recovered.template_anchor == 0
    assert fast.match_template(recovered).brand_id == "Example"
    assert repeated(image, "Example").template_hint is None
    assert repeated(twin, "Other").template_hint is None
    with pytest.raises(ConfigError):
        stage(match_marks=True)
    with pytest.raises(ConfigError):
        stage(marks_sha256="0" * 64)
    item["brand"] = "FIFA.com"
    path.write_text(json.dumps({"items": [item]}))
    with pytest.raises(ConfigError):
        stage(marks_sha256=gallery_digest(path))
