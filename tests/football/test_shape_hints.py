"""Exercise static symbols, event text veto, and compatibility with the text-only mode."""

import pytest
from PIL import Image, ImageDraw

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.analysis import load_cross_gallery
from pitchside_ads.football.export_verify import check_vote_config, graphic_choice
from pitchside_ads.football.plugins import cross_gallery
from pitchside_ads.football.registry import STAGES

pytest.importorskip("cv2")


@pytest.fixture
def cfg():
    return load_cross_gallery("configs/football/sponsors-shapes.json")


@pytest.mark.parametrize("bad", [["visa"], [""], ["FIFA"], ["fifa", "fifa"], ["a"]])
def test_exclusion_policy(cfg, bad):
    with pytest.raises(ConfigError):
        STAGES.get("cross-gallery")(**(cfg | dict(exclude_words=bad)))


def test_competing_ocr_never_becomes_a_graphic(cfg, monkeypatch):
    answers = iter([("Visa", 0.99), ("FIFA.com", 0.96), ("VISA", 0.85)])
    monkeypatch.setattr(cross_gallery, "_Reader", lambda *_: lambda image: next(answers))
    stage = STAGES.get("cross-gallery")(**cfg)
    stage.bind("dummy", cfg["aliases"], cfg["gallery_sha256"])
    m = dict(brand_id=None, best_id="visa")
    stage(Image.new("RGB", (45, 28)), m)
    assert m["excluded_text"] == dict(word="fifacom", score=0.96)
    assert m["best_id"] is None and not stage.graphics.pending
    assert "graphic_anchor" not in m and "text_hint" not in m


def test_template_without_text_and_conflicting_evidence(cfg):
    from pitchside_ads.football.export_verify import shape_anchors

    policy = cfg["graphics"]
    for i, row in enumerate(policy["shapes"]):
        codes = [row["code"]] * 8
        h = graphic_choice(codes, [], policy)
        assert h["source_id"] == f"shape:{i}" and h["brand_id"] == row["brand_id"]
        assert graphic_choice(codes, [], {k: v for k, v in policy.items() if k != "shapes"}) is None
        rival = shape_anchors([row | dict(brand_id="visa")])
        assert graphic_choice(codes, rival, policy) is None
    with pytest.raises(ConfigError):
        STAGES.get("graphic-hints")(**(policy | dict(shapes=[row, row])))
    with pytest.raises(ConfigError):
        STAGES.get("cross-gallery")(
            **(cfg | dict(graphics=policy | dict(shapes=[row | dict(brand_id="absent")])))
        )
    with pytest.raises(ValueError):
        check_vote_config({"board_logos": {"detail_recheck": True}}, {})


def test_no_text_in_recording(cfg):
    stage = STAGES.get("graphic-hints")(**cfg["graphics"])
    pending = {"brand_id": None}
    stage.pending.append((pending, [cfg["graphics"]["shapes"][0]["code"]] * 8))
    stage([], check=lambda: None)
    assert pending["graphic_hint"]["brand_id"] == "adidas"
    assert pending["brand_id"] is None


def _symbol(background, ink):
    patch = Image.new("RGB", (176, 90), background)
    draw = ImageDraw.Draw(patch)
    for x, y in [(25, 55), (59, 39), (93, 23)]:
        draw.polygon(
            [
                (x, y + 10),
                (x + 25, y),
                (x + 25 + int((73 - y) * 0.65), 73),
                (x + int((63 - y) * 0.65), 73),
            ],
            fill=ink,
        )
    return patch


@pytest.mark.parametrize(
    "background,ink",
    [("navy", "orange"), ("orange", "navy"), ("yellow", "purple"), ("black", "cyan")],
)
def test_silhouette_match_and_replay(cfg, background, ink):
    policy = cfg["graphics"]
    stage = STAGES.get("graphic-hints")(**policy)
    query = {"brand_id": None}
    stage.collect(_symbol(background, ink), query)
    stage([], check=lambda: None)
    hint = query["graphic_hint"]
    assert hint["source_id"] == "shape:1" and hint["brand_id"] == "adidas"
    assert query["brand_id"] is None
    probe = query["graphic_probe"]
    assert graphic_choice(hint["views"], [], policy, probe) == hint
    assert graphic_choice(hint["views"], [], policy, probe | {"dx": 0}) is None
    with pytest.raises(ValueError):
        graphic_choice(hint["views"], [], policy, probe | {"silhouette": "abc"})


def test_reject_blurred_graphic_despite_exact_appearance(cfg):
    import cv2
    import numpy as np

    stage = STAGES.get("graphic-hints")(**cfg["graphics"])
    patch = cv2.blur(np.asarray(_symbol("black", "white")), (51, 1))
    anchor = {"text_hint": {"brand_id": "visa"}}
    pending = {}
    stage.collect(patch, pending)
    stage.collect(patch, anchor)
    stage(
        [{"logos": [{"id": "a", "match": anchor}, {"id": "b", "match": pending}]}],
        check=lambda: None,
    )
    assert "graphic_hint" not in pending
    probe = pending["graphic_probe"]
    assert probe["dx"] < cfg["graphics"]["min_edge_balance"] * probe["dy"]


def test_reject_silhouette_without_board_support(cfg):
    stage = STAGES.get("graphic-hints")(**cfg["graphics"])
    pending = {}
    stage.collect(_symbol("orange", "navy"), pending)
    stage(
        [{"logos": [{"id": "a", "match": pending, "quality": {"insufficient_support": True}}]}],
        check=lambda: None,
    )
    assert "graphic_hint" not in pending


def test_arch_silhouette_has_no_legacy_colour_match(cfg):
    policy = cfg["graphics"]
    stage = STAGES.get("graphic-hints")(**policy)
    patch = Image.new("RGB", (200, 100), "purple")
    draw = ImageDraw.Draw(patch)
    for center in (80, 120):
        draw.arc((center - 26, 13, center + 26, 149), 180, 360, fill="yellow", width=12)
    query = {}
    stage.collect(patch, query)
    stage([], check=lambda: None)
    hint = query["graphic_hint"]
    assert hint["brand_id"] == "mcdonalds"
    legacy = {k: v for k, v in policy.items() if k not in ("min_edge_balance", "min_silhouette")}
    assert graphic_choice(hint["views"], [], legacy) is None
    # A genuine OCR source supporting a different brand vetoes the geometric match.
    from pitchside_ads.football.export_verify import shape_anchors

    rival = shape_anchors([dict(brand_id="visa", code=hint["views"][0])])
    assert graphic_choice(hint["views"], rival, policy, query["graphic_probe"]) is None


@pytest.mark.parametrize("word", ["FIFA", "UEFA", "1234"])
def test_lettering_is_not_a_shape(cfg, word):
    stage = STAGES.get("graphic-hints")(**cfg["graphics"])
    patch = Image.new("RGB", (176, 90), "navy")
    ImageDraw.Draw(patch).text((6, 8), word, fill="orange", font_size=46)
    pending = {}
    stage.collect(patch, pending)
    stage([], check=lambda: None)
    assert "graphic_hint" not in pending


@pytest.mark.parametrize(
    "key,value",
    [
        ("min_edge_balance", False),
        ("min_silhouette", 0),
        ("min_silhouette", float("inf")),
        ("min_edge_balance", 1.1),
    ],
)
def test_invalid_graphic_quality_policy(cfg, key, value):
    with pytest.raises(ConfigError):
        STAGES.get("graphic-hints")(**(cfg["graphics"] | {key: value}))


def test_silhouette_policy_requires_templates_and_keeps_legacy_shape_config(cfg):
    policy = cfg["graphics"].copy()
    shapes = policy.pop("shapes")
    with pytest.raises(ConfigError, match="轮廓模板"):
        STAGES.get("graphic-hints")(**policy)
    policy["shapes"] = [{k: v for k, v in row.items() if k != "silhouette"} for row in shapes]
    with pytest.raises(ConfigError, match="轮廓模板"):
        STAGES.get("cross-gallery")(**(cfg | dict(graphics=policy)))
    policy.pop("min_edge_balance")
    policy.pop("min_silhouette")
    legacy = STAGES.get("graphic-hints")(**policy)
    pending = {}
    legacy.collect(_symbol("navy", "orange"), pending)
    assert "graphic_probe" not in pending
    assert legacy.policy == policy
