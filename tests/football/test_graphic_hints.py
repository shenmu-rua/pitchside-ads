import pytest
from PIL import Image, ImageDraw

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.analysis import load_cross_gallery
from pitchside_ads.football.export_verify import graphic_anchors, graphic_choice, text_lexicon
from pitchside_ads.football.registry import STAGES

pytest.importorskip("cv2")


@pytest.fixture
def config():
    return load_cross_gallery("configs/football/sponsors-graphic.json")["graphics"]


@pytest.fixture
def patch():
    image = Image.new("RGB", (70, 26), "navy")
    ImageDraw.Draw(image).polygon([(3, 2), (42, 21), (55, 6)], fill="white")
    return image


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_anchors", True),
        ("max_anchors", 257),
        ("min_similarity", float("nan")),
        ("min_margin", 0),
        ("max_chroma", 1.1),
    ],
)
def test_invalid(config, key, value):
    with pytest.raises(ConfigError):
        STAGES.get("graphic-hints")(**(config | {key: value}))


def test_graphic_source_and_replay(config, patch):
    stage = STAGES.get("graphic-hints")(**config)
    anchor = {"text_hint": {"brand_id": "visa"}}
    pending = {"brand_id": None}
    stage.collect(patch, pending)
    stage.collect(patch, anchor)
    frames = [{"logos": [{"id": "a", "match": anchor}, {"id": "b", "match": pending}]}]
    stage(frames, check=lambda: None)
    hint = pending["graphic_hint"]
    assert hint["source_id"] == "a" and hint["similarity"] == 1
    assert pending["brand_id"] is None and "graphic_hint" not in anchor
    refs = graphic_anchors(frames, 1)
    assert graphic_choice(hint["views"], refs, config) == hint
    assert graphic_choice(hint["views"], [*refs, ("x", "wanda", refs[0][2])], config) is None
    with pytest.raises(ValueError):
        graphic_choice(["bad"] * 8, refs, config)
    assert not stage.pending


def test_no_anchor_or_flat_image(config, patch):
    stage = STAGES.get("graphic-hints")(**config)
    stage.collect(Image.new("RGB", patch.size, "red"), {})
    assert not stage.pending
    pending = {}
    stage.collect(patch, pending)
    stage([{"logos": []}], check=lambda: None)
    assert not pending and not stage.pending
    with pytest.raises(ValueError):
        text_lexicon(load_cross_gallery("configs/football/sponsors-text.json") | {"graphics": {}})
