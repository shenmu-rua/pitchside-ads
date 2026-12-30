"""Cross-broadcast review never edits billing data or leaks rejected neighbors."""

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.analysis import AnalysisConfig, load_cross_gallery
from pitchside_ads.football.export_verify import text_lexicon
from pitchside_ads.football.plugins import cross_gallery
from pitchside_ads.football.registry import STAGES

pytest.importorskip("cv2")


@pytest.fixture
def cfg():
    return load_cross_gallery("configs/football/sponsors-text.json")


@pytest.mark.parametrize(
    "bad",
    [
        {"min_exact": float("nan")},
        {"min_length": True},
        {"sha256": "bad"},
        {"aliases": {"x": ["foo-bar"], "fooBar": []}},
        {"aliases": {"a": []}},
        {"aliases": {"a": "not-list"}},
    ],
)
def test_bad_config(cfg, bad):
    with pytest.raises(ConfigError):
        STAGES.get("cross-gallery")(**(cfg | bad))


def test_gallery_binding(cfg):
    stage = STAGES.get("cross-gallery")(**cfg)
    with pytest.raises(ConfigError):
        stage.bind("missing", ["other"], cfg["gallery_sha256"])
    with pytest.raises(ConfigError):
        stage.bind("missing", cfg["aliases"], "1" * 64)
    with pytest.raises(ConfigError):
        AnalysisConfig(cross_gallery=cfg, temporal={})
    with pytest.raises(ConfigError):
        AnalysisConfig(cross_gallery=cfg, ocr={})
    assert text_lexicon(cfg)["kiamotors"] == "kia"


@pytest.mark.parametrize(
    ("texts", "brand", "action"),
    [
        ([("VISA", 0.8)], "visa", "corrects"),
        ([("KIA MOTORS", 0.92)], "kia", "corrects"),
        ([("万达Wanda", 0.91)], "wanda", "agrees"),
        ([("visa", 0.79)], None, None),
        ([("KIA", 0.99)], None, None),
        ([("VISA", 0.95), ("adidas", 0.89)], None, None),
        ([("V1SA", 0.99)], None, None),
        ([("outside", 0.99)], None, None),
    ],
)
def test_reader(cfg, monkeypatch, texts, brand, action):
    answers = iter(texts)
    monkeypatch.setattr(cross_gallery, "_Reader", lambda *_: lambda image: next(answers, ("", 0)))
    stage = STAGES.get("cross-gallery")(**cfg)
    stage.bind("test", cfg["aliases"], cfg["gallery_sha256"])
    match = dict(brand_id=None, best_id="wanda", second_id="kia", reference_sha256="1" * 64)
    stage(Image.new("RGB", (80, 24)), match)
    assert match.get("text_hint", {}).get("brand_id") == brand
    assert match.get("text_hint", {}).get("action") == action
    assert match["withheld"] == "unverified_visual"
    assert all(match[k] is None for k in ("best_id", "second_id", "reference_sha256", "brand_id"))


def test_hidden_never_auto_confirmed(cfg, monkeypatch):
    monkeypatch.setattr(cross_gallery, "_Reader", lambda *_: lambda image: ("Visa", 0.99))
    stage = STAGES.get("cross-gallery")(**cfg)
    stage.bind("test", cfg["aliases"], cfg["gallery_sha256"])
    match = dict(brand_id=None, best_id=None, withheld="low_score")
    stage(Image.new("RGB", (80, 24)), match)
    assert match["withheld"] == "low_score" and match["text_hint"]["action"] == "adds"
    assert match["brand_id"] is None
    with pytest.raises(ConfigError):
        stage(Image.new("RGB", (80, 24)), {"brand_id": "known"})
