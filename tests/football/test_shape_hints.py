"""Exercise static symbols, event text veto, and compatibility with the text-only mode."""

import pytest
from PIL import Image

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
