"""原图候选须按几何匹配，标注范围外的未知对象不计误报。"""

import pytest
from PIL import Image

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.tile_study import board_variants, evaluate_frame, summarize
from pitchside_ads.football.plugins.board_logos import LogoCandidate, LogoFrame
from pitchside_ads.football.registry import STAGES


def test_one_to_one_and_unknown_regions():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    mask = np.ones((30, 60), bool)

    def candidate(x, score):
        return LogoCandidate(
            0,
            (x, 0, x + 10, 0, x + 10, 10, x, 10),
            score,
            1.0,
            (),
            patch=Image.new("RGB", (10, 10)),
        )

    first = candidate(0, 0.8)
    other = candidate(30, 0.85)
    frame = LogoFrame(((0, 0, 8, 30),), (first, other, candidate(0, 0.9)), 0, 1)
    row = evaluate_frame([first.quad], [(0, 0, 30, 30)], mask, frame, min_coverage=0.7)
    assert row["targets"][0]["hit"] == 0
    assert [d["status"] for d in row["detections"]] == ["tp", "outside", "fp"]
    assert row["counts"]["contained"] == 0 and row["counts"]["covered"] == 1
    stats = summarize([dict(match="a", **row), dict(match="b", **row)])
    assert stats["total"]["tp"] == 2 and stats["games"]["a"]["fp"] == 1
    with pytest.raises(ConfigError):
        evaluate_frame([other.quad], [(0, 0, 30, 30)], mask, frame, min_coverage=0.7)


def test_empty_study_rejected():
    with pytest.raises(ConfigError):
        summarize([])


def test_board_consistency_uses_original_coordinates_and_strict_shape():
    np = pytest.importorskip("numpy")
    image = Image.new("RGB", (10, 4))
    image.putpixel((0, 0), (255, 0, 0))
    original = np.zeros((4, 10), bool)
    original[:, :3] = True
    other = np.zeros_like(original)
    other[:, -4:] = True
    gate = STAGES.get("board-visibility")(min_area_ratio=0.3)

    class Predictor:
        def __init__(self, *masks):
            self.masks = iter(masks)
            self.calls = []

        def predict(self, frame, size):
            self.calls.append(frame.getpixel((0, 0)))
            return next(self.masks)

    predictor = Predictor(original, other)
    result = board_variants(image, predictor, gate, flip=True)
    assert predictor.calls == [(255, 0, 0), (0, 0, 0)]
    assert result["consistent"].sum() == 12 and result["union"].sum() == 16
    assert result["union"][:, 3].all() and not result["union"][:, 9].any()
    assert original.sum() == 12
    rejected = board_variants(image, Predictor(original, original), gate, flip=True)
    assert not rejected["consistent"].any() and not rejected["union"].any()
    assert rejected["baseline"].any()
    weak = board_variants(image, Predictor(np.zeros_like(original)), gate, flip=True)
    assert not any(mask.any() for mask in weak.values())
    assert set(board_variants(image, Predictor(original), gate)) == {"baseline"}
    with pytest.raises(ConfigError):
        board_variants(image, Predictor(original.T), gate)
