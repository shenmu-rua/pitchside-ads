"""只使用合成布尔掩膜和伪造的模型元数据。"""

from types import SimpleNamespace

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.eval.board_vote import (
    BoardVote,
    check_member,
    review_delta,
    supplemental_candidates,
    vote_masks,
)
from pitchside_ads.football.registry import STAGES


def test_review_queue_never_replaces_existing_box_or_exports_truth():
    pytest.importorskip("cv2")

    def box(x, score):
        return dict(
            quad=[x, 0, x + 12, 0, x + 12, 10, x, 10], score=score, status="tp", brand_id="private"
        )

    a, b = box(0, 0.2), box(20, 0.7)
    # 横向错开 4 个像素时 IoU 恰好为 0.5。
    extra = supplemental_candidates(
        [a], [box(4, 0.99), box(21, 0.6), b, box(40, 0.4), box(60, 0.5)]
    )
    assert len(extra) == 3 and extra[0]["quad"] == b["quad"]
    assert all(
        set(row) == {"quad", "score", "status"} and row["status"] == "review_only" for row in extra
    )
    assert a["status"] == "tp" and supplemental_candidates([a], []) == []
    base = dict(regions=[[0, 0, 50, 10]], targets=[dict(a, hit=0), dict(b, hit=None)])
    assert review_delta(base, extra) == dict(recovered=[1], fp=1, outside=1)
    assert review_delta(base, [a, b, b]) == dict(recovered=[1], fp=2, outside=0)


def test_equal_gate_and_distinct_vote_results():
    np = pytest.importorskip("numpy")
    masks = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=bool)
    saved = masks.copy()
    gate = STAGES.get("board-visibility")(min_area_ratio=0.5)
    result = vote_masks(*(m[None] for m in masks), gate)
    assert result["baseline"].tolist() == [[1, 1, 0, 0]]
    assert result["majority"].tolist() == [[1, 0, 1, 0]]
    assert result["anchored"].tolist() == [[1, 1, 1, 0]]
    assert result["all_union"].all()
    assert np.array_equal(saved, masks)


def test_majority_gate_does_not_leak_single_seed():
    np = pytest.importorskip("numpy")
    a = np.ones((2, 3), bool)
    b = np.zeros_like(a)
    gate = STAGES.get("board-visibility")(min_area_ratio=0.5)
    result = vote_masks(a, b, b, gate)
    assert result["baseline"].all()
    assert all(not v.any() for k, v in result.items() if k != "baseline")
    recovered = vote_masks(b, a, a, gate)
    assert not recovered["baseline"].any()
    assert recovered["majority"].all()
    for bad in (a.T, a.astype(float), a[0], None):
        with pytest.raises(ConfigError):
            vote_masks(a, b, bad, gate)
    model = SimpleNamespace(board=SimpleNamespace(predict=lambda frame, size: a.T))
    with pytest.raises(ConfigError):
        BoardVote((model, model, model), {}).predict(
            SimpleNamespace(width=3, height=2, size=(3, 2)), gate
        )


@pytest.mark.parametrize(
    "change",
    [
        {"part": "test"},
        {"simulated": True},
        {"threshold": 0.9},
        {"weights_sha256": "changed"},
        {"split_fp": "other"},
        {"calibration_sha256": "bad"},
    ],
)
def test_member_drift_rejected(change):
    row = dict(
        metrics_sha256="m",
        model="x",
        calibration="c",
        dataset_fp="d",
        split_fp="s",
        threshold=0.5,
        weights_sha256="w",
        imgsz=640,
    )
    board = dict(row, task="segment", part="val", simulated=False, calibration_sha256="m")
    check_member({"board": board}, row)
    with pytest.raises(ConfigError):
        check_member({"board": board | change}, row)
