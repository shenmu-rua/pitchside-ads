"""Cross-frame suggestions never confirm a brand."""

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.analysis import load_temporal
from pitchside_ads.football.export_verify import _check_temporal
from pitchside_ads.football.registry import STAGES

np = pytest.importorskip("numpy")


@pytest.fixture
def params():
    return load_temporal("configs/football/temporal-hints.json")


def frame(ms, direct=False, **kw):
    match = (
        {"score": 0.8, "margin": 0.1, "best_id": "A"}
        if direct
        else {"score": 0.6, "margin": 0.01, "withheld": "low_score"}
    )
    return (
        dict(
            start_ms=ms,
            width=100,
            height=50,
            cut_id=0,
            gap_before_ms=0,
            logos=[dict(id=str(ms), match=match)],
        )
        | kw
    )


def push(stage, f, vector=(1.0, 0.0), color=(0.1, 0, 0), brand="A"):
    stage(f, [(brand, np.array(vector), color, (0.1, 0, 0))])
    return f["logos"][0]["match"]


@pytest.mark.parametrize(
    "bad",
    [{"window_ms": 0}, {"capacity": True}, {"similarity": float("nan")}, {"color_cosine": 1.1}],
)
def test_invalid(params, bad):
    with pytest.raises(ConfigError):
        STAGES.get("temporal-hints")(**(params | bad))


def test_both_directions_no_cascade(params):
    stage = STAGES.get("temporal-hints")(**params)
    frames = [frame(0), frame(8000, True), frame(16000), frame(16001)]
    a, b, c, d = [push(stage, f) for f in frames]
    assert a["temporal"] == c["temporal"]
    assert "temporal" not in b and "temporal" not in d
    _check_temporal(frames, {"temporal": params}, True)
    a["temporal"]["source_id"] = "16000"
    with pytest.raises(ValueError):
        _check_temporal(frames, {"temporal": params}, True)


@pytest.mark.parametrize(
    "changes",
    [{"cut_id": 1}, {"gap_before_ms": 2}, {"width": 50}, {"start_ms": 0}, {"start_ms": 8001}],
)
def test_boundaries(params, changes):
    stage = STAGES.get("temporal-hints")(**params)
    push(stage, frame(0, True))
    assert "temporal" not in push(stage, frame(1) | changes)


@pytest.mark.parametrize(
    "flags",
    [{"brand": "B"}, {"vector": (0.0, 1.0)}, {"color": (-0.1, 0, 0)}, {"color": (0.25, 0, 0)}],
)
def test_reject(params, flags):
    stage = STAGES.get("temporal-hints")(**params)
    push(stage, frame(0, True))
    assert "temporal" not in push(stage, frame(1), **flags)


@pytest.mark.parametrize(
    ("reason", "score", "margin", "support", "similarity", "expected"),
    [
        ("low_score", 0.61, 0.01, 0.049, 0.99, False),
        ("low_score", 0.61, 0.01, 0.05, 0.78, True),
        ("low_score", 0.44, 0.02, 0.15, 0.99, False),
        ("low_margin", 0.69, 0.002, 0.04, 0.86, False),
        ("low_margin", 0.69, 0.002, 0.04, 0.96, True),
        ("low_margin", 0.73, 0.002, 0.031, 0.86, True),
        ("low_margin", 0.69, 0.007, 0.02, 0.86, True),
        ("low_margin", 0.69, 0, 0.06, 0.97, False),
        ("color_conflict", 0.8, 0.1, 0.2, 0.97, False),
    ],
)
def test_weak_anchors(params, reason, score, margin, support, similarity, expected):
    stage = STAGES.get("temporal-hints")(**params)
    source = frame(0, True)
    source["logos"][0]["match"]["margin"] = support
    target = frame(1)
    target["logos"][0]["match"].update(withheld=reason, score=score, margin=margin)
    push(stage, source)
    m = push(stage, target, vector=(similarity, (1 - similarity**2) ** 0.5))
    assert ("temporal" in m) == expected
    _check_temporal([source, target], {"temporal": params}, True)
    if expected:
        m["temporal"]["brand_id"] = "other"
        with pytest.raises(ValueError):
            _check_temporal([source, target], {"temporal": params}, True)


def test_capacity(params):
    stage = STAGES.get("temporal-hints")(**(params | {"capacity": 1}))
    push(stage, frame(0, True))
    push(stage, frame(1), brand="B")
    assert "temporal" not in push(stage, frame(2))


def test_bad_mask():
    layout = dict(before_inference=True, columns=[0, 0.2, 0.4, 0.6, 0.8], top=0, bottom=0.5)
    with pytest.raises(ValueError):
        _check_temporal([frame(0, masked_scoreboard=[0, 0, 80, 24])], {"scoreboard": layout}, None)
