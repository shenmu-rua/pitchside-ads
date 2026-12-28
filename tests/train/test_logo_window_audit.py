"""不加载训练框架，只核验合成的附图子窗归档。"""

from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.fileio import write_json

CHECK = run_path(str(Path(__file__).resolve().parents[2] / "scripts/verify_training.py"))[
    "_check_window"
]


def _sample():
    return dict(
        seed=42,
        guard_px=2,
        probability=0.5,
        seen=48,
        eligible=36,
        applied=18,
        left=8,
        right=10,
        input_boxes=96,
        excluded_boxes=18,
        kept_boxes=78,
        train_boxes=8,
        single_donors=0,
        min_guard_px=2.1,
        min_zoom=1.5,
        max_zoom=2.2,
        applied_per_eligible=0.5,
        applied_per_donor=0.375,
    )


def _check(folder, *, enabled=True, sha="a" * 64, first_boxes=110, last_boxes=80):
    config = {"trainer": {"params": {"logo_window": enabled}}}
    inputs = {"logo_window_sha256": sha} if sha is not None else {}
    args = {"seed": 42, "mosaic": 1.0, "epochs": 14, "close_mosaic": 10}
    strip = {
        "stages": 2,
        "phases": [{"stacked": 16, "boxes": first_boxes}, {"stacked": 0, "boxes": last_boxes}],
    }
    return CHECK(folder, config, inputs, args, strip)


def test_no_historical_window_and_correct_evidence(tmp_path):
    assert _check(tmp_path, enabled=False, sha=None) is None
    write_json(tmp_path / "framework" / "logo_window.json", _sample())
    data = _check(tmp_path)
    assert data["source_sha256"] == "a" * 64 and data["seen"] == 48
    for bad in (
        {"enabled": False, "sha": None},
        {"sha": None},
        {"sha": "z" * 64},
        {"first_boxes": 111},
        {"last_boxes": 79},
    ):
        with pytest.raises(ValueError, match="附图子窗"):
            _check(tmp_path, **bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"seed": 43},
        {"guard_px": 1},
        {"min_guard_px": 1.9},
        {"max_zoom": 3.1},
        {"min_zoom": 1.0},
        {"probability": 1.0},
        {"seen": 49},
        {"applied": 0},
        {"left": True},
        {"right": 11},
        {"single_donors": 1},
        {"input_boxes": 98},
        {"excluded_boxes": 19},
        {"train_boxes": 9},
        {"eligible": float("nan")},
        {"applied_per_donor": 0.5},
        {"applied_per_eligible": 0.375},
    ],
)
def test_reject_invalid_window_record(tmp_path, bad):
    write_json(tmp_path / "framework" / "logo_window.json", {**_sample(), **bad})
    with pytest.raises(ValueError, match="附图子窗"):
        _check(tmp_path)
