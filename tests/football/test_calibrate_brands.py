"""开发阈值必须拒绝得分相同的候选，不得混入另一场或测试集。"""

from pathlib import Path
from runpy import run_path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import write_json
from pitchside_ads.common.fingerprint import hash_file

SCRIPT = run_path(str(Path(__file__).resolve().parents[2] / "scripts/calibrate_football_brands.py"))


def row(truth, best, score, margin, match="a"):
    return dict(truth=truth, best=best, score=score, margin=margin, match=match)


def test_cross_match_rejection():
    rows = [
        row("a", "a", 0.8, 0.2),
        row(None, "b", 0.9, 0.1),
        row("a", "b", 0.7, 0.3),
        row("a", "a", 0.65, 0.13, "b"),
        row(None, "a", 0.61, 0.16, "b"),
    ]
    result = SCRIPT["diagnose"](rows)
    assert result["gate"] == (0.8, 0.2)
    assert result["fitted"] == dict(
        known=3, outside=2, correct=1, wrong_known=0, false_accept=0, rejected=4
    )
    a, b = result["folds"]
    assert a["gate"] == (0.65, 0.13) and a["wrong_known"] == 1
    assert b["gate"] == (0.8, 0.2) and b["rejected"] == 2


def test_tie_and_missing_support():
    tied = row("a", "a", 0.9, 0)
    assert SCRIPT["measure"]([tied], (0.9, 0))["correct"] == 0
    outside = row(None, "a", 0.9, 0.3)
    for rows in [
        [],
        [outside],
        [tied, outside],
        [row("a", "a", 0.9, 0.3)],
        [row("a", "a", 0.9, 0.3), outside],
    ]:
        assert SCRIPT["fit"](rows) is None


def test_split_and_mapping_pin(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    write_json(source, dict(frames=[dict(id="val/a"), dict(id="test/b")]))
    frames = SCRIPT["validation_frames"]
    monkeypatch.setitem(frames.__globals__, "SOURCE_SHA", hash_file(source))
    assert frames(source, {"val/a": "val", "test/b": "test"}) == [{"id": "val/a"}]
    with pytest.raises(ConfigError, match="划分"):
        frames(source, {"val/a": "test", "test/b": "val"})
    write_json(source, {})
    with pytest.raises(ConfigError, match="摘要"):
        frames(source, {})
