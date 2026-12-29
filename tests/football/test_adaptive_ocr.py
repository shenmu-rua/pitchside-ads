"""Synthetic footage and deterministic text readers. No weight downloads."""

from copy import deepcopy
from pathlib import Path

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.football.analysis import load_ocr
from pitchside_ads.football.export_verify import _check_ocr
from pitchside_ads.football.plugins import adaptive_ocr
from pitchside_ads.football.registry import STAGES

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


@pytest.fixture
def params():
    return load_ocr("configs/football/adaptive-ocr.json")


@pytest.mark.parametrize(
    "bad",
    [
        {"sha256": "bad"},
        {"max_ms": 0},
        {"max_candidates": True},
        {"offsets": []},
        {"offsets": [2, 2]},
        {"offsets": [-1]},
        {"min_visual": float("nan")},
        {"min_repeat": 0.91},
    ],
)
def test_config(params, bad):
    with pytest.raises(ConfigError):
        STAGES.get("adaptive-ocr")(**(params | bad))


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 48))
    if not writer.isOpened():
        pytest.skip("No MJPG encoder")
    image = np.random.default_rng(1).integers(0, 255, (48, 96, 3), dtype=np.uint8)
    for _ in range(15):
        writer.write(image)
    writer.release()
    return path


def run(params, video, monkeypatch, reader, *, brand="example", change=None, mask=False):
    logo = dict(
        id="id",
        quad=[10, 8, 62, 8, 62, 32, 10, 32],
        match=dict(withheld="low_score", score=0.5, margin=0.02, best_id=None, brand_id=None),
    )
    logo["match"].update(change or {})
    frame = dict(frame_index=7, source_ms=280, logos=[logo])
    if mask:
        frame["masked_scoreboard"] = [0, 0, 40, 20]
    monkeypatch.setattr(adaptive_ocr, "_Reader", lambda *_: reader)
    stats = STAGES.get("adaptive-ocr")(**params)(
        [frame], {"id": brand}, video=video, weights=Path("unused"), check=lambda: None
    )
    summary = dict(ocr=params, ocr_stats=stats)
    _check_ocr([frame], summary, True)
    assert logo["match"]["brand_id"] is None and logo["match"]["best_id"] is None
    return frame, summary


def test_direct(params, video, monkeypatch):
    f, s = run(params, video, monkeypatch, lambda _: ("AMC+", 0.88), brand="amc-plus")
    assert s["ocr_stats"]["hints"] == 1 and s["ocr_stats"]["additional"] == 0
    assert f["logos"][0]["match"]["ocr"]["word"] == "amcplus"


def test_adaptive_and_verifier(params, video, monkeypatch):
    results = iter([("", 0), ("", 0), ("examp1e", 0.72), ("examp1e", 0.71)])
    f, s = run(params, video, monkeypatch, lambda _: next(results))
    assert s["ocr_stats"]["additional"] == 2
    votes = f["logos"][0]["match"]["ocr"]["evidence"]
    assert [v["frame_index"] for v in votes] == [5, 9]
    for change in ({"frame_index": 5}, {"source_ms": 1200}, {"score": 0.4}, {"correlation": 0.1}):
        original = deepcopy(votes[1])
        votes[1].update(change)
        with pytest.raises(ValueError):
            _check_ocr([f], s, True)
        votes[1] = original
    votes.pop()
    with pytest.raises(ValueError):
        _check_ocr([f], s, True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"change": {"temporal": {"brand_id": "example"}}},
        {"change": {"withheld": "color_conflict"}},
        {"change": {"score": 0.1}},
        {"change": {"margin": 0}},
        {"brand": "abc"},
        {"mask": True},
    ],
)
def test_exclusions(params, video, monkeypatch, kwargs):
    _, s = run(params, video, monkeypatch, lambda _: pytest.fail("excluded"), **kwargs)
    assert not s["ocr_stats"]["hints"]


def test_mismatch(params, video, monkeypatch):
    _, s = run(params, video, monkeypatch, lambda _: ("outside", 0.99))
    assert s["ocr_stats"]["additional"] > 0 and not s["ocr_stats"]["hints"]


def test_digest_before_model_load(video):
    pytest.importorskip("onnxruntime")
    with pytest.raises(ConfigError, match="摘要"):
        adaptive_ocr._Reader(video, "0" * 64)


def test_independent_read_ignores_nearest_and_ambiguous_text(video, params, monkeypatch):
    monkeypatch.setattr(adaptive_ocr, "_Reader", lambda *_: lambda crop: ("AMC+", 0.9))
    stage = STAGES.get("adaptive-ocr")(**params)
    logo = dict(id="one", quad=[10, 8, 62, 8, 62, 32, 10, 32], match={"best_id": "incorrect"})
    frame = dict(frame_index=7, source_ms=280, height=48, width=96, logos=[logo, dict(match=None)])

    def read(names):
        return stage.exact_text([frame], video=video, weights=Path("unused"), brand_ids=names)

    result = read(["amc-plus"])
    assert result["tested"] == 1 and result["hints"][0]["brand_id"] == "amc-plus"
    assert logo["match"] == {"best_id": "incorrect"}
    assert read(["amc-plus", "amcplus"])["hints"] == []
    frame["source_ms"] = 99
    with pytest.raises(ConfigError, match="时间"):
        read(["amc-plus"])


def test_never_add_files_inside_bundle(tmp_path):
    from pitchside_ads.football.ocr_audit import audit_text

    with pytest.raises(ConfigError, match="目录之外"):
        audit_text(
            bundle=tmp_path,
            manifest_sha256="a" * 64,
            target=tmp_path / "new",
            weights=tmp_path,
            gallery=tmp_path,
            video=tmp_path,
        )
    assert not (tmp_path / "new").exists()
