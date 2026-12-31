"""Exercise the private loopback contract without launching a desktop process."""

import hashlib
import json
import runpy
import struct
from pathlib import Path

import pytest


@pytest.fixture
def service(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    factory = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/review_match.py"))[
        "review_app"
    ]

    def open_client(video=None, digest=None):
        data = {
            "frames": [[0, [[0, [[2, 2], [12, 2], [12, 9], [2, 9]], False]]], [80, []]],
            "video_sha256": digest,
        }
        (tmp_path / "index.json").write_text(json.dumps(data))
        return TestClient(factory(tmp_path, "local", video))

    return open_client


AUTH = {"Authorization": "Bearer local"}


def test_audit_is_bound_to_hit_and_survives_relaunch(service, tmp_path):
    base = "/api/v1/review/"
    with service() as client:
        assert client.get(base + "index.json").status_code == 403
        assert client.post(base + "decision/0/0/1").status_code == 403
        for invalid in ("1/0/1", "0/-1/1", "0/0/3"):
            assert client.post(base + "decision/" + invalid, headers=AUTH).status_code == 400
        assert client.get(base + "play/0", headers=AUTH).status_code == 400
        for action in (1, 2, 0):
            assert client.post(base + f"decision/0/0/{action}", headers=AUTH).is_success
            assert client.get(base + "index.json", headers=AUTH).json()["actions"] == {
                "0-0": action
            }
    with service() as client:
        assert client.get(base + "index.json", headers=AUTH).json()["actions"] == {"0-0": 0}
    rows = list(map(json.loads, next(tmp_path.glob("review-*.jsonl")).read_text().splitlines()))
    assert [(r["before"], r["after"]) for r in rows] == [(0, 1), (1, 2), (2, 0)]


def test_playback_seek_uses_video_pts_and_validates_source(service, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG unavailable")
    for n in range(3):
        writer.write(np.full((48, 64, 3), n * 80, np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="digest mismatch"):
        service(video, "bad")
    with service(video, hashlib.sha256(video.read_bytes()).hexdigest()) as client:
        body = client.get("/api/v1/review/play/40", headers=AUTH).content
        stride = 960 * 540 * 4 + 8
        assert [struct.unpack_from("<Q", body, i * stride)[0] for i in range(3)] == [
            40,
            80,
            2**64 - 1,
        ]
        assert len(body) == stride * 2 + 8


def _review_functions():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/review_match.py"))


def _fixture_data(series, period=1000):
    frames = []
    samples = []
    for i, entries in enumerate(series):
        frames.append([i * period, [[brand, None, False] for brand, *_ in entries]])
        samples.append([weights for _, *weights in entries])
    index = dict(frames=frames, video_sha256="v", brands=[{"name": "A"}, {"name": "B"}])
    quality = dict(
        duration_ms=period * len(series),
        cuts_ms=[],
        frame_ms=40,
        nominal_ms=period,
        samples=samples,
    )
    return index, quality


def test_original_project_value_example_and_no_double_count():
    summary = _review_functions()["value_summary"]
    first = (0, 0.01, 1, 0.4)
    second = (0, 0.01, 1, 0.8)
    index, quality = _fixture_data([[first, first]] * 20 + [[second, first]] * 10)
    report = summary(index, quality, {}, "3000")
    a = report["rows"][0]
    assert (a["duration_ms"], a["intervals"], a["equivalent_ms"], a["amount"]) == (
        30000,
        1,
        16000,
        "1600.00",
    )
    assert a["confirmed_eq"] == 0 and a["confirmed_amount"] is None
    assert summary(index, quality, {})["rows"][0]["amount"] is None
    assert summary(index, quality, {"0-0": 2})["rows"][0]["duration_ms"] == 30000


def test_overlap_positions_other_ad_and_time_gaps():
    summary = _review_functions()["value_summary"]
    left = (0, 0.01, 0, 1)
    central = (0, 0.01, 1, 0.8)
    rival = (1, 0.01, 1, 1)
    index, quality = _fixture_data(
        [[left]] * 2 + [[left, central, rival, rival]] * 2 + [[central]] * 2
    )
    d = summary(index, quality, {})
    a = d["rows"][0]
    assert d["known_ms"] == 6000
    sample = d["by_sample"]["2-0"]
    assert sample["eligible"] == 2 and sample["winner"] == 1
    assert sample["peers"] == ["B"] and sample["ms"] == 1000
    assert sample["equivalent_ms"] == 640
    assert a["intervals"] == 1 and a["duration_ms"] == 6000
    assert a["equivalent_ms"] == pytest.approx(2000 * 0.5 + 2000 * 0.8 / 1.25 + 2000 * 0.8)
    edits = {"2-2": 2, "2-3": 2, "3-2": 2, "3-3": 2, "2-1": 1, "3-1": 1}
    changed = summary(index, quality, edits)["rows"][0]
    assert changed["equivalent_ms"] == 4200 and changed["confirmed_eq"] == 1600
    quality["cuts_ms"] = [3000]
    assert summary(index, quality, {})["rows"][0]["intervals"] == 2
    index["frames"][-1][0] = 7000
    quality["duration_ms"] = 8000
    assert summary(index, quality, {})["known_ms"] == 6000


def test_private_value_recomputes_after_review(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    index, quality = _fixture_data([[(0, 0.01, 1, 1), (0, 0.01, 0, 1)]])
    raw = json.dumps(index).encode()
    (tmp_path / "index.json").write_bytes(raw)
    quality.update(index_sha256=hashlib.sha256(raw).hexdigest(), quality="visibility-quality-v1")
    (tmp_path / "quality.json").write_text(json.dumps(quality))
    factory = _review_functions()["review_app"]
    with TestClient(factory(tmp_path, "local", None)) as client:
        url = "/api/v1/review/value"
        assert client.get(url).status_code == 403
        assert client.get(url + "?price=-3", headers=AUTH).status_code == 400
        assert client.get(url + "?price=3000", headers=AUTH).json()["rows"][0]["amount"] == "100.00"
        assert client.post("/api/v1/review/decision/0/0/2", headers=AUTH).is_success
        assert client.get(url + "?price=3000", headers=AUTH).json()["rows"][0]["amount"] == "50.00"
    (tmp_path / "index.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        factory(tmp_path, "local", None)


def test_transition_excludes_partial_and_whole_samples():
    summary = _review_functions()["value_summary"]
    index, quality = _fixture_data([[(0, 0.01, 1, 1)]] * 5)
    quality.update(cuts_ms=[1500], excluded_ms=[[1500, 3000]])
    result = summary(index, quality, {})
    assert result["known_ms"] == 3500
    assert result["rows"][0]["intervals"] == 2
    assert result["by_sample"]["1-0"]["ms"] == 500
    assert "2-0" not in result["by_sample"]
    assert result["by_sample"]["3-0"]["ms"] == 1000
    quality["cuts_ms"] = []
    with pytest.raises(ValueError, match="excluded"):
        summary(index, quality, {})


def test_study_scores_and_fit_do_not_tune_on_later_frames():
    pytest.importorskip("cv2")
    study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/study_match_emv.py"))

    def scores(values):
        return "".join(
            f"frame:{i} pts_time:{i}\nlavfi.scd.score={v}\n" for i, v in enumerate(values)
        ).encode()

    values = [0, 1, 8, 8, 0, 0, 9, 0]
    cuts, threshold, count = study["detect"](scores(values), 8000)
    assert (cuts, count) == ([2000, 6000], 8)
    assert study["detect"](scores([*values[:4], 0, 0, 32, 0]), 8000)[1] == threshold
    with pytest.raises(ValueError, match="unordered"):
        study["detect"](scores(values).replace(b"pts_time:2", b"pts_time:1"), 8000)
    rows = [
        dict(split=s, area=a, clarity=a, readable=int(a == 1)) for s in range(2) for a in (0.1, 1)
    ]
    fit = study["fit"](rows)
    rows[-1]["readable"] = 0
    other = study["fit"](rows)
    assert fit["validation"] != other["validation"]
    assert (fit["area"], fit["clarity"]) == (other["area"], other["clarity"])


def test_measurement_requires_aligned_mask_and_source(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    measure = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/measure_match.py"))[
        "measure"
    ]
    video = tmp_path / "proof.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 64))
    if not writer.isOpened():
        pytest.skip("MJPG unavailable")
    pixels = np.random.default_rng(30).integers(0, 255, (64, 128, 3), dtype=np.uint8)
    for _ in range(10):
        writer.write(pixels)
    writer.release()
    hit = [0, [[10, 10], [70, 10], [70, 40], [10, 40]], False]
    data = {
        "frames": [[0, [hit]], [500, [hit]]],
        "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
    }
    (tmp_path / "index.json").write_text(json.dumps(data))
    for time_ms, slot in [(0, "between"), (500, "bands")]:
        folder = tmp_path / slot
        folder.mkdir()
        (folder / "0.json").write_text(json.dumps([time_ms, [[0, 0, 128, 64]]]))
        mask = np.full((64, 128), 255, np.uint8)
        if time_ms:
            mask[:, 40:] = 0
        assert cv2.imwrite(str(folder / "0-0m.png"), mask)
    result = measure(tmp_path, video, tmp_path, 1000)
    assert result["frame_ms"] == 100
    first, other = result["samples"]
    assert first[0][0] == pytest.approx(1800 / 8192)
    assert other[0][0] == pytest.approx(first[0][0] / 2)
    (tmp_path / "between/0.json").write_text("[200,[]]")
    with pytest.raises(ValueError, match="Mask timestamp"):
        measure(tmp_path, video, tmp_path, 1000)
