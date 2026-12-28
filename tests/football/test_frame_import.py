"""本地 MJPEG 合成比赛片段。无网络、无真实视频、无 GPU。"""

from __future__ import annotations

from threading import Event

import pytest

from pitchside_ads.common.errors import ConfigError
from pitchside_ads.common.fileio import read_json, read_jsonl
from pitchside_ads.common.fingerprint import hash_file
from pitchside_ads.football.registry import STAGES


def importer(**params):
    given = STAGES.check_params("frame-import", params, where="test")
    return STAGES.get("frame-import")(**given)


def _video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("未安装 MJPEG 编码器")
    try:
        for color in (50, 120, 190, 50):
            image = np.full((64, 96, 3), color, np.uint8)
            image[20:40, 10:60] = 230
            for _ in range(4):
                writer.write(image)
    finally:
        writer.release()
    return path


@pytest.mark.parametrize(
    "params",
    [{"sample_fps": 0}, {"min_brightness": 255}, {"max_candidates": 0}, {"max_hamming": -1}],
)
def test_invalid_import_options(params):
    with pytest.raises(ConfigError):
        importer(**params)


def test_video_builds_unlabeled_candidate_set(workspace):
    path = _video(workspace)
    report = importer()(path, "boards", "cup-a")
    assert report["candidates"] == 16 and report["kept"] == 3
    assert report["reasons"] == {"near": 13}
    assert report["before"] == {"pairs": 15, "similar": 12, "ratio": 0.8}
    assert report["after"] == {"pairs": 2, "similar": 0, "ratio": 0.0}
    assert report["folder"] == "data/raw/boards/cup-a"
    assert len(list((workspace / report["folder"]).iterdir())) == 3
    root = workspace / "runs" / report["run"]
    rows = read_jsonl(root / "frames.jsonl")
    assert [r["frame_index"] for r in rows if "sample" in r] == [0, 4, 8]
    assert read_json(root / "run.json")["status"] == "succeeded"
    assert read_json(root / "import.json")["source_sha256"] == hash_file(path)
    for row in rows:
        if "sample" in row:
            assert hash_file(workspace / "data" / "raw" / "boards" / row["sample"]) == row["sha256"]
        else:
            assert row["near"].startswith("cup-a/")
    with pytest.raises(ConfigError, match="覆盖"):
        importer()(path, "boards", "cup-a")


def test_duration_limits_and_no_invalid_ratio(workspace):
    report = importer(max_duration_ms=500)(_video(workspace), "boards", "cup-b")
    assert report["media"]["duration_limited"] and report["kept"] == 1
    assert report["after"]["ratio"] is None


def test_failed_cancelled_or_empty_import_does_not_publish(workspace):
    path = _video(workspace)
    event = Event()
    event.set()
    for worker, stop in [
        (importer(max_candidates=1), None),
        (importer(min_sharpness=1e9), None),
        (importer(), event),
    ]:
        with pytest.raises(ConfigError):
            worker(path, "boards", "cup-c", stop=stop)
        assert not list((workspace / "data" / "raw" / "boards").iterdir())


@pytest.mark.parametrize("name", ["valid", "test", "train", "images", "labels"])
def test_reserved_match_rejected_before_decoding(workspace, name):
    path = workspace / "empty.avi"
    path.write_bytes(b"invalid")
    with pytest.raises(ConfigError, match="独立开发"):
        importer()(path, "boards", name)


def test_nested_reserved_input_is_refused_before_decoding(workspace):
    path = workspace / "train" / "test" / "clip.avi"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"invalid")
    with pytest.raises(ConfigError, match="独立开发"):
        importer()(path, "boards", "cup-d")
