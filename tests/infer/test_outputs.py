"""输出：JSON 每帧一行；图片存进 frames/；视频写完要 release；窗口里按 Esc 要求停下。OpenCV 用假的。"""

import pytest
from PIL import Image

from pitchside_ads.common.fileio import read_jsonl
from pitchside_ads.infer.frames import Frame
from pitchside_ads.infer.output import OUTPUTS, StopRequested, open_output
from pitchside_ads.models.prediction import Detection

DET = [Detection("helmet", 0.9, 1, 2, 11, 12)]


def frame(i, path=None):
    return Frame(
        Image.new("RGB", (64, 48), "gray"), i, i / 10, "v.mp4" if path is None else path.name, path
    )


def test_json_writes_one_line_per_frame(tmp_path):
    """JSON：每帧一行，帧号、时间、来源、预测；不需要画好的图。"""
    out = open_output("json", {}, tmp_path)
    for i in range(3):
        out.write(frame(i), DET if i else [], None)
    out.close()
    rows = read_jsonl(tmp_path / "detections.jsonl")
    assert [r["frame"] for r in rows] == [0, 1, 2] and rows[1]["detections"][0]["cls"] == "helmet"
    assert OUTPUTS.entry("json").meta["rendered"] is False


def test_images_are_saved_every_n_frames(tmp_path):
    """图片：每隔几帧存一张；来自文件的帧沿用文件名。"""
    out = open_output("images", {"every": 2}, tmp_path)
    for i in range(4):
        out.write(frame(i, tmp_path / f"cam_{i}.jpg"), DET, Image.new("RGB", (64, 48)))
    assert sorted(p.name for p in (tmp_path / "frames").iterdir()) == [
        "000000-cam_0.jpg",
        "000002-cam_2.jpg",
    ]


def test_video_is_released_on_close(tmp_path, fake_cv2):
    """视频：尺寸取第一帧的，每帧写一次；close 时 release，文件才完整。"""
    out = open_output("video", {"fps": 10}, tmp_path)
    for i in range(3):
        out.write(frame(i), DET, Image.new("RGB", (64, 48)))
    out.close()
    writer = fake_cv2["writer"]
    assert (
        writer["path"].endswith("output.mp4") and writer["size"] == (64, 48) and writer["fps"] == 10
    )
    assert writer["frames"] == [(48, 64, 3)] * 3 and writer["released"]


def test_window_stops_on_escape(tmp_path, fake_cv2):
    """窗口：显示每一帧；按了 Esc 就要求停下。"""
    fake_cv2["keys"] = [-1, 27]
    out = open_output("window", {}, tmp_path)
    out.write(frame(0), DET, Image.new("RGB", (64, 48)))
    with pytest.raises(StopRequested):
        out.write(frame(1), DET, Image.new("RGB", (64, 48)))
    out.close()
    assert len(fake_cv2["shown"]) == 2 and fake_cv2["destroyed"] == ["Pitchside Ads"]
