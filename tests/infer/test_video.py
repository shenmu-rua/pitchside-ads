"""视频帧源：从任意时间开始、隔几帧取一帧；交付 RGB 的帧，时间戳是视频里的时间。OpenCV 用假的。"""

import importlib.util

import pytest

from pitchside_ads.infer.frames import FrameSourceError, open_source


def test_video_starts_anywhere_and_skips_frames(workspace, fake_cv2):
    """每秒 10 帧的视频：从第 1 秒开始、每 2 帧取一帧、最多 3 帧 → 视频里的第 10、12、14 帧。"""
    (workspace / "v.mp4").write_bytes(b"video")
    frames = list(open_source("video", {"path": "v.mp4", "start_s": 1.0, "stride": 2, "limit": 3}))
    assert [f.index for f in frames] == [0, 1, 2]
    assert [f.timestamp for f in frames] == [1.0, 1.2, 1.4]
    assert frames[0].image.mode == "RGB" and frames[0].image.getpixel((0, 0)) == (10, 10, 10)
    assert frames[0].path is None and frames[0].source == "v.mp4"


def test_video_reads_to_the_end(workspace, fake_cv2):
    """不限制帧数：读到视频结尾为止。"""
    (workspace / "v.mp4").write_bytes(b"video")
    assert len(list(open_source("video", {"path": "v.mp4"}))) == 30


def test_pace_follows_the_video_speed(workspace, fake_cv2):
    """pace：按视频本来的速度交付。每秒 10 帧，读 4 帧至少要 0.3 秒，像一个摄像头。"""
    import time

    (workspace / "v.mp4").write_bytes(b"video")
    started = time.monotonic()
    frames = list(open_source("video", {"path": "v.mp4", "limit": 4, "pace": True}))
    assert len(frames) == 4 and time.monotonic() - started >= 0.29


def test_missing_video_is_reported(workspace, fake_cv2):
    """文件不存在：说清楚。"""
    with pytest.raises(FrameSourceError, match="打不开视频"):
        next(open_source("video", {"path": "nothing.mp4"}))


@pytest.mark.skipif(importlib.util.find_spec("cv2") is not None, reason="这台电脑装了 OpenCV")
def test_video_without_opencv_explains_how_to_install(workspace):
    """没装 OpenCV：提示安装可选依赖组 infer。"""
    with pytest.raises(FrameSourceError) as info:
        open_source("video", {"path": "v.mp4"})
    assert "uv sync --extra infer" in info.value.hint
