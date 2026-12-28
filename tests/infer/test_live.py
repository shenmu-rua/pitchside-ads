"""摄像头与网络流：摄像头可以指定分辨率；网络流断线后等一会儿自动重连。OpenCV 用假的。"""

import pytest

from pitchside_ads.infer.frames import FrameSourceError, open_source


def test_camera_applies_resolution_and_reads(fake_cv2):
    """摄像头：把想要的分辨率、帧率告诉它；时间戳是从开始取帧算起的秒数。"""
    frames = list(open_source("camera", {"device": 1, "width": 1280, "height": 720, "limit": 3}))
    assert fake_cv2["opens"] == [1] and fake_cv2["set"][3] == 1280 and fake_cv2["set"][4] == 720
    assert [f.index for f in frames] == [0, 1, 2] and frames[0].source == "camera:1"
    assert all(f.timestamp >= 0 for f in frames)


def test_rtsp_reconnects_after_a_drop(fake_cv2, caplog):
    """网络流读到第 5 帧断了：告警，等一会儿重新打开，接着交付，帧序号连续。"""
    fake_cv2["fail_after"] = 5
    url = "rtsp://192.168.1.20/stream1"
    frames = list(open_source("rtsp", {"url": url, "reconnect_s": 0.01, "limit": 8}))
    assert [f.index for f in frames] == list(range(8))
    assert fake_cv2["opens"] == [url, url] and "断开了" in caplog.text


def test_rtsp_gives_up_after_max_retries(fake_cv2):
    """一直连不上：重连超过上限就放弃，并说清楚。"""
    fake_cv2["fail_after"] = 0
    with pytest.raises(FrameSourceError, match="重连 2 次都没有成功"):
        list(open_source("rtsp", {"url": "rtsp://x/1", "reconnect_s": 0.0, "max_retries": 2}))
