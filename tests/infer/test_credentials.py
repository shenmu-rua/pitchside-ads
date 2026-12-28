"""网络流地址里的账号口令只用来连接：日志、帧的来源说明里都看不到。"""

from pitchside_ads.infer.frames import open_source
from pitchside_ads.infer.sources.live import mask_url


def test_credentials_never_reach_logs_or_frames(fake_cv2, caplog):
    """断线告警、帧的来源说明里没有口令，连接时用的仍是完整地址。"""
    fake_cv2["fail_after"] = 2
    url = "rtsp://admin:S3cret@10.0.0.5/live"
    frames = list(open_source("rtsp", {"url": url, "reconnect_s": 0.01, "limit": 4}))
    assert fake_cv2["opens"][0] == url
    assert "S3cret" not in caplog.text and "admin" not in caplog.text
    assert {f.source for f in frames} == {"rtsp://***@10.0.0.5/live"}
    assert mask_url("rtsp://10.0.0.5/live") == "rtsp://10.0.0.5/live"
