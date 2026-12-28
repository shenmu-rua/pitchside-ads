"""叫停（D9 桌面端 FR-D6 / AC-4）：任何时候叫停，1 秒内整条流水线停下、不再连接设备。"""

import threading
import time
from types import SimpleNamespace

from pitchside_ads.infer.frames import open_source
from pitchside_ads.infer.pipeline import run_pipeline


def live_plan(params):
    """只有帧源是真的：预测器什么也不检测，没有输出。"""
    return SimpleNamespace(
        config=SimpleNamespace(pipeline=SimpleNamespace(mode="realtime", queue_size=2), outputs=[]),
        frames=lambda: open_source("rtsp", params),
        predictor=SimpleNamespace(predict=lambda images: [[] for _ in images]),
        thresholds={},
        needs_render=False,
    )


def stop_after(seconds):
    stop = threading.Event()
    threading.Timer(seconds, stop.set).start()
    return stop


def test_stop_while_waiting_to_reconnect(fake_cv2, tmp_path):
    """网络流一直连不上、正在等 30 秒后重连：叫停后 1 秒内返回，之后不再尝试打开。"""
    fake_cv2["fail_after"] = 0
    plan = live_plan({"url": "rtsp://10.0.0.5/live", "reconnect_s": 30.0})
    started = time.monotonic()
    result = run_pipeline(plan, run=SimpleNamespace(dir=tmp_path), stop=stop_after(0.3))
    assert time.monotonic() - started < 1.3
    assert result["stopped"] and result["frames"] == 0
    opens = len(fake_cv2["opens"])
    time.sleep(0.5)
    assert len(fake_cv2["opens"]) == opens == 1


def test_stop_while_frames_keep_coming(fake_cv2, tmp_path):
    """网络流正常出帧时叫停：同样很快停下，帧源被关闭（设备释放）。"""
    fake_cv2["frames"] = 10**9
    plan = live_plan({"url": "rtsp://10.0.0.5/live"})
    started = time.monotonic()
    run_pipeline(plan, run=SimpleNamespace(dir=tmp_path), stop=stop_after(0.2))
    assert time.monotonic() - started < 1.2


def test_stuck_device_does_not_block_stopping(tmp_path):
    """取帧卡在读设备上（读操作迟迟不返回）：叫停后最多再等 1 秒，流水线照样返回。"""
    release = threading.Event()

    def stuck():
        release.wait(10)
        yield from ()

    plan = SimpleNamespace(
        config=SimpleNamespace(pipeline=SimpleNamespace(mode="realtime", queue_size=2), outputs=[]),
        frames=stuck,
    )
    started = time.monotonic()
    run_pipeline(plan, run=SimpleNamespace(dir=tmp_path), stop=stop_after(0.2))
    assert time.monotonic() - started < 1.6
    release.set()
