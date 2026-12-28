"""摄像头与网络流帧源：用 OpenCV 读实时画面（可选依赖组 infer，ADR 0029）。

实时画面没有“视频里的时间”，时间戳是从开始取帧算起的秒数。摄像头打不开就报错；网络流断了不退出，
等一会儿自动重连：现场的网络断一下很常见，推理不能因此停掉。

停下来要快：等待重连用流水线的停止信号来等，叫停时立刻醒来，不再重连；网络流的打开和读取都有超时，
不会卡在一个连不上的地址上。地址里的账号口令只用来连接，日志、帧的来源说明、错误提示里一律去掉。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from PIL import Image

from pitchside_ads.infer.frames import FRAME_SOURCES, Frame, FrameSourceError, stop_signal

logger = logging.getLogger(__name__)


@FRAME_SOURCES.register(
    "camera", description="USB 摄像头：可以指定分辨率和帧率", requires=("cv2",), extra="infer"
)
def camera_source(
    *, device: int = 0, width: int = 0, height: int = 0, fps: float = 0.0, limit: int = 0
) -> Iterator[Frame]:
    """读摄像头。

    Args:
        device: 摄像头编号，第一个是 0。
        width, height, fps: 想要的分辨率和帧率；0 表示用摄像头的默认值（摄像头不一定都支持）。
        limit: 最多交付几帧；0 表示一直读。

    Raises:
        FrameSourceError: 摄像头打不开。
    """
    import cv2

    def open_capture() -> Any:
        capture = cv2.VideoCapture(device)
        for prop, value in (
            (cv2.CAP_PROP_FRAME_WIDTH, width),
            (cv2.CAP_PROP_FRAME_HEIGHT, height),
            (cv2.CAP_PROP_FPS, fps),
        ):
            if value:
                capture.set(prop, value)
        return capture

    capture = open_capture()
    if not capture.isOpened():
        raise FrameSourceError(
            f"打不开摄像头 {device}", hint="确认摄像头已连接、没有被别的程序占用；编号从 0 开始"
        )
    yield from _read_live(lambda: capture, f"camera:{device}", limit=limit, reconnect_s=None)


@FRAME_SOURCES.register(
    "rtsp", description="网络流（RTSP 等）：断线后等待并自动重连", requires=("cv2",), extra="infer"
)
def rtsp_source(
    *,
    url: str,
    reconnect_s: float = 3.0,
    max_retries: int = 0,
    limit: int = 0,
    open_timeout_s: float = 5.0,
    read_timeout_s: float = 5.0,
) -> Iterator[Frame]:
    """读网络流。

    Args:
        url: 网络流地址，例如 rtsp://192.168.1.20/stream1；可以带账号口令，日志里会去掉。
        reconnect_s: 断线后等几秒再重连。
        max_retries: 连续重连几次都失败就放弃；0 表示一直重连。
        limit: 最多交付几帧；0 表示一直读。
        open_timeout_s: 打开网络流最多等几秒。
        read_timeout_s: 读一帧最多等几秒，超过就当作断线。

    Raises:
        FrameSourceError: 连续重连失败超过 max_retries 次。
    """
    import cv2

    yield from _read_live(
        lambda: _open_stream(cv2, url, open_timeout_s, read_timeout_s),
        mask_url(url),
        limit=limit,
        reconnect_s=reconnect_s,
        max_retries=max_retries,
    )


def mask_url(url: str) -> str:
    """去掉地址里的账号口令：rtsp://admin:123456@10.0.0.5/live → rtsp://***@10.0.0.5/live。"""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc="***@" + parts.netloc.rsplit("@", 1)[1]))


def _open_stream(cv2: Any, url: str, open_timeout_s: float, read_timeout_s: float) -> Any:
    """打开网络流，带打开和读取的超时；OpenCV 太旧、不支持这两个参数时退回不带超时的打开方式。"""
    names = ("CAP_FFMPEG", "CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC")
    if not all(hasattr(cv2, n) for n in names):
        return cv2.VideoCapture(url)
    timeouts = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        int(open_timeout_s * 1000),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        int(read_timeout_s * 1000),
    ]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, timeouts)


def _read_live(
    open_capture: Callable[[], Any],
    label: str,
    *,
    limit: int,
    reconnect_s: float | None,
    max_retries: int = 0,
) -> Iterator[Frame]:
    """逐帧读实时画面。reconnect_s 为 None 时读不到就结束；否则等一会儿重新打开，直到超过 max_retries。

    叫停之后不再读、不再重连；正在等待重连时立刻醒来。
    """
    import cv2

    stop = stop_signal()
    start, index, failures = time.monotonic(), 0, 0
    capture = open_capture()
    try:
        while (not limit or index < limit) and not stop.is_set():
            ok, bgr = capture.read() if capture.isOpened() else (False, None)
            if not ok:
                if reconnect_s is None:
                    break
                failures += 1
                if max_retries and failures > max_retries:
                    raise FrameSourceError(
                        f"{label} 断开了，重连 {max_retries} 次都没有成功", hint="检查网络和摄像机"
                    )
                logger.warning("%s 断开了，%s 秒后重连（第 %d 次）", label, reconnect_s, failures)
                capture.release()
                if stop.wait(reconnect_s):  # 等待期间被叫停：不再重连
                    break
                capture = open_capture()
                continue
            failures = 0
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            yield Frame(rgb, index, round(time.monotonic() - start, 3), label, None)
            index += 1
    finally:
        capture.release()
