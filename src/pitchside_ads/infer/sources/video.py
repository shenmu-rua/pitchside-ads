"""视频帧源：用 OpenCV 读视频文件（可选依赖组 infer，ADR 0029）。

框架的 predict(source=视频) 只能从头读起；这里可以从任意时间开始（start_s），可以每隔几帧取一帧（stride）。
OpenCV 读出来的是 BGR 顺序的数组，交付之前换成 RGB 的 Pillow 图像：帧对象和来源无关。
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from PIL import Image

from pitchside_ads.infer.frames import FRAME_SOURCES, Frame, FrameSourceError, resolve


@FRAME_SOURCES.register(
    "video",
    description="视频文件：可以从任意时间开始、隔几帧取一帧",
    requires=("cv2",),
    extra="infer",
)
def video_source(
    *, path: str, start_s: float = 0.0, stride: int = 1, limit: int = 0, pace: bool = False
) -> Iterator[Frame]:
    """逐帧读视频。

    Args:
        path: 视频文件。
        start_s: 从第几秒开始。
        stride: 每隔几帧取一帧（1 表示每一帧都要）。
        limit: 最多交付几帧；0 表示读到结尾。
        pace: 按视频本来的速度交付（每秒 fps 帧），模拟一个摄像头；默认读得越快越好。

    Raises:
        FrameSourceError: 文件不存在或打不开。
    """
    import cv2

    file = resolve(path)
    capture = cv2.VideoCapture(str(file))
    if not file.is_file() or not capture.isOpened():
        raise FrameSourceError(
            f"打不开视频 {path}", hint="确认文件存在、格式是 OpenCV 能读的（mp4、avi 等）"
        )
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    if start_s:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)  # 直接跳到这个时间，不用从头读
    index, began = 0, time.monotonic()
    try:
        while not limit or index < limit:
            position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))  # 下一帧是视频里的第几帧
            ok, bgr = capture.read()
            if not ok:
                break
            if position % stride:
                continue
            if pace:  # 还没到这一帧该出现的时间：等一等，像摄像头一样
                time.sleep(max(0.0, (position - start_s * fps) / fps - (time.monotonic() - began)))
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            yield Frame(rgb, index, round(position / fps, 3), path, None)
            index += 1
    finally:
        capture.release()
