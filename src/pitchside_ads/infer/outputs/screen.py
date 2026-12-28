"""视频文件与窗口输出：用 OpenCV（可选依赖组 infer，ADR 0029）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from pitchside_ads.infer.frames import Frame
from pitchside_ads.infer.output import OUTPUTS, StopRequested
from pitchside_ads.models.prediction import Detection

VIDEO_FILE = "output.mp4"


def _bgr(image: Image.Image) -> Any:
    """Pillow 的 RGB 图像 → OpenCV 的 BGR 数组。"""
    import cv2
    import numpy as np

    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


@OUTPUTS.register(
    "video",
    description="把画好的帧写成 output.mp4",
    rendered=True,
    requires=("cv2",),
    extra="infer",
)
class VideoOutput:
    """保存视频。尺寸取第一帧的；之后尺寸不同的帧缩放到这个尺寸。

    Args:
        folder: 这次运行的目录（平台传入）。
        fps: 写出的视频每秒几帧。
    """

    def __init__(self, folder: Path, *, fps: float = 25.0) -> None:
        self.path, self.fps = folder / VIDEO_FILE, fps
        self._writer: Any = None
        self._size: tuple[int, int] | None = None

    def write(
        self, frame: Frame, detections: list[Detection], rendered: Image.Image | None
    ) -> None:
        import cv2

        if rendered is None:
            return
        if self._writer is None:
            self._size = rendered.size
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._size
            )
        image = rendered if rendered.size == self._size else rendered.resize(self._size)
        self._writer.write(_bgr(image))

    def close(self) -> None:
        """把视频文件写完整：不调用 release，文件尾部缺信息，播放器打不开。"""
        if self._writer is not None:
            self._writer.release()


@OUTPUTS.register(
    "window",
    description="在窗口里实时显示；按 Esc 停止",
    rendered=True,
    requires=("cv2",),
    extra="infer",
)
class WindowOutput:
    """窗口显示（需要图形界面）。

    Args:
        folder: 这次运行的目录（平台传入，这里用不到）。
        title: 窗口标题。
    """

    def __init__(self, folder: Path, *, title: str = "Pitchside Ads") -> None:
        self.title = title

    def write(
        self, frame: Frame, detections: list[Detection], rendered: Image.Image | None
    ) -> None:
        import cv2

        if rendered is None:
            return
        cv2.imshow(self.title, _bgr(rendered))
        if cv2.waitKey(1) & 0xFF == 27:  # Esc
            raise StopRequested("在窗口里按了 Esc")

    def close(self) -> None:
        import cv2

        cv2.destroyWindow(self.title)
