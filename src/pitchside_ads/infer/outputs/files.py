"""写文件的输出：每帧一行的 JSON 结果、保存画好的图片。只依赖 Pillow（ADR 0029）。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from pitchside_ads.common.fileio import append_jsonl
from pitchside_ads.infer.frames import Frame
from pitchside_ads.infer.output import OUTPUTS
from pitchside_ads.models.prediction import Detection

DETECTIONS = "detections.jsonl"
FRAMES_DIR = "frames"


@OUTPUTS.register(
    "json", description="每帧一行写进 detections.jsonl：帧号、时间、来源、预测", rendered=False
)
class JsonOutput:
    """JSON 结果：给程序读的，边推理边写，中途停了也不丢已经写下的。"""

    def __init__(self, folder: Path) -> None:
        self.path = folder / DETECTIONS

    def write(
        self, frame: Frame, detections: list[Detection], rendered: Image.Image | None
    ) -> None:
        record = {"frame": frame.index, "t": frame.timestamp, "source": frame.source}
        append_jsonl(self.path, {**record, "detections": [d.to_dict() for d in detections]})

    def close(self) -> None:
        """每一行都已经写下，没有要收尾的。"""


@OUTPUTS.register("images", description="把画好的图存进 frames/", rendered=True)
class ImagesOutput:
    """保存画好的图片。

    Args:
        folder: 这次运行的目录（平台传入）。
        every: 每隔几帧存一张（1 表示每帧都存）。
        quality: JPEG 质量。
    """

    def __init__(self, folder: Path, *, every: int = 1, quality: int = 90) -> None:
        self.folder, self.every, self.quality = folder / FRAMES_DIR, every, quality
        self.folder.mkdir(parents=True, exist_ok=True)

    def write(
        self, frame: Frame, detections: list[Detection], rendered: Image.Image | None
    ) -> None:
        if frame.index % self.every or rendered is None:
            return
        name = Path(frame.source).stem if frame.path else "frame"  # 来自文件时沿用文件名，方便对照
        rendered.save(self.folder / f"{frame.index:06d}-{name}.jpg", quality=self.quality)

    def close(self) -> None:
        """图片都已经存下，没有要收尾的。"""
