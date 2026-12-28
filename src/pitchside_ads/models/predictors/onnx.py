"""onnx 预测器：用 onnxruntime 运行导出的 ONNX 模型（ADR 0028）。

只需要 onnxruntime（和它带的 numpy），不需要 PyTorch 和 Ultralytics：前处理、后处理都是平台自己的
（pitchside_ads.models.yolo_io）。这就是导出的意义：现场的电脑不用装几个 GB 的训练环境。架构测试守着这一点。
加载前核对两件事：文件的 md5 和导出记录一致（文件没被换过）；文件里记的类别表和模型说明一致（顺序也一样）。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.models.catalog import ModelEntry, find_export, verify_export_file
from pitchside_ads.models.prediction import Detection
from pitchside_ads.models.predictor import PREDICTORS
from pitchside_ads.models.yolo_io import decode, letterbox


class ExportCheckError(PitchsideError):
    """导出文件和导出记录、模型说明对不上。"""


@PREDICTORS.register(
    "onnx",
    description="用 onnxruntime 运行导出的 ONNX 模型：不需要 PyTorch",
    requires=("onnxruntime",),
    extra="onnx",
)
class OnnxPredictor:
    """ONNX 预测器。

    Args:
        model: 模型（平台传入）。
        conf: 置信度阈值。
        iou: NMS 的 IoU 阈值。
        imgsz: 要求的输入尺寸；0 表示用导出时的尺寸。和导出时不同（又不是动态尺寸）就报错。
        max_det: 每张图最多几个框。
        file: 用哪个导出文件（例如 exports/yolo11n-320.onnx）；空表示最近导出的那个。
        device: cpu 或 cuda（需要 onnxruntime-gpu）。
    """

    def __init__(
        self,
        model: ModelEntry,
        *,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 0,
        max_det: int = 300,
        file: str = "",
        device: str = "cpu",
    ) -> None:
        record = find_export(model, "onnx", file or None)
        problems = verify_export_file(model, record)
        if problems:
            raise ExportCheckError(
                problems[0],
                hint=f"重新导出：pitchside model export {model.card.display_name} --format onnx",
            )
        exported = record["params"]["imgsz"]
        if imgsz and imgsz != exported and not record["params"].get("dynamic"):
            raise ExportCheckError(
                f"导出的 ONNX 输入尺寸是 {exported}，这次要求 {imgsz}",
                hint=f"改用 --imgsz {exported}，或者按 {imgsz} 重新导出",
            )
        self.path = model.dir / record["file"]
        self.size = imgsz or exported
        self.classes = list(model.card.classes)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self._session: Any = None

    def predict(self, images: list[Path | Image.Image]) -> list[list[Detection]]:
        """逐张预测：前处理 → 运行计算图 → 后处理。"""
        session = self._load()
        name = session.get_inputs()[0].name
        found = []
        for image in images:
            array, letter = letterbox(image, self.size)
            output = session.run(None, {name: array})[0][0]
            found.append(
                decode(
                    output, self.classes, letter, conf=self.conf, iou=self.iou, max_det=self.max_det
                )
            )
        return found

    def _load(self) -> Any:
        """第一次用到时才创建会话，并核对文件里记的类别表。"""
        if self._session is None:
            import onnxruntime

            session = onnxruntime.InferenceSession(str(self.path), providers=self.providers)
            names = session.get_modelmeta().custom_metadata_map.get("names")
            if (
                names is not None
            ):  # Ultralytics 导出时把类别表写进元数据，形如 "{0: 'helmet', 1: 'head'}"
                table = ast.literal_eval(names)
                if [table[i] for i in sorted(table)] != self.classes:
                    raise ExportCheckError(
                        f"ONNX 文件里的类别表是 {table}，模型说明里是 {self.classes}",
                        hint="导出文件可能来自别的模型",
                    )
            self._session = session
        return self._session
