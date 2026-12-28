"""tensorrt 预测器：用 Ultralytics 运行编译好的 TensorRT 引擎（ADR 0027，选做：需要 NVIDIA 显卡）。

它和 ultralytics 预测器只差在权重文件：用 exports/ 里的引擎。加载之前多核对一件事：编译时的显卡型号、
TensorRT 版本和当前是否一致。不一致就明确提示重新编译。
"""

from __future__ import annotations

from typing import Any

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.models.catalog import ModelEntry, find_export, verify_export_file
from pitchside_ads.models.gpu import gpu_environment, mismatch
from pitchside_ads.models.predictor import PREDICTORS
from pitchside_ads.models.predictors.onnx import ExportCheckError
from pitchside_ads.models.predictors.yolo import UltralyticsPredictor


class EngineMismatchError(PitchsideError):
    """引擎是在别的显卡或别的 TensorRT 版本上编译的。"""


@PREDICTORS.register(
    "tensorrt",
    description="用 Ultralytics 运行 TensorRT 引擎：需要 NVIDIA 显卡；换了显卡或 TensorRT 版本要重新编译",
    requires=("ultralytics", "tensorrt"),
    extra="tensorrt",
)
class TensorRTPredictor(UltralyticsPredictor):
    """TensorRT 预测器。

    Args:
        model: 模型（平台传入）。
        conf: 置信度阈值。
        iou: NMS 的 IoU 阈值。
        imgsz: 要求的输入尺寸；0 表示用编译时的尺寸。引擎的尺寸是固定的，不同就报错。
        max_det: 每张图最多几个框。
        batch: 每批几张图。
        file: 用哪个引擎文件；空表示最近编译的那个。
    """

    def __init__(
        self,
        model: ModelEntry,
        *,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 0,
        max_det: int = 300,
        batch: int = 1,
        file: str = "",
    ) -> None:
        record = find_export(model, "tensorrt", file or None)
        problems = verify_export_file(model, record)
        hint = f"重新编译：pitchside model export {model.card.display_name} --format tensorrt"
        if problems:
            raise ExportCheckError(problems[0], hint=hint)
        compiled = record["params"]["imgsz"]
        if imgsz and imgsz != compiled:
            raise ExportCheckError(
                f"引擎的输入尺寸是 {compiled}，这次要求 {imgsz}",
                hint=f"改用 --imgsz {compiled}，或者{hint}",
            )
        super().__init__(
            model,
            conf=conf,
            iou=iou,
            imgsz=compiled,
            max_det=max_det,
            device="0",
            batch=batch,
            rect=False,
        )
        self.weights = model.dir / record["file"]
        self.record, self.hint = record, hint

    def _load(self) -> Any:
        """加载引擎之前，先核对编译时的环境和当前环境。"""
        if self._yolo is None:
            problems = mismatch(self.record.get("device", {}), gpu_environment())
            if problems:
                raise EngineMismatchError(
                    "这个引擎不能在当前环境运行：" + "；".join(problems), hint=self.hint
                )
        return super()._load()
