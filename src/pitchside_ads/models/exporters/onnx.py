"""onnx 导出器：用 Ultralytics 把模型导出成 ONNX（ADR 0027）。

ONNX 是一种通用的模型交换格式：导出之后，只装 onnxruntime 就能运行，不需要 PyTorch 和 Ultralytics。
Ultralytics 会把导出结果写在权重文件旁边，所以先把权重复制到临时目录，在副本上导出：
训练运行里原来的 framework/weights/ 一个字节都不变。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.exporter import EXPORTERS, Exported


@EXPORTERS.register(
    "onnx",
    description="用 Ultralytics 导出 ONNX：通用的模型交换格式，只装 onnxruntime 就能运行",
    accepts=("ultralytics",),
    requires=("ultralytics", "onnx", "onnxslim"),
    extra="export",
    predictor="onnx",  # 导出的文件用哪个预测器运行
)
class OnnxExporter:
    """ONNX 导出器。

    Args:
        model: 模型（平台传入）。
        imgsz: 输入尺寸；0 表示用模型训练时的尺寸。
        opset: ONNX 算子集版本：越新支持的算子越多，越旧能运行它的环境越多。
        dynamic: 输入尺寸可变（批大小、宽高）；固定尺寸通常更快。
        simplify: 用 onnxslim 精简计算图。
    """

    def __init__(
        self,
        model: ModelEntry,
        *,
        imgsz: int = 0,
        opset: int = 17,
        dynamic: bool = False,
        simplify: bool = True,
    ) -> None:
        self.model = model
        self.params = {
            "imgsz": imgsz or model.card.imgsz,
            "opset": opset,
            "dynamic": dynamic,
            "simplify": simplify,
        }

    def export(self, out: Path) -> Exported:
        """在 out 里导出，文件名形如 yolo11n-320.onnx。"""
        import onnx
        import ultralytics
        from ultralytics import YOLO

        weights = out / "weights.pt"
        shutil.copy2(self.model.weights, weights)  # 在副本上导出，原来的权重不动
        produced = Path(YOLO(str(weights)).export(format="onnx", verbose=False, **self.params))
        suffix = "-dynamic" if self.params["dynamic"] else ""
        final = out / f"{self.model.card.arch}-{self.params['imgsz']}{suffix}.onnx"
        produced.replace(final)
        return Exported(
            final,
            dict(self.params),
            {"ultralytics": ultralytics.__version__, "onnx": onnx.__version__},
        )
