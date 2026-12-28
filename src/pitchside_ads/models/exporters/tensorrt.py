"""tensorrt 导出器：用 Ultralytics 编译 TensorRT 引擎（ADR 0027，选做：需要 NVIDIA 显卡）。

TensorRT 把模型编译成针对这块显卡优化过的“引擎”。半精度（FP16）通常能快一倍以上，精度几乎不变。
引擎和显卡型号、TensorRT 版本绑定，所以导出记录里写下编译时的环境（models/gpu.py）。

TensorRT 11 起，半精度要先用 NVIDIA ModelOpt 把 ONNX 转成 FP16，再交给 TensorRT。CUDA 版 PyTorch 和 ModelOpt 都不在
可选依赖组 tensorrt 里：装哪个版本取决于这台电脑的显卡驱动，没法写进所有人共用的锁文件（ADR 0027）。
"""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

from pitchside_ads.models.catalog import ModelEntry
from pitchside_ads.models.exporter import EXPORTERS, Exported, ExportError
from pitchside_ads.models.gpu import gpu_environment

# TensorRT 11 起，半精度要用的包。nvidia-modelopt[onnx] 会多装几百 MB 用不到的，所以只列需要的
FP16_PACKAGES = (
    "nvidia-modelopt huggingface_hub onnx-graphsurgeon onnxscript onnxconverter-common"
    " polygraphy lief cppimport"
)


@EXPORTERS.register(
    "tensorrt",
    description="用 Ultralytics 编译 TensorRT 引擎：需要 NVIDIA 显卡，只能在同型号显卡、同版本 TensorRT 上运行",
    accepts=("ultralytics",),
    requires=("ultralytics", "tensorrt"),
    extra="tensorrt",
    predictor="tensorrt",
)
class TensorRTExporter:
    """TensorRT 导出器。

    Args:
        model: 模型（平台传入）。
        imgsz: 输入尺寸；0 表示用模型训练时的尺寸。
        half: 半精度（FP16）。
        workspace: 编译时最多使用的显存（GB）。
    """

    def __init__(
        self, model: ModelEntry, *, imgsz: int = 0, half: bool = True, workspace: float = 4.0
    ) -> None:
        self.model = model
        self.params = {"imgsz": imgsz or model.card.imgsz, "half": half, "workspace": workspace}

    def export(self, out: Path) -> Exported:
        """先确认显卡能用、工具齐全，再在权重的副本上编译，文件名形如 yolo11n-320-fp16.engine。"""
        import ultralytics
        from ultralytics import YOLO

        device = gpu_environment()  # 没有显卡时在这里就停下
        if self.params["half"]:
            _check_fp16_tools(device["tensorrt"])
        weights = out / "weights.pt"
        shutil.copy2(self.model.weights, weights)
        produced = Path(
            YOLO(str(weights)).export(format="engine", device=0, verbose=False, **self.params)
        )
        precision = "fp16" if self.params["half"] else "fp32"
        final = out / f"{self.model.card.arch}-{self.params['imgsz']}-{precision}.engine"
        produced.replace(final)
        tools = {"ultralytics": ultralytics.__version__, "tensorrt": device["tensorrt"]}
        return Exported(final, dict(self.params), tools, device)


def _check_fp16_tools(version: str) -> None:
    """半精度要用的 ModelOpt 能不能用。不能用就在编译之前停下，不让使用者看到一屏堆栈。

    直接试着导入，不逐个核对包名：ModelOpt 需要哪些包，以它自己为准。

    Raises:
        ExportError: TensorRT 11 及以上，ModelOpt 没有装，或者缺少它要用的包。
    """
    if int(version.split(".")[0]) < 11:
        return
    try:
        importlib.import_module("modelopt.onnx.autocast")
    except ImportError as exc:
        reason = str(exc).splitlines()[0]
        raise ExportError(
            f"TensorRT {version} 编译半精度引擎要用 ModelOpt，它现在用不了：{reason}",
            hint=f"执行 uv pip install {FP16_PACKAGES}；之后的命令写成 uv run --no-sync，否则会被锁文件还原",
        ) from exc
