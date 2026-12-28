"""显卡与 TensorRT 的运行环境（ADR 0027）。

TensorRT 引擎是针对某一块显卡、某个版本的 TensorRT 编译出来的，换一块显卡（或者升级了 TensorRT）就不能用。
所以编译时记下环境，加载时再看一眼当前的环境：不一样就明确提示重新编译，而不是报一串看不懂的错误。
torch 和 tensorrt 都在函数内部导入：没有显卡的电脑上，导入这个模块不需要它们。
"""

from __future__ import annotations

from pitchside_ads.common.errors import PitchsideError


class GpuUnavailableError(PitchsideError):
    """需要 NVIDIA 显卡，但当前用不了：没有显卡，或者装的 PyTorch 不支持显卡。"""


def gpu_environment() -> dict[str, str]:
    """当前的显卡型号、TensorRT 版本、CUDA 版本。

    Raises:
        GpuUnavailableError: 没有可用的 NVIDIA 显卡；或者有显卡，但装的是 CPU 版 PyTorch。
    """
    import tensorrt
    import torch

    if torch.version.cuda is None:  # Windows 上 PyPI 的 PyTorch 是 CPU 版：有显卡也用不上，要说清楚
        raise GpuUnavailableError(
            f"装的是 CPU 版 PyTorch（{torch.__version__}），用不了显卡",
            hint="有 NVIDIA 显卡时，按 pytorch.org 给的命令换成 CUDA 版；没有显卡时用 onnx 格式",
        )
    if not torch.cuda.is_available():
        raise GpuUnavailableError(
            "TensorRT 需要 NVIDIA 显卡，当前没有可用的显卡", hint="没有显卡时用 onnx 格式"
        )
    return {
        "gpu": torch.cuda.get_device_name(0),
        "tensorrt": tensorrt.__version__,
        "cuda": str(torch.version.cuda),
    }


def mismatch(recorded: dict[str, str], current: dict[str, str]) -> list[str]:
    """编译时的环境和当前环境不一致的地方（只看显卡型号和 TensorRT 版本）。"""
    return [
        f"{k}：编译时是 {recorded.get(k)}，当前是 {current.get(k)}"
        for k in ("gpu", "tensorrt")
        if recorded.get(k) != current.get(k)
    ]
