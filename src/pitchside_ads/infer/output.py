"""输出表 OUTPUTS 与输出约定（ADR 0029）。

输出和输入一样做成可替换的：窗口显示、保存视频、保存图片、写 JSON 结果，可以同时启用好几个。约定只有两个方法：

    write(frame, detections, rendered)    交给它一帧：原始帧、预测结果、画好的图（不需要画图的输出收到 None）
    close()                               推理结束（包括出错）时调用一次：把文件写完整、关掉窗口

输出器是类，用 @OUTPUTS.register 登记；__init__ 的第一个参数是这次运行的目录（平台传入），其余参数写在 * 之后。
需要画好的图的输出器声明 rendered=True：一个都没有时，推理流程连画都不用画。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.registry import Registry, import_all
from pitchside_ads.infer.frames import Frame
from pitchside_ads.models.prediction import Detection

OUTPUTS = Registry("输出")


class OutputError(PitchsideError):
    """输出用不了：依赖没装、文件写不了……"""


# 不叫 …Error：它不是错误，是使用者要求停下
class StopRequested(Exception):
    """使用者要求停下（比如在窗口里按了 Esc）。推理流程据此干净地结束。"""


class Output(Protocol):
    """输出约定。"""

    def write(
        self, frame: Frame, detections: list[Detection], rendered: Image.Image | None
    ) -> None:
        """处理一帧。"""
        ...

    def close(self) -> None:
        """推理结束时调用一次。"""
        ...


def open_output(name: str, params: dict[str, Any], folder: Path) -> Output:
    """按名字准备一个输出：先确认依赖装了、参数对。

    Raises:
        NotRegisteredError: 没有这个输出。
        OutputError: 需要的库没装。
        ConfigError: 参数不对。
    """
    entry = OUTPUTS.entry(name)
    missing = OUTPUTS.missing(name)
    if missing:
        extra = entry.meta.get("extra", "")
        raise OutputError(
            f"输出 {name} 需要 {'、'.join(missing)}，当前环境没有安装",
            hint=f"执行 uv sync --extra {extra}" if extra else f"安装 {'、'.join(missing)}",
        )
    checked = OUTPUTS.check_params(name, params, where=f"输出 {name} 的参数")
    return OUTPUTS.get(name)(folder, **checked)


import_all("pitchside_ads.infer.outputs", into=OUTPUTS)  # 隔离导入：一个输出坏了，其余照常
