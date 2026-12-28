"""帧与帧源表 FRAME_SOURCES（ADR 0029）。

推理的输入五花八门：一张图片、一个文件夹、一段视频、一个摄像头、一路网络流。在“输入”这个边界上定义一个约定：
不管来源是什么，都交付同一种“帧”对象，推理流程只认帧，不关心它从哪来。每种来源一个文件，登记进帧源表，
各自处理自己的参数和边界情况（视频从哪里开始、摄像头的分辨率、网络流断了怎么重连）。

这个模式叫“端口与适配器”（Ports and Adapters）：帧是端口，每种来源是一个适配器。D2 的格式读取器、
D5 的训练器、D6 的预测器，用的都是同一个思路。

帧源是一个函数，参数写在 * 之后，调用后返回一个逐帧产出 Frame 的生成器：用多少读多少，不会把整段视频读进内存。
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from pitchside_ads.common.errors import PitchsideError
from pitchside_ads.common.paths import get_workspace
from pitchside_ads.common.registry import Registry, import_all

FRAME_SOURCES = Registry("帧源")
STOP_SIGNAL: ContextVar[threading.Event | None] = ContextVar("pitchside_infer_stop", default=None)


def stop_signal() -> threading.Event:
    """当前这次推理的停止信号。

    帧源里所有的等待（断线后等待重连、等下一帧）都用它来等：叫停时立刻醒来，而不是睡满再说。
    流水线在启动各个线程之前设置它；不在流水线里（比如单独遍历一个帧源）时，返回一个永远不会被设置的信号。
    """
    return STOP_SIGNAL.get() or threading.Event()


class FrameSourceError(PitchsideError):
    """帧源打不开：文件不存在、文件夹里没有图片、摄像头打不开……"""


@dataclass(frozen=True)
class Frame:
    """一帧。

    Attributes:
        image: 图像，RGB，已经按 EXIF 转成显示方向。
        index: 第几帧（从 0 开始）。
        timestamp: 秒。视频里是这一帧在视频中的时间；摄像头、网络流是从开始取帧算起的时间；图片、文件夹为 0。
        source: 来源说明，例如 "data/videos/site03.mp4"、"rtsp://192.168.1.20/stream1"。
        path: 来自文件时是文件路径（有的预测器会用到），否则为 None。
    """

    image: Image.Image
    index: int
    timestamp: float
    source: str
    path: Path | None = None


def resolve(path: str) -> Path:
    """配置里写的路径：绝对路径原样使用，相对路径相对工作区的根目录。"""
    p = Path(path).expanduser()
    return p if p.is_absolute() else get_workspace() / p


def open_source(name: str, params: dict[str, Any]) -> Iterator[Frame]:
    """按名字打开一个帧源：先确认依赖装了、参数对，再开始读。

    Raises:
        NotRegisteredError: 没有这个帧源。
        FrameSourceError: 需要的库没装。
        ConfigError: 参数不对。
    """
    entry = FRAME_SOURCES.entry(name)
    missing = FRAME_SOURCES.missing(name)
    if missing:
        extra = entry.meta.get("extra", "")
        raise FrameSourceError(
            f"帧源 {name} 需要 {'、'.join(missing)}，当前环境没有安装",
            hint=f"执行 uv sync --extra {extra}" if extra else f"安装 {'、'.join(missing)}",
        )
    checked = FRAME_SOURCES.check_params(name, params, where=f"帧源 {name} 的参数")
    return FRAME_SOURCES.get(name)(**checked)


import_all("pitchside_ads.infer.sources", into=FRAME_SOURCES)  # 隔离导入：一个帧源坏了，其余照常
