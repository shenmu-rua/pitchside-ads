"""输入源（FR-D5）：把界面上的选择变成推理配置的 source 段，交给核心库的帧源。

桌面端自己不读任何相机、视频：判断能不能用、探测有哪些相机，也都通过核心库的帧源表。
"""

from __future__ import annotations

import logging
from typing import Any

from odp_desktop.settings import DesktopSettings
from odplatform.common.errors import OdpError
from odplatform.infer.frames import FRAME_SOURCES, open_source

logger = logging.getLogger(__name__)
KINDS = {"camera": "相机", "video": "视频文件", "rtsp": "网络流", "folder": "图片文件夹"}
CAMERA_RANGE = range(5)  # 探测编号 0～4


def source_part(settings: DesktopSettings) -> dict[str, Any]:
    """推理配置里的 source 段。"""
    if settings.source == "camera":
        params = {
            "device": settings.camera,
            "width": settings.width,
            "height": settings.height,
            "fps": settings.fps,
        }
        return {"type": "camera", "params": {k: v for k, v in params.items() if v or k == "device"}}
    if settings.source == "video":
        return {"type": "video", "params": {"path": settings.video, "pace": settings.pace}}
    if settings.source == "rtsp":
        return {"type": "rtsp", "params": {"url": settings.rtsp, "reconnect_s": 3.0}}
    return {"type": "folder", "params": {"path": settings.folder}}


def missing_reason(kind: str) -> str:
    """这种输入源在这台电脑上能不能用；不能用时说明怎么装。"""
    missing = FRAME_SOURCES.missing(kind)
    if not missing:
        return ""
    extra = FRAME_SOURCES.entry(kind).meta.get("extra", "")
    return f"需要安装 {'、'.join(missing)}" + (
        f"：uv sync --all-packages --extra {extra}" if extra else ""
    )


def check_choice(settings: DesktopSettings) -> str:
    """开始之前检查输入源有没有填；没问题时返回空字符串。"""
    if reason := missing_reason(settings.source):
        return reason
    needed = {"video": settings.video, "rtsp": settings.rtsp, "folder": settings.folder}
    if settings.source in needed and not needed[settings.source].strip():
        return f"请先填写{KINDS[settings.source]}"
    return ""


def probe_cameras() -> list[int]:
    """哪些相机编号能打开（试读一帧）。打开相机可能要一两秒，界面上要放到后台线程里调用。"""
    if missing_reason("camera"):
        return []
    found = []
    for device in CAMERA_RANGE:
        try:
            frames = open_source("camera", {"device": device, "limit": 1})
            if next(frames, None) is not None:
                found.append(device)
            frames.close()
        except OdpError:
            continue
    logger.info("找到 %d 个能用的相机：%s", len(found), found or "没有")
    return found
