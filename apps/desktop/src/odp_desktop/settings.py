"""桌面端的设置：记住上次的模型、后端、输入源和告警参数（FR-D12）。

保存在工作区的 var/desktop/settings.json：应用私有运行数据，受保护，不进 git（D9-4）。
文件损坏时用默认值并提示，不崩溃。只有“上次用的工作区”放在系统的 QSettings 里：工作区还没找到时，
没法读工作区里的文件。
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from odplatform.common.errors import OdpError
from odplatform.common.fileio import read_json, write_json
from odplatform.common.paths import area_dir

logger = logging.getLogger(__name__)
SETTINGS_FILE = "desktop/settings.json"


@dataclass
class DesktopSettings:
    """界面上的全部选择。"""

    model: str = ""  # 模型引用
    backend: str = ""  # 预测器的名字；空表示用模型说明里的
    source: str = "camera"  # camera、video、rtsp、folder
    camera: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video: str = ""
    pace: bool = True  # 视频按原速播放，像一个摄像头
    rtsp: str = ""
    folder: str = ""
    alert_class: str = "board"
    alert_frames: int = 3
    cooldown_s: float = 10.0
    save_results: bool = False
    save_alarm_shots: bool = True


def settings_path() -> Path:
    """设置文件的位置：<工作区>/var/desktop/settings.json。"""
    return area_dir("var") / SETTINGS_FILE


def load_settings() -> tuple[DesktopSettings, str | None]:
    """读设置。返回（设置，问题说明）：文件不存在时没有问题；损坏或类型不对时用默认值，并说明原因。"""
    path = settings_path()
    if not path.is_file():
        return DesktopSettings(), None
    try:
        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError("内容不是一组字段")
        known = {f.name: f for f in fields(DesktopSettings)}
        values = {}
        for key, value in data.items():
            if key in known:  # 不认识的字段忽略：可能是新版本写的
                default = known[key].default
                values[key] = type(default)(value)
        return DesktopSettings(**values), None
    except (OdpError, ValueError, TypeError) as exc:
        message = exc.message if isinstance(exc, OdpError) else str(exc)
        logger.warning("设置文件 %s 读不了（%s），改用默认设置", path, message)
        return DesktopSettings(), f"设置文件读不了，已改用默认设置：{message}"


def save_settings(settings: DesktopSettings) -> None:
    """保存设置（原子写入：写到一半断电也不会留下半个文件）。"""
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, asdict(settings))
