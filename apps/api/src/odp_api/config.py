"""Web 后端的启动参数与上限（D9-web 第 4、10 节）。

上限写在这里一处：接口、批量任务、前端的提示文字都从这里取，不在别处另写一份数字。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MB = 1024 * 1024
DEFAULT_HOST = "127.0.0.1"  # NG-03：没有登录，默认只让本机访问；内网访问由部署者明确改成 0.0.0.0
DEFAULT_PORT = 8000
MAX_IMAGE_BYTES = 10 * MB  # 单张图片（FR-W4）
MAX_BATCH_IMAGES = 500  # 一个批量任务最多几张（FR-W5）
MAX_PIXELS = 40_000_000  # 4000 万像素：10 MB 的 PNG 也可能解压成几个 GB，先看尺寸再解码
MAX_QUEUED_BATCHES = 16  # 排队等待的批量任务上限：队列必须有上限（AGENTS.md 第 28 条的同一个道理）
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}  # Pillow 认出的格式 → 保存时的扩展名
DEFAULT_ALARM_CLASS = "head"  # 告警类别：检测结果里有它就算违规


@dataclass(frozen=True)
class ApiConfig:
    """启动参数。

    Attributes:
        host: 监听地址；默认只监听本机。
        port: 端口。
        alarm_class: 告警类别；None 表示沿用数据库里保存的（第一次启动时是 head）。
        web_dir: 前端构建结果（apps/web/dist）；给出时由后端一并提供页面，只开一个进程。
        max_batch_bytes: 一次批量上传的请求体上限（字节）。
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    alarm_class: str | None = None
    web_dir: Path | None = None
    max_batch_bytes: int = 1024 * MB
    max_football_bytes: int = 8 * 1024 * MB
