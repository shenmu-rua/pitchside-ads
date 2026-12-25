"""后台线程。界面线程只负责显示：任何耗时的事（探测相机、加载模型、推理）都放到这里。

跨线程的规矩：后台线程里不碰控件，只发信号；信号连到界面线程里的对象上，Qt 自动排队到界面线程执行。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QThread, Signal

from odplatform.common.errors import OdpError

logger = logging.getLogger(__name__)


class Task(QThread):
    """在后台执行一个函数：成功发 done(结果)，失败发 failed(说明, 提示)。"""

    done = Signal(object)
    failed = Signal(str, str)

    def __init__(self, fn: Callable[..., Any], *args: Any, parent=None) -> None:
        super().__init__(parent)
        self._fn, self._args = fn, args

    def run(self) -> None:
        try:
            self.done.emit(self._fn(*self._args))
        except OdpError as exc:
            self.failed.emit(exc.message, exc.hint)
        except Exception as exc:  # 意外的错误：完整堆栈写进日志，界面上只给一句话
            logger.exception("后台任务出错")
            self.failed.emit(f"{type(exc).__name__}: {exc}", "完整的出错信息在日志里")
