"""日志面板：接在根日志记录器上，核心库和桌面端的日志都显示在这里。

任何线程里写的日志都会显示：处理器只发 Qt 信号，信号排队到界面线程再写控件（后台线程直接改控件会崩）。
"""

from __future__ import annotations

import html
import logging
from datetime import datetime

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QPlainTextEdit, QPushButton, QWidget

from odp_desktop.theme import PALETTE, mono_font
from odp_desktop.widgets.common import Panel

LOG_MAX_LINES = 2000
OWN_LOGGERS = ("odplatform", "odp_desktop")  # 第三方库只显示警告及以上
LEVELS = {
    "DEBUG": ("调试", PALETTE["faint"]),
    "INFO": ("信息", PALETTE["accent"]),
    "WARNING": ("警告", PALETTE["warn"]),
    "ERROR": ("错误", PALETTE["danger"]),
    "CRITICAL": ("严重", PALETTE["danger"]),
}


class _Bridge(QObject):
    record = Signal(str, str, str, str)  # 时间、级别、来源、内容


class QtLogHandler(logging.Handler):
    """把日志变成 Qt 信号。"""

    def __init__(self, level: int = logging.INFO) -> None:
        super().__init__(level)
        self.bridge = _Bridge()

    def filter(self, record: logging.LogRecord) -> bool:
        own = record.name.split(".")[0] in OWN_LOGGERS
        return super().filter(record) and (own or record.levelno >= logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            time = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
            self.bridge.record.emit(
                time, record.levelname, record.name.rsplit(".", 1)[-1], record.getMessage()
            )
        except Exception:  # 日志出错不能影响程序本身
            self.handleError(record)


class LogPanel(Panel):
    """运行日志：最多保留 2000 行，长时间运行不涨内存。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("运行日志", parent)
        self.body.setContentsMargins(12, 8, 8, 8)
        self.body.setSpacing(6)
        clear = QPushButton("清空")
        clear.setProperty("role", "flat")
        self.header.addWidget(clear)
        self.view = QPlainTextEdit()
        self.view.setObjectName("LogView")
        self.view.setReadOnly(True)
        self.view.setFont(mono_font(12))
        self.view.setMaximumBlockCount(LOG_MAX_LINES)
        self.view.setPlaceholderText("暂无日志")
        clear.clicked.connect(self.view.clear)
        self.body.addWidget(self.view, 1)

    def attach(self, handler: QtLogHandler) -> None:
        handler.bridge.record.connect(self.append)

    def append(self, time: str, level: str, source: str, message: str) -> None:
        name, level_color = LEVELS.get(level, (level, PALETTE["muted"]))
        line = (
            f'<span style="color:{PALETTE["faint"]}">{time}</span>&nbsp;&nbsp;'
            f'<span style="color:{level_color}">{name}</span>&nbsp;&nbsp;'
            f'<span style="color:{PALETTE["muted"]}">[{html.escape(source)}]</span>&nbsp;'
            f'<span style="color:{PALETTE["text"]}; white-space:pre-wrap">{html.escape(message).replace(chr(10), "<br>")}</span>'
        )
        bar = self.view.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self.view.appendHtml(line)
        if at_bottom:  # 使用者往上翻看旧日志时，不强行跳到底部
            bar.setValue(bar.maximum())

    def text(self) -> str:
        return self.view.toPlainText()
