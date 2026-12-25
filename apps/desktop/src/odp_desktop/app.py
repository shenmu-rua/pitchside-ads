"""启动桌面端：日志 → 主题 → 主窗口。"""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from odplatform.common.logs import setup_logging


def main(argv: list[str] | None = None) -> int:
    """odp-desktop 命令的入口。"""
    setup_logging(0)  # 和命令行一样：过程信息写标准错误
    logging.getLogger("odp_desktop").setLevel(logging.DEBUG)

    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("odp-desktop")
    app.setApplicationDisplayName("ODPlatform 现场检测")

    from odp_desktop.main_window import MainWindow
    from odp_desktop.theme import apply_theme
    from odp_desktop.widgets.log_panel import QtLogHandler

    apply_theme(app)
    from odp_desktop.workspace import ensure_workspace

    if ensure_workspace() is None:  # 使用者取消了选择工作区
        return 1
    handler = QtLogHandler()
    logging.getLogger().addHandler(handler)
    window = MainWindow(handler)
    window.show()
    logging.getLogger("odp_desktop").info("桌面端已启动")
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
