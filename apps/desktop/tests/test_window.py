"""主窗口：没有图形界面也能打开；日志面板收得到任何线程里写的日志。"""

import logging
import threading

from odp_desktop.main_window import MainWindow
from odp_desktop.widgets.chrome import APP_NAME
from odp_desktop.widgets.log_panel import QtLogHandler


def test_window_opens_offscreen(qapp, workspace):
    """无边框主窗口能创建、显示、截图；标题是桌面端的名字。"""
    window = MainWindow()
    window.show()
    qapp.processEvents()
    assert window.windowTitle() == APP_NAME
    assert not window.grab().isNull()
    window.close()


def test_log_panel_shows_records_from_other_threads(qapp, workspace):
    """后台线程里写的日志：处理器发信号，排队到界面线程再显示；第三方库的一般信息不显示。"""
    handler = QtLogHandler()
    window = MainWindow(handler)
    root = logging.getLogger()
    root.addHandler(handler)
    logging.getLogger("odplatform").setLevel(logging.DEBUG)
    try:
        worker = threading.Thread(
            target=lambda: logging.getLogger("odplatform.infer.sources.live").warning(
                "断开了，重连"
            )
        )
        worker.start()
        worker.join()
        logging.getLogger("urllib3").warning("第三方警告")
        qapp.processEvents()
        text = window.log_panel.text()
        assert "断开了，重连" in text and "[live]" in text and "第三方警告" in text
    finally:
        root.removeHandler(handler)
        window.close()
