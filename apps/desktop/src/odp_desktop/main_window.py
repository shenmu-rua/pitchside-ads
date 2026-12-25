"""主窗口：标题栏、左侧设置、中间画面、下方日志、底部状态栏。"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import datetime

from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from odp_desktop.alarms import AlarmTracker
from odp_desktop.session import FrameSink, InferenceWorker
from odp_desktop.settings import DesktopSettings, load_settings, save_settings
from odp_desktop.sources import check_choice, probe_cameras
from odp_desktop.theme import glyph_icon
from odp_desktop.widgets.chrome import APP_NAME, EdgeResizer, TitleBar
from odp_desktop.widgets.common import ImageView, Panel, hint_label, repolish, value_label
from odp_desktop.widgets.log_panel import LogPanel, QtLogHandler
from odp_desktop.widgets.sidebar import SideBar
from odp_desktop.workers import Task
from odplatform.common.paths import get_workspace

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """桌面端的主窗口。"""

    def __init__(self, log_handler: QtLogHandler | None = None) -> None:
        super().__init__()
        flags = Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
        self.setWindowFlags(
            flags | Qt.WindowType.WindowSystemMenuHint | Qt.WindowType.WindowMinMaxButtonsHint
        )
        self.setWindowTitle(APP_NAME)
        self.resize(1366, 820)
        self.setMinimumSize(1100, 680)

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.title_bar = TitleBar(self)
        outer.addWidget(self.title_bar)

        self.sidebar = SideBar()
        self.view = ImageView("未开始", "在左边选好输入源和模型，点“开始”")
        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(8)
        top_layout.addWidget(self.sidebar)
        top_layout.addWidget(self._build_center(), 1)
        top_layout.addWidget(self._build_right())

        self.log_panel = LogPanel()
        self.log_panel.setMinimumHeight(90)
        if log_handler is not None:
            self.log_panel.attach(log_handler)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setHandleWidth(8)
        split.addWidget(top)
        split.addWidget(self.log_panel)
        split.setCollapsible(0, False)
        split.setStretchFactor(0, 1)
        split.setSizes([640, 130])
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(8, 0, 8, 8)
        body_layout.addWidget(split)
        outer.addWidget(body, 1)
        outer.addWidget(self._build_status())

        self.title_bar.toggle_maximize.connect(self.toggle_maximize)
        self.resizer = EdgeResizer(self)
        self._threads: set[Task] = set()
        self.worker: InferenceWorker | None = None
        self.sink: FrameSink | None = None
        self.run_dir: str = ""
        self.frames_shown = 0
        self.error_box: QMessageBox | None = None
        self.names: dict[str, str] = {}
        self._arrivals: deque[float] = deque()

        self.settings, problem = load_settings()
        self.sidebar.apply(self.settings)
        self.sidebar.probe_requested.connect(self.probe_cameras)
        if problem:
            self.notify(problem)
        self.title_bar.subtitle.setText(f"工作区 {get_workspace()}")

    def _build_center(self) -> Panel:
        center = Panel(margins=(12, 10, 12, 12))
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.btn_start = QPushButton(glyph_icon("play", "on_accent"), " 开始")
        self.btn_start.setProperty("role", "primary")
        self.btn_stop = QPushButton(glyph_icon("stop", "danger"), " 停止")
        self.btn_stop.setProperty("role", "danger")
        self.btn_stop.setEnabled(False)
        self.btn_open = QPushButton(glyph_icon("folder"), " 打开运行目录")
        self.btn_open.setEnabled(False)
        self.btn_start.setShortcut(QKeySequence("F5"))
        self.btn_start.setToolTip("开始检测（F5）")
        self.btn_stop.setShortcut(QKeySequence("Shift+F5"))
        self.btn_stop.setToolTip("停止检测（Shift+F5）")
        self.btn_open.setToolTip("在文件管理器里打开这次检测的运行目录")
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_open.clicked.connect(self.open_run_dir)
        for button in (self.btn_start, self.btn_stop, self.btn_open):
            controls.addWidget(button)
        controls.addStretch(1)
        self.run_label = hint_label("", wrap=False)
        controls.addWidget(self.run_label)
        center.body.addLayout(controls)
        self.banner = QLabel("")
        self.banner.setObjectName("AlarmBanner")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.hide()
        center.body.addWidget(self.banner)
        center.body.addWidget(self.view, 1)
        return center

    def _build_right(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(260)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        state = Panel("当前状态")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        self.metrics = {}
        for row, key in enumerate(("帧率", "已显示", "丢帧", "告警类别")):
            grid.addWidget(hint_label(key, wrap=False), row, 0)
            self.metrics[key] = value_label()
            grid.addWidget(self.metrics[key], row, 1)
        grid.setColumnStretch(1, 1)
        state.body.addLayout(grid)
        alarms = Panel("告警记录")
        clear = QPushButton("清空")
        clear.setProperty("role", "flat")
        alarms.header.addWidget(clear)
        self.alarm_list = QListWidget()
        clear.clicked.connect(self.alarm_list.clear)
        alarms.body.addWidget(self.alarm_list, 1)
        layout.addWidget(state)
        layout.addWidget(alarms, 1)
        return box

    def _build_status(self) -> QStatusBar:
        bar = QStatusBar()
        bar.setObjectName("StatusStrip")
        bar.setSizeGripEnabled(False)
        self.st_state = QLabel("● 未开始")
        self.st_state.setObjectName("RunState")
        self.st_state.setProperty("state", "idle")
        self.st_msg = QLabel("")
        bar.addWidget(self.st_state)
        bar.addWidget(self.st_msg, 1)
        return bar

    def set_state(self, state: str, text: str) -> None:
        """状态栏左边的运行状态：idle、loading、running、error。"""
        self.st_state.setText(text)
        self.st_state.setProperty("state", state)
        repolish(self.st_state)

    def notify(self, text: str) -> None:
        """状态栏中间的提示。"""
        self.st_msg.setText(text)

    # ---------------------------------------------------------------- 设置与后台任务
    def current_settings(self) -> DesktopSettings:
        """界面上的当前选择。"""
        self.settings = self.sidebar.collect(self.settings)
        return self.settings

    def remember(self) -> None:
        """保存当前的选择（var/desktop/settings.json）。"""
        save_settings(self.current_settings())

    def run_task(self, fn, *args, done=None, failed=None) -> Task:
        """后台执行 fn(*args)；done、failed 在界面线程里调用。"""
        task = Task(fn, *args, parent=self)
        if done:
            task.done.connect(done)
        if failed:
            task.failed.connect(failed)
        task.finished.connect(lambda: self._threads.discard(task))
        self._threads.add(task)
        task.start()
        return task

    def probe_cameras(self) -> None:
        """找相机：每个编号试读一帧，可能要几秒，放在后台。"""
        self.sidebar.btn_probe.setEnabled(False)
        self.notify("正在找相机……")

        def done(devices: list[int]) -> None:
            self.sidebar.set_cameras(devices)
            self.sidebar.btn_probe.setEnabled(True)
            self.notify(f"找到 {len(devices)} 个相机" if devices else "没有找到能打开的相机")

        def failed(message: str, hint: str) -> None:
            self.sidebar.btn_probe.setEnabled(True)
            self.notify(f"找相机失败：{message}")

        self.run_task(probe_cameras, done=done, failed=failed)

    # ---------------------------------------------------------------- 开始与停止
    def is_running(self) -> bool:
        return self.worker is not None

    def start(self) -> None:
        """检查选择 → 保存设置 → 在后台准备推理并启动流水线。"""
        if self.is_running():
            return
        settings = self.current_settings()
        option = self.sidebar.current_option()
        problem = check_choice(settings)
        if option is None:
            problem = "工作区里还没有能用的模型"
        elif not option.selectable:
            problem = option.reason
        elif not settings.backend:
            problem = "这个模型在这台电脑上没有能用的后端"
        if problem:
            self.show_error("还不能开始", problem)
            return
        save_settings(settings)
        tracker = AlarmTracker(settings.alert_class, settings.alert_frames, settings.cooldown_s)
        self.sink = FrameSink(tracker, settings.save_alarm_shots)
        self.sink.frame_ready.connect(self.on_frame)
        self.sink.alarm.connect(self.on_alarm)
        self.worker = InferenceWorker(settings, self.sink, parent=self)
        self.worker.watcher.reconnecting.connect(self.on_reconnecting)
        self.worker.started_run.connect(self.on_started)
        self.worker.finished_run.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self._on_worker_exit)
        self.frames_shown = 0
        self._arrivals.clear()
        self.alert_class = settings.alert_class
        for label in self.metrics.values():
            label.setText("—")
        self.sidebar.set_running(True)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.set_state("loading", "● 正在加载模型")
        self.view.set_placeholder("正在加载模型……", "第一次加载可能要几秒")
        self.view.set_image(None)
        self.worker.start()

    def stop(self) -> None:
        """要求停下；真正停下时会收到 finished_run。"""
        if self.worker is not None:
            self.worker.request_stop()
            self.btn_stop.setEnabled(False)
            self.set_state("loading", "● 正在停止")

    def on_started(self, ref: str, info: dict) -> None:
        self.run_dir = info["dir"]
        self.btn_open.setEnabled(True)
        thresholds = "，".join(f"{k} {v:g}" for k, v in info["thresholds"].items())
        self.names = info.get("names", {})
        self.set_state("running", "● 正在检测")
        self.run_label.setText(f"{ref}　后端 {info['backend']}")
        self.notify(f"模型 {info['model']}；阈值 {thresholds}")
        logger.info("开始检测：%s（后端 %s）", ref, info["backend"])

    def on_frame(self, image: QImage, info: dict) -> None:
        """显示一帧；更新帧率（最近 2 秒的滑动平均）、丢帧数、告警的红框和横幅。"""
        self.frames_shown += 1
        now = time.monotonic()
        self._arrivals.append(now)
        while self._arrivals and now - self._arrivals[0] > 2.0:
            self._arrivals.popleft()
        span = self._arrivals[-1] - self._arrivals[0]
        fps = (len(self._arrivals) - 1) / span if span > 0 else 0.0
        dropped = max(0, info["index"] + 1 - self.frames_shown)  # 实时模式丢掉的帧：帧号跳过去了
        self.view.set_image(image)
        self.view.set_corner(f"每秒 {fps:.1f} 帧 · 第 {info['index']} 帧")
        self.metrics["帧率"].setText(f"{fps:.1f} 帧/秒")
        self.metrics["已显示"].setText(f"{self.frames_shown} 帧")
        self.metrics["丢帧"].setText(f"{dropped} 帧")
        name = self.names.get(self.alert_class, self.alert_class)
        self.metrics["告警类别"].setText(f"{name} {info['alarm_count']} 个")
        self.view.set_alarm(info["alarm_active"])
        self.banner.setText(f"发现{name}（{info['alarm_count']} 人）")
        self.banner.setVisible(info["alarm_active"])
        if (
            self.st_state.property("state") == "loading" and self.btn_stop.isEnabled()
        ):  # 重连之后又收到画面
            self.set_state("running", "● 正在检测")

    def on_alarm(self, event: dict) -> None:
        """记一条告警：最新的在最上面。"""
        name = self.names.get(self.alert_class, self.alert_class)
        at = datetime.fromtimestamp(event["at"]).strftime("%H:%M:%S")
        text = f"{at}　第 {event['index']} 帧　{event['count']} 人" + (
            "　已截图" if event["shot"] else ""
        )
        self.alarm_list.insertItem(0, text)
        logger.warning("告警：第 %d 帧发现%s %d 人", event["index"], name, event["count"])

    def on_reconnecting(self, message: str) -> None:
        """核心库报告网络流断开、正在重连。"""
        self.set_state("loading", "● 正在重连")
        self.notify(message)

    def on_finished(self, result: dict) -> None:
        how = "已停止" if result.get("stopped") else "已完成"
        self.notify(
            f"{how}：共 {result['frames']} 帧，平均每秒 {result['fps']} 帧；结果在 {result['run']}"
        )
        logger.info("检测%s：%s 帧", how, result["frames"])

    def on_failed(self, message: str, hint: str) -> None:
        self.set_state("error", "● 出错了")
        self.show_error("检测出错", message, hint)

    def _on_worker_exit(self) -> None:
        self.worker = None
        self.sink = None
        self.sidebar.set_running(False)
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if self.st_state.property("state") != "error":
            self.set_state("idle", "● 未在检测")
        self.view.set_placeholder("已停止", "点“开始”再次检测")
        self.view.set_alarm(False)
        self.banner.hide()

    def open_run_dir(self) -> None:
        if self.run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.run_dir))

    def show_error(self, title: str, message: str, hint: str = "") -> None:
        """出错对话框：只有说明和提示，没有堆栈（堆栈在日志里）。不阻塞界面。"""
        self.error_box = QMessageBox(QMessageBox.Icon.Warning, title, message, parent=self)
        if hint:
            self.error_box.setInformativeText(hint)
        self.error_box.open()

    def toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def closeEvent(self, event) -> None:
        if self.worker is not None:  # 先停下检测，再关窗：相机要释放，视频文件要写完整
            self.worker.request_stop()
            self.worker.wait(5000)
        try:
            self.remember()
        except Exception:  # 保存设置失败不能阻止关窗
            logger.warning("保存设置失败", exc_info=True)
        for task in list(self._threads):
            task.wait(3000)
        super().closeEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.WindowStateChange:
            self.title_bar.set_maximized(self.isMaximized())
            root = self.centralWidget()
            root.setProperty("maximized", self.isMaximized())
            repolish(root)
        super().changeEvent(event)
