"""左侧设置栏：模型与后端、输入源、告警、选项。

只负责显示和收集选择：模型列表来自 catalog.model_options()（只读模型说明），输入源能不能用来自核心库的帧源表。
运行期间整栏不能改，停下之后才能换。
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from odp_desktop.catalog import ModelOption, model_options
from odp_desktop.settings import DesktopSettings
from odp_desktop.sources import KINDS, missing_reason
from odp_desktop.widgets.common import ElidedLabel, Panel, hint_label

RESOLUTIONS = [
    ("相机默认", (0, 0)),
    ("640×480", (640, 480)),
    ("1280×720", (1280, 720)),
    ("1920×1080", (1920, 1080)),
]


class SideBar(QWidget):
    """左侧设置栏。"""

    model_changed = Signal(str)  # 选中的模型引用
    probe_requested = Signal()  # 点了“找相机”

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(300)
        self.options: list[ModelOption] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._model_panel())
        layout.addWidget(self._source_panel())
        layout.addWidget(self._alarm_panel())
        layout.addStretch(1)

    # ---------------------------------------------------------------- 模型
    def _model_panel(self) -> Panel:
        panel = Panel("模型")
        self.model = QComboBox()
        self.model.view().setMinimumWidth(360)
        self.model.currentIndexChanged.connect(self._on_model)
        self.model_reason = hint_label("")
        self.model_reason.setProperty("role", "warn")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self.facts = {}
        for row, key in enumerate(("数据集", "mAP50", "阈值")):
            grid.addWidget(hint_label(key, wrap=False), row, 0)
            self.facts[key] = ElidedLabel("—", role="value")
            grid.addWidget(self.facts[key], row, 1)
        self.backend = QComboBox()
        grid.addWidget(hint_label("后端", wrap=False), 3, 0)
        grid.addWidget(self.backend, 3, 1)
        grid.setColumnStretch(1, 1)
        self.backend_reason = hint_label("")
        panel.body.addWidget(self.model)
        panel.body.addWidget(self.model_reason)
        panel.body.addLayout(grid)
        panel.body.addWidget(self.backend_reason)
        self.backend.currentIndexChanged.connect(self._on_backend)
        return panel

    def refresh_models(self, selected: str = "") -> None:
        """重新读模型列表（只读模型说明），选中 selected；它不能用时选第一个能用的。"""
        self.options = model_options()
        self.model.blockSignals(True)
        self.model.clear()
        items: QStandardItemModel = self.model.model()
        for i, option in enumerate(self.options):
            self.model.addItem(option.label, option.ref)
            self.model.setItemData(
                i, option.reason or option.entry.card.display_name, Qt.ItemDataRole.ToolTipRole
            )
            if not option.selectable:
                items.item(i).setEnabled(False)
        if not self.options:
            self.model.addItem("工作区里还没有模型", "")
        index = next(
            (i for i, o in enumerate(self.options) if o.ref == selected and o.selectable), -1
        )
        if index < 0:
            index = next((i for i, o in enumerate(self.options) if o.selectable), 0)
        self.model.setCurrentIndex(index)
        self.model.blockSignals(False)
        self._on_model(index)

    def current_option(self) -> ModelOption | None:
        index = self.model.currentIndex()
        return self.options[index] if 0 <= index < len(self.options) else None

    def _on_model(self, index: int) -> None:
        option = self.current_option()
        self.backend.blockSignals(True)
        self.backend.clear()
        if option is None:
            for label in self.facts.values():
                label.set_full_text("—")
            self.model_reason.setText(
                "先用命令行训练一个模型（odp train run），或者把模型拷进工作区"
            )
            self.backend.blockSignals(False)
            return
        card = option.entry.card
        self.model_reason.setText(option.reason)
        self.model_reason.setVisible(bool(option.reason))
        self.facts["数据集"].set_full_text(card.dataset)
        map50 = card.metrics.get("mAP50")
        self.facts["mAP50"].set_full_text(f"{map50:.3f}" if isinstance(map50, int | float) else "—")
        thresholds = "，".join(f"{k} {v:g}" for k, v in card.thresholds.items())
        self.facts["阈值"].set_full_text(thresholds or "没有")
        items: QStandardItemModel = self.backend.model()
        for i, backend in enumerate(option.backends):
            self.backend.addItem(
                backend.name if backend.available else f"{backend.name}（不能用）", backend.name
            )
            if not backend.available:
                items.item(i).setEnabled(False)
                self.backend.setItemData(i, backend.reason, Qt.ItemDataRole.ToolTipRole)
        first = next((i for i, b in enumerate(option.backends) if b.available), 0)
        self.backend.setCurrentIndex(first)
        self.backend.blockSignals(False)
        self._on_backend()
        self._fill_alert_classes(card.classes, option.names)
        self.model_changed.emit(option.ref)

    def _on_backend(self, *_: object) -> None:
        option = self.current_option()
        reasons = [
            f"{b.name}：{b.reason}" for b in (option.backends if option else []) if not b.available
        ]
        self.backend_reason.setText("\n".join(reasons))
        self.backend_reason.setVisible(bool(reasons))

    def select_backend(self, name: str) -> None:
        index = self.backend.findData(name)
        option = self.current_option()
        if index >= 0 and option and option.backends[index].available:
            self.backend.setCurrentIndex(index)

    # ---------------------------------------------------------------- 输入源
    def _source_panel(self) -> Panel:
        panel = Panel("输入源")
        self.kind = QComboBox()
        for key, name in KINDS.items():
            reason = missing_reason(key)
            self.kind.addItem(name if not reason else f"{name}（不能用）", key)
            if reason:
                self.kind.setItemData(self.kind.count() - 1, reason, Qt.ItemDataRole.ToolTipRole)
        self.fields = QStackedWidget()
        self.fields.addWidget(self._camera_fields())
        self.fields.addWidget(
            self._path_fields(
                "video", "视频文件路径", "视频 (*.mp4 *.avi *.mkv *.mov);;所有文件 (*)"
            )
        )
        rtsp = QWidget()
        rtsp_layout = QVBoxLayout(rtsp)
        rtsp_layout.setContentsMargins(0, 0, 0, 0)
        self.rtsp = QLineEdit()
        self.rtsp.setPlaceholderText("rtsp://192.168.1.20/stream1")
        rtsp_layout.addWidget(self.rtsp)
        rtsp_layout.addWidget(hint_label("断线后每 3 秒自动重连"))
        self.fields.addWidget(rtsp)
        self.fields.addWidget(self._path_fields("folder", "图片文件夹", None))
        self.kind.currentIndexChanged.connect(self._on_kind)
        self.kind_reason = hint_label("")
        self.kind_reason.setProperty("role", "warn")
        panel.body.addWidget(self.kind)
        panel.body.addWidget(self.fields)
        panel.body.addWidget(self.kind_reason)
        self._on_kind(0)
        return panel

    def _camera_fields(self) -> QWidget:
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        self.camera = QComboBox()
        self.camera.setEditable(False)
        for device in range(5):
            self.camera.addItem(f"相机 {device}", device)
        self.btn_probe = QPushButton("找相机")
        self.btn_probe.clicked.connect(self.probe_requested)
        self.resolution = QComboBox()
        for text, size in RESOLUTIONS:
            self.resolution.addItem(text, size)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0, 120)
        self.fps.setDecimals(0)
        self.fps.setSpecialValueText("默认帧率")
        self.fps.setSuffix(" 帧/秒")
        grid.addWidget(self.camera, 0, 0)
        grid.addWidget(self.btn_probe, 0, 1)
        grid.addWidget(self.resolution, 1, 0)
        grid.addWidget(self.fps, 1, 1)
        return box

    def _path_fields(self, key: str, placeholder: str, file_filter: str | None) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        browse = QPushButton("浏览…")
        row.addWidget(edit, 1)
        row.addWidget(browse)
        layout.addLayout(row)
        if key == "video":
            self.video = edit
            self.pace = QCheckBox("按原速播放（模拟相机）")
            self.pace.setChecked(True)
            layout.addWidget(self.pace)
            browse.clicked.connect(lambda: self._browse_file(edit, file_filter))
        else:
            self.folder = edit
            browse.clicked.connect(lambda: self._browse_folder(edit))
        return box

    def _browse_file(self, edit: QLineEdit, file_filter: str | None) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", edit.text(), file_filter or "")
        if path:
            edit.setText(path)

    def _browse_folder(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择图片文件夹", edit.text())
        if path:
            edit.setText(path)

    def _on_kind(self, index: int) -> None:
        self.fields.setCurrentIndex(index)
        reason = missing_reason(self.kind.currentData())
        self.kind_reason.setText(reason)
        self.kind_reason.setVisible(bool(reason))

    def set_cameras(self, devices: list[int]) -> None:
        """探测到的相机：没探测到时保留 0～4 让使用者自己试。"""
        current = self.camera.currentData()
        self.camera.clear()
        for device in devices or range(5):
            self.camera.addItem(f"相机 {device}" + ("" if devices else "（未确认）"), device)
        index = self.camera.findData(current)
        self.camera.setCurrentIndex(max(0, index))

    # ---------------------------------------------------------------- 告警
    def _alarm_panel(self) -> Panel:
        panel = Panel("告警")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self.alert_class = QComboBox()
        self.alert_frames = QSpinBox()
        self.alert_frames.setRange(1, 100)
        self.alert_frames.setSuffix(" 帧")
        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(0, 600)
        self.cooldown.setDecimals(0)
        self.cooldown.setSuffix(" 秒")
        grid.addWidget(hint_label("告警类别", wrap=False), 0, 0)
        grid.addWidget(self.alert_class, 0, 1)
        grid.addWidget(hint_label("连续出现", wrap=False), 1, 0)
        grid.addWidget(self.alert_frames, 1, 1)
        grid.addWidget(hint_label("冷却时间", wrap=False), 2, 0)
        grid.addWidget(self.cooldown, 2, 1)
        grid.setColumnStretch(1, 1)
        self.save_shots = QCheckBox("告警时保存截图")
        self.save_results = QCheckBox("保存检测结果（JSON 与视频）")
        panel.body.addLayout(grid)
        panel.body.addWidget(self.save_shots)
        panel.body.addWidget(self.save_results)
        return panel

    def _fill_alert_classes(self, classes: list[str], names: dict[str, str]) -> None:
        current = self.alert_class.currentData()
        self.alert_class.clear()
        for cls in classes:
            name = names.get(cls, cls)
            self.alert_class.addItem(f"{name}（{cls}）" if name != cls else cls, cls)
        index = self.alert_class.findData(current)
        self.alert_class.setCurrentIndex(
            index if index >= 0 else max(0, self.alert_class.findData("head"))
        )

    # ---------------------------------------------------------------- 整体
    def apply(self, settings: DesktopSettings) -> None:
        """把设置填进界面。"""
        self.refresh_models(settings.model)
        self.select_backend(settings.backend)
        self.kind.setCurrentIndex(max(0, self.kind.findData(settings.source)))
        self.camera.setCurrentIndex(max(0, self.camera.findData(settings.camera)))
        self.resolution.setCurrentIndex(
            max(0, self.resolution.findData((settings.width, settings.height)))
        )
        self.fps.setValue(settings.fps)
        self.video.setText(settings.video)
        self.pace.setChecked(settings.pace)
        self.rtsp.setText(settings.rtsp)
        self.folder.setText(settings.folder)
        index = self.alert_class.findData(settings.alert_class)
        if index >= 0:
            self.alert_class.setCurrentIndex(index)
        self.alert_frames.setValue(settings.alert_frames)
        self.cooldown.setValue(settings.cooldown_s)
        self.save_shots.setChecked(settings.save_alarm_shots)
        self.save_results.setChecked(settings.save_results)

    def collect(self, base: DesktopSettings) -> DesktopSettings:
        """从界面读出当前的选择。"""
        width, height = self.resolution.currentData() or (0, 0)
        return replace(
            base,
            model=self.model.currentData() or "",
            backend=self.backend.currentData() or "",
            source=self.kind.currentData(),
            camera=int(self.camera.currentData() or 0),
            width=width,
            height=height,
            fps=float(self.fps.value()),
            video=self.video.text().strip(),
            pace=self.pace.isChecked(),
            rtsp=self.rtsp.text().strip(),
            folder=self.folder.text().strip(),
            alert_class=self.alert_class.currentData() or base.alert_class,
            alert_frames=self.alert_frames.value(),
            cooldown_s=float(self.cooldown.value()),
            save_alarm_shots=self.save_shots.isChecked(),
            save_results=self.save_results.isChecked(),
        )

    def set_running(self, running: bool) -> None:
        """运行期间不能改设置。"""
        for widget in (self.model, self.backend, self.kind, self.fields, self.alert_class, self.alert_frames,
                       self.cooldown, self.save_shots, self.save_results):  # fmt: skip
            widget.setEnabled(not running)
