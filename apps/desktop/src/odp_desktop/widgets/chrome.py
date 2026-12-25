"""无边框窗口的外壳：标题栏、窗口按钮、边缘缩放。

拖动用 QWindow.startSystemMove()，交给系统处理（Windows 下可以拖到屏幕边缘贴靠）；
无边框窗口默认不能拉伸，EdgeResizer 补上四边四角的缩放。
"""

from __future__ import annotations

from typing import ClassVar

from PySide6.QtCore import QEvent, QLineF, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QPainter
from PySide6.QtWidgets import QAbstractButton, QApplication, QHBoxLayout, QLabel, QWidget

from odp_desktop.theme import glyph_icon, stroke

APP_NAME = "ODPlatform 现场检测"


class WindowButton(QAbstractButton):
    """最小化、最大化（还原）、关闭三个按钮，自己画。"""

    def __init__(self, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.maximized = False
        self.setFixedSize(46, 40)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip({"min": "最小化", "max": "最大化", "close": "关闭"}[kind])

    def set_maximized(self, value: bool) -> None:
        self.maximized = value
        if self.kind == "max":
            self.setToolTip("还原" if value else "最大化")
        self.update()

    def enterEvent(self, event) -> None:
        self.update()

    def leaveEvent(self, event) -> None:
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        hot = self.underMouse()
        if hot or self.isDown():
            p.fillRect(
                self.rect(),
                QColor("#c42b1c") if self.kind == "close" else QColor(255, 255, 255, 22),
            )
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        stroke(p, "text" if hot else "muted", 1.1)
        if self.kind == "close" and hot:
            p.setPen(QColor("white"))
        c, h = QRectF(self.rect()).center(), 5.0
        if self.kind == "min":
            p.drawLine(QLineF(c.x() - h, c.y(), c.x() + h, c.y()))
        elif self.kind == "max" and self.maximized:  # 还原：两个叠放的方框
            p.drawRect(QRectF(c.x() - h, c.y() - h + 2, 2 * h - 2, 2 * h - 2))
            p.drawPolyline(
                [
                    QPointF(c.x() - h + 2, c.y() - h),
                    QPointF(c.x() + h, c.y() - h),
                    QPointF(c.x() + h, c.y() + h - 2),
                ]
            )
        elif self.kind == "max":
            p.drawRect(QRectF(c.x() - h, c.y() - h, 2 * h, 2 * h))
        else:
            p.drawLine(QLineF(c.x() - h, c.y() - h, c.x() + h, c.y() + h))
            p.drawLine(QLineF(c.x() - h, c.y() + h, c.x() + h, c.y() - h))


class TitleBar(QWidget):
    """标题栏：图标、名称、工作区，右边是窗口按钮；按住可以拖动窗口，双击最大化。"""

    toggle_maximize = Signal()

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self.setObjectName("TitleBar")
        self.setFixedHeight(40)
        logo = QLabel()
        logo.setPixmap(glyph_icon("logo", "text", 20).pixmap(QSize(20, 20)))
        title = QLabel(APP_NAME)
        title.setObjectName("AppTitle")
        self.subtitle = QLabel("")
        self.subtitle.setObjectName("AppSubtitle")
        self.btn_min, self.btn_max, self.btn_close = (
            WindowButton("min"),
            WindowButton("max"),
            WindowButton("close"),
        )
        self.btn_min.clicked.connect(window.showMinimized)
        self.btn_max.clicked.connect(self.toggle_maximize)
        self.btn_close.clicked.connect(window.close)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(logo)
        layout.addSpacing(8)
        layout.addWidget(title)
        layout.addSpacing(16)
        layout.addWidget(self.subtitle)
        layout.addStretch(1)
        for button in (self.btn_min, self.btn_max, self.btn_close):
            layout.addWidget(button)

    def set_maximized(self, value: bool) -> None:
        self.btn_max.set_maximized(value)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._window.isMaximized():
            handle = self._window.windowHandle()
            if handle is not None and handle.startSystemMove():
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggle_maximize.emit()


class EdgeResizer(QObject):
    """装在 QWindow 上的事件过滤器：鼠标靠近窗口边缘时显示缩放光标，按下即交给系统缩放。

    装在 QWindow（而不是某个控件）上，是因为子控件会“吃掉”鼠标事件，QWindow 能先于所有子控件看到它们。
    """

    MARGIN = 6
    CURSORS: ClassVar[dict[Qt.Edge, Qt.CursorShape]] = {
        Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
        Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
        Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
        Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
        Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
        Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
        Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
        Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
    }

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self._overriding = False
        window.winId()  # 确保原生窗口已经创建
        window.windowHandle().installEventFilter(self)

    def _edges_at(self, pos) -> Qt.Edge:
        w = self._window
        if w.isMaximized() or w.isFullScreen():
            return Qt.Edge(0)
        m, x, y = self.MARGIN, pos.x(), pos.y()
        edges = Qt.Edge(0)
        if x < m:
            edges |= Qt.Edge.LeftEdge
        elif x > w.width() - m:
            edges |= Qt.Edge.RightEdge
        if y < m:
            edges |= Qt.Edge.TopEdge
        elif y > w.height() - m:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _set_cursor(self, edges: Qt.Edge) -> None:
        if edges:
            cursor = QCursor(self.CURSORS[edges])
            if self._overriding:
                QApplication.changeOverrideCursor(cursor)
            else:
                QApplication.setOverrideCursor(cursor)
                self._overriding = True
        elif self._overriding:
            QApplication.restoreOverrideCursor()
            self._overriding = False

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.MouseMove and event.buttons() == Qt.MouseButton.NoButton:
            self._set_cursor(self._edges_at(event.position()))
        elif kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            edges = self._edges_at(event.position())
            if edges and self._window.windowHandle().startSystemResize(edges):
                return True
        elif kind == QEvent.Type.Leave:
            self._set_cursor(Qt.Edge(0))
        return False
