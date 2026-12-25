"""几个地方共用的控件：面板与文字层级、单行省略的标签、画面显示。"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from odp_desktop.theme import color, mono_font


def section_label(text: str) -> QLabel:
    """面板标题。"""
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


def hint_label(text: str = "", wrap: bool = True) -> QLabel:
    """灰色的说明文字。"""
    label = QLabel(text)
    label.setProperty("role", "hint")
    label.setWordWrap(wrap)
    return label


def value_label(text: str = "—") -> QLabel:
    """数值。"""
    label = QLabel(text)
    label.setProperty("role", "value")
    return label


def repolish(widget: QWidget) -> None:
    """动态属性变了以后，重新套用样式。"""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class ElidedLabel(QLabel):
    """单行显示，太长时中间显示省略号，完整内容放在悬停提示里，不会把布局撑宽。"""

    def __init__(self, text: str = "", role: str = "hint", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", role)
        self.setMinimumWidth(10)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._full = ""
        self.set_full_text(text)

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        super().setText(
            self.fontMetrics().elidedText(
                self._full, Qt.TextElideMode.ElideMiddle, max(10, self.width())
            )
        )


class Panel(QFrame):
    """统一外观的面板：标题行加内容区。"""

    def __init__(
        self, title: str = "", parent: QWidget | None = None, margins=(12, 10, 12, 12)
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "panel")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(8)
        self.header = QHBoxLayout()
        self.header.setSpacing(6)
        if title:
            self.header.addWidget(section_label(title))
        self.header.addStretch(1)
        self.body.addLayout(self.header)


class ImageView(QWidget):
    """按比例显示画面（不变形、不裁切）。告警时四周加一圈红框；右上角可以叠一行小字（帧率等）。"""

    def __init__(self, title: str, hint: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title, self._hint = title, hint
        self._image: QImage | None = None
        self._corner = ""
        self._alarm = False
        self.setMinimumSize(QSize(320, 240))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_placeholder(self, title: str, hint: str) -> None:
        self._title, self._hint = title, hint
        self.update()

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def image(self) -> QImage | None:
        return self._image

    def set_corner(self, text: str) -> None:
        self._corner = text
        self.update()

    def set_alarm(self, on: bool) -> None:
        self._alarm = on
        self.update()

    def alarm(self) -> bool:
        return self._alarm

    def image_rect(self) -> QRect:
        """画面在控件里实际占的矩形。"""
        if self._image is None:
            return QRect()
        size = self._image.size().scaled(self.rect().size(), Qt.AspectRatioMode.KeepAspectRatio)
        rect = QRect(QPoint(0, 0), size)
        rect.moveCenter(self.rect().center())
        return rect

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color("image"))
        p.drawRoundedRect(r, 5, 5)
        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self.image_rect(), self._image)
        else:
            self._paint_empty(p, r)
        if self._alarm:
            p.setPen(QPen(color("danger"), 6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(3, 3, -3, -3), 5, 5)
        if self._corner:
            p.setFont(mono_font(11))
            metrics = p.fontMetrics()
            w, h = metrics.horizontalAdvance(self._corner) + 14, metrics.height() + 6
            box = QRectF(self.width() - 12 - w, 12, w, h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(10, 13, 17, 200))
            p.drawRoundedRect(box, 3, 3)
            p.setPen(color("muted"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, self._corner)

    def _paint_empty(self, p: QPainter, r: QRectF) -> None:
        p.setPen(QPen(color("line"), 1.2, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r.adjusted(6, 6, -6, -6), 4, 4)
        font = p.font()
        font.setPixelSize(15)
        p.setFont(font)
        p.setPen(color("muted"))
        c = self.rect().center()
        p.drawText(
            QRect(0, c.y() - 26, self.width(), 24), Qt.AlignmentFlag.AlignCenter, self._title
        )
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(color("faint"))
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap
        p.drawText(QRect(16, c.y() + 2, self.width() - 32, 40), flags, self._hint)
