"""配色、字体和小图标：只在这里定义一次，style.qss 里用 @token 引用。

类别颜色直接取核心库绘制模块的调色板：界面上的图例和画在画面上的框是同一种颜色。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from odplatform.infer.draw import PALETTE as CLASS_PALETTE

PALETTE = {
    "bg": "#141920",
    "panel": "#1a2029",
    "raised": "#232a35",
    "field": "#11161c",
    "image": "#0a0d11",
    "line": "#2b3340",
    "line_soft": "#212832",
    "text": "#d9dfe8",
    "muted": "#8b95a6",
    "faint": "#566173",
    "accent": "#f5a524",  # 安全帽的橙黄色
    "accent_hi": "#ffbd4a",
    "accent_dim": "#3d2d12",
    "on_accent": "#1d1405",
    "ok": "#3ccf8e",
    "warn": "#f3b647",
    "danger": "#f2545b",
    "danger_dim": "#3d1518",
}

UI_FONTS = [
    "Microsoft YaHei UI",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Segoe UI",
]
MONO_FONTS = ["Cascadia Mono", "Consolas", "JetBrains Mono", "Menlo", "DejaVu Sans Mono"]


def color(key: str) -> QColor:
    """调色板里的一种颜色。"""
    return QColor(PALETTE[key])


def class_color(index: int) -> QColor:
    """第 index 个类别的颜色，和核心库画在画面上的一样。"""
    return QColor(CLASS_PALETTE[index % len(CLASS_PALETTE)])


def mono_font(px: int = 12) -> QFont:
    """等宽字体：日志、数字。"""
    font = QFont()
    font.setFamilies(MONO_FONTS)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(px)
    return font


def load_stylesheet() -> str:
    """读 style.qss，把 @token 换成颜色。长的先换，免得 @accent 截断 @accent_dim。"""
    qss = Path(__file__).with_name("style.qss").read_text(encoding="utf-8")
    for key in sorted(PALETTE, key=len, reverse=True):
        qss = qss.replace("@" + key, PALETTE[key])
    return qss


def apply_theme(app: QApplication) -> None:
    """深色主题：Fusion 风格、调色板、字体、样式表。"""
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: "bg", QPalette.ColorRole.WindowText: "text",
        QPalette.ColorRole.Base: "field", QPalette.ColorRole.AlternateBase: "panel",
        QPalette.ColorRole.Text: "text", QPalette.ColorRole.Button: "raised",
        QPalette.ColorRole.ButtonText: "text", QPalette.ColorRole.Highlight: "accent_dim",
        QPalette.ColorRole.HighlightedText: "text", QPalette.ColorRole.ToolTipBase: "raised",
        QPalette.ColorRole.ToolTipText: "text", QPalette.ColorRole.PlaceholderText: "faint",
        QPalette.ColorRole.Link: "accent",
    }  # fmt: skip
    for role, key in roles.items():
        palette.setColor(role, color(key))
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.WindowText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, color("faint"))
    app.setPalette(palette)
    font = QFont()
    font.setFamilies(UI_FONTS)
    font.setPixelSize(13)
    app.setFont(font)
    app.setStyleSheet(load_stylesheet())


def glyph_icon(kind: str, fg: str = "text", size: int = 32) -> QIcon:
    """用 QPainter 画的小图标：任何缩放比例下都清晰，颜色跟着主题。"""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(2)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c, s = color(fg), float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    if kind == "play":
        path = QPainterPath(QPointF(s * 0.32, s * 0.22))
        path.lineTo(s * 0.80, s * 0.50)
        path.lineTo(s * 0.32, s * 0.78)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "stop":
        p.drawRoundedRect(QRectF(s * 0.27, s * 0.27, s * 0.46, s * 0.46), 2.5, 2.5)
    elif kind == "folder":
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.30, s * 0.68, s * 0.46), 2.5, 2.5)
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.24, s * 0.28, s * 0.12), 2, 2)
    elif kind == "logo":  # 安全帽：半圆帽壳 + 帽檐
        p.setBrush(color("accent"))
        p.drawChord(QRectF(s * 0.18, s * 0.24, s * 0.64, s * 0.64), 0, 180 * 16)
        p.drawRoundedRect(QRectF(s * 0.10, s * 0.52, s * 0.80, s * 0.10), 2, 2)
        p.setBrush(c)
        p.drawRect(QRectF(s * 0.47, s * 0.24, s * 0.06, s * 0.28))
    p.end()
    return QIcon(pixmap)


def stroke(p: QPainter, key: str, width: float = 1.0) -> None:
    """设置画笔：调色板里的颜色、给定的线宽。"""
    pen = QPen(color(key))
    pen.setWidthF(width)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    p.setPen(pen)
