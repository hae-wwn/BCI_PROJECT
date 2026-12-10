"""MI_DECODER logo, drawn in code so it also ships with code-only updates.

A dark rounded tile with an EEG trace between a blue left arrow and an orange right arrow.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap

BG, EDGE, TRACE = "#161b24", "#2c3442", "#e7e9ef"
LEFT, RIGHT = "#4f8cff", "#ff7a59"
SIZES = (16, 24, 32, 48, 64, 128, 256)

# EEG-like trace on a 256 x 256 canvas
_TRACE = [(74, 128), (88, 128), (98, 104), (110, 156), (122, 88), (134, 152), (146, 114), (158, 138), (170, 128), (182, 128)]


def render_logo(size: int = 256) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 256, size / 256)
    # tile
    p.setPen(QPen(QColor(EDGE), 4))
    p.setBrush(QColor(BG))
    p.drawRoundedRect(QRectF(14, 14, 228, 228), 52, 52)
    # arrows
    p.setPen(Qt.NoPen)
    for color, pts in ((LEFT, [(34, 128), (64, 100), (64, 156)]), (RIGHT, [(222, 128), (192, 100), (192, 156)])):
        path = QPainterPath(QPointF(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(path)
    # trace (thicker at small sizes so it stays visible)
    width = 12 if size >= 48 else 18
    pen = QPen(QColor(TRACE), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    path = QPainterPath(QPointF(*_TRACE[0]))
    for x, y in _TRACE[1:]:
        path.lineTo(x, y)
    p.drawPath(path)
    p.end()
    return img


def app_icon() -> QIcon:
    icon = QIcon()
    for s in SIZES:
        icon.addPixmap(QPixmap.fromImage(render_logo(s)))
    return icon
