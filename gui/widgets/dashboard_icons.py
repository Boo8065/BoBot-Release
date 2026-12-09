"""Polished native Qt icons for BoBot Village Status cards."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QPainterPath, QLinearGradient
from PySide6.QtWidgets import QWidget


class DashboardIcon(QWidget):
    """Compact, colored game-style icon painted with Qt primitives."""

    def __init__(self, kind: str, color: str = "#f4f8ff", parent=None):
        super().__init__(parent)
        self.kind = kind.lower()
        self.color = QColor(color)
        self.setFixedSize(27, 27)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(self.width() / 44.0, self.height() / 44.0)

        outline = QPen(QColor("#172b42"), 2.2)
        outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        outline.setCapStyle(Qt.PenCapStyle.RoundCap)

        if self.kind == "home":
            # Stone tower with gold roof and a small red flag.
            p.setPen(outline)
            stone = QLinearGradient(0, 12, 0, 40)
            stone.setColorAt(0, QColor("#b9c7d5"))
            stone.setColorAt(1, QColor("#586b80"))
            p.setBrush(QBrush(stone))
            p.drawRoundedRect(8, 17, 28, 23, 4, 4)

            p.setBrush(QColor("#d99b24"))
            p.setPen(QPen(QColor("#ffe18a"), 1.5))
            roof = QPainterPath()
            roof.moveTo(5, 19)
            roof.lineTo(22, 5)
            roof.lineTo(39, 19)
            roof.closeSubpath()
            p.drawPath(roof)

            p.setPen(QPen(QColor("#26384c"), 1.4))
            p.setBrush(QColor("#e7b94e"))
            p.drawRect(11, 20, 6, 6)
            p.drawRect(27, 20, 6, 6)
            p.setBrush(QColor("#24364c"))
            p.drawRoundedRect(19, 27, 7, 13, 2, 2)
            p.setPen(QPen(QColor("#e9c66c"), 1.8))
            p.drawLine(22, 5, 22, 1)
            p.setPen(QPen(QColor("#f04a42"), 2.5))
            flag = QPainterPath()
            flag.moveTo(23, 2)
            flag.lineTo(34, 5)
            flag.lineTo(23, 9)
            p.drawPath(flag)

        elif self.kind == "builder":
            # Crossed silver hammer and wrench with a warm handle.
            p.save()
            p.translate(22, 22)
            p.rotate(-42)
            p.setPen(QPen(QColor("#24364b"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(0, -15, 0, 17)
            p.setPen(QPen(QColor("#f0a33a"), 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(0, -2, 0, 17)
            p.setPen(QPen(QColor("#dce6f1"), 2))
            p.setBrush(QColor("#aebdcd"))
            p.drawRoundedRect(-11, -19, 22, 9, 3, 3)
            p.restore()

            p.save()
            p.translate(22, 22)
            p.rotate(43)
            p.setPen(QPen(QColor("#26384d"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(0, -16, 0, 17)
            p.setPen(QPen(QColor("#b9c8d8"), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(0, -8, 0, 17)
            p.setPen(QPen(QColor("#e7eef6"), 2))
            p.setBrush(QColor("#aab9ca"))
            p.drawArc(-10, -21, 20, 18, 15 * 16, 150 * 16)
            p.restore()

        elif self.kind == "pet":
            # Gold-rimmed medallion with a white paw print.
            p.setPen(QPen(QColor("#493411"), 2))
            p.setBrush(QColor("#d69b27"))
            p.drawEllipse(2, 2, 40, 40)
            p.setPen(QPen(QColor("#ffe18a"), 2))
            p.setBrush(QColor("#12243a"))
            p.drawEllipse(5, 5, 34, 34)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#f5f8ff"))
            p.drawEllipse(12, 9, 6, 8)
            p.drawEllipse(21, 7, 6, 8)
            p.drawEllipse(29, 11, 6, 8)
            p.drawEllipse(9, 18, 6, 7)
            paw = QPainterPath()
            paw.moveTo(13, 29)
            paw.cubicTo(14, 22, 30, 21, 32, 29)
            paw.cubicTo(33, 36, 25, 37, 22, 34)
            paw.cubicTo(17, 38, 10, 35, 13, 29)
            p.drawPath(paw)

        elif self.kind == "lab":
            # Glass flask with purple liquid and a gold rim.
            p.setPen(QPen(QColor("#d6e5f5"), 2.2))
            p.setBrush(QColor(110, 165, 205, 35))
            p.drawRoundedRect(17, 3, 10, 13, 2, 2)
            p.setPen(QPen(QColor("#f2c45c"), 2.2))
            p.drawLine(15, 4, 29, 4)
            p.drawLine(17, 7, 27, 7)

            flask = QPainterPath()
            flask.moveTo(17, 15)
            flask.lineTo(7, 34)
            flask.quadTo(5, 40, 12, 40)
            flask.lineTo(32, 40)
            flask.quadTo(39, 40, 36, 34)
            flask.lineTo(27, 15)
            p.setPen(QPen(QColor("#d6e5f5"), 2.2))
            p.setBrush(QColor(80, 150, 210, 35))
            p.drawPath(flask)

            liquid = QPainterPath()
            liquid.moveTo(11, 30)
            liquid.quadTo(22, 26, 33, 30)
            liquid.lineTo(36, 36)
            liquid.quadTo(37, 39, 32, 39)
            liquid.lineTo(12, 39)
            liquid.quadTo(7, 39, 9, 36)
            liquid.closeSubpath()
            purple = QLinearGradient(0, 28, 0, 40)
            purple.setColorAt(0, QColor("#dc75ff"))
            purple.setColorAt(1, QColor("#7926c9"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(purple))
            p.drawPath(liquid)

        p.end()
