"""Reusable resource display card using original BoBot resource icons."""

from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QHBoxLayout


class ResourceCard(QFrame):
    def __init__(
        self,
        resource_name: str,
        amount: str = "?",
        icon: str = "",
        icon_color: str = "#ffffff",
        parent=None,
        *,
        compact=False,
    ):
        super().__init__(parent)
        self.setObjectName("resourceCard")

        layout = QHBoxLayout(self)
        margins = (6, 2, 6, 2) if compact else (9, 9, 9, 9)
        layout.setContentsMargins(*margins)
        layout.setSpacing(6 if compact else 8)

        name = resource_name.lower()

        if "gold" in name:
            asset_name = "Gold.webp"
            fallback = "G"
        elif "dark" in name:
            asset_name = "Dark_Elixir.webp"
            fallback = "D"
        else:
            asset_name = "Elixir.webp"
            fallback = "E"

        icon_path = (
            Path(__file__).resolve().parents[1]
            / "assets"
            / "icons"
            / asset_name
        )

        self.icon_label = QLabel()
        self.icon_label.setObjectName("resourceIcon")
        self.icon_label.setStyleSheet("""
            background-color: transparent;
            border: none;
            padding: 0px;
        """)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_size = 20 if compact else 32
        self.icon_label.setFixedSize(icon_size + 2, icon_size + 2)

        pixmap = QPixmap(str(icon_path))

        if not pixmap.isNull():
            self.icon_label.setPixmap(
                pixmap.scaled(
                    QSize(icon_size, icon_size),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self.icon_label.setText(fallback)

        # Resource amount sits directly beside its icon; no text heading.
        self.amount_label = QLabel(amount)
        self.amount_label.setObjectName("compactResourceValue" if compact else "resourceValue")
        self.amount_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        )

        # Reserve enough room for the maximum formatted resource value.
        # Gold/Elixir: 8 digits (e.g. 99,999,999); Dark Elixir: 6 digits.
        max_value = "99,999,999" if "dark" not in name else "999,999"
        value_width = self.amount_label.fontMetrics().horizontalAdvance(max_value)
        self.amount_label.setMinimumWidth(value_width + 12)

        layout.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.amount_label, 1)

    def set_amount(self, amount: str) -> None:
        self.amount_label.setText(str(amount))
