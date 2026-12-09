"""Village Status card with custom 32x32 image assets."""

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy


ICON_DIR = Path(__file__).resolve().parents[1] / "assets" / "icons"


class StatusCard(QFrame):
    def __init__(
        self,
        title: str,
        value: str = "—",
        icon: str = "",
        indicator: bool = False,
        parent=None,
        *,
        compact=False,
        show_timer=False,
    ):
        super().__init__(parent)
        self.setObjectName("infoCard")
        self.show_timer = show_timer

        normalized = title.lower()
        if "home" in normalized:
            asset_name = "home_worker.png"
        elif "pet" in normalized:
            asset_name = "pet_upgrade.png"
        else:
            asset_name = "lab_research.png"

        layout = QHBoxLayout(self)
        margins = (6, 2, 6, 2) if compact else (8, 5, 8, 5)
        layout.setContentsMargins(*margins)
        layout.setSpacing(6 if compact else 9)

        self.icon_label = QLabel()
        self.icon_label.setObjectName("statusIcon")
        icon_size = 20 if compact else 32
        self.icon_label.setFixedSize(icon_size, icon_size)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_label.setStyleSheet(
            "background: transparent; border: none; padding: 0px;"
        )

        pixmap = QPixmap(str(ICON_DIR / asset_name))
        if not pixmap.isNull():
            self.icon_label.setPixmap(
                pixmap.scaled(
                    icon_size,
                    icon_size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        self.value_label = QLabel(value)
        self.value_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        )
        self.value_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )

        self.is_indicator = indicator
        if indicator:
            self.value_label.setObjectName("statusIndicator")
            self.value_label.setFixedSize(22, 22)
            self.set_indicator(False)
        else:
            self.value_label.setObjectName("compactVillageValue" if compact else "cardValue")

        layout.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.value_label, 0 if indicator else 1)
        if indicator:
            layout.addStretch(1)

        self.setToolTip(title)

    def set_value(self, value: str) -> None:
        if self.is_indicator:
            return
        value = str(value)
        name, separator, timer = value.rpartition(" (")
        self.value_label.setAccessibleName(value)
        self.value_label.setTextFormat(Qt.TextFormat.PlainText)
        if self.show_timer and name and separator and timer.endswith(")"):
            self.value_label.setTextFormat(Qt.TextFormat.RichText)
            timer_text = escape(f"({timer}").replace(" ", "&nbsp;")
            self.value_label.setText(
                f"{escape(name)} <span style='font-weight: normal; color: #a9bfd9'>{timer_text}</span>"
            )
            self.value_label.setMinimumHeight(2 * self.value_label.fontMetrics().lineSpacing())
        else:
            if self.show_timer:
                self.value_label.setMinimumHeight(0)
            self.value_label.setText(value)

    def set_indicator(self, available: bool) -> None:
        if not self.is_indicator:
            return

        if available:
            self.value_label.setStyleSheet(
                "background-color: #16e65a;"
                "border: 2px solid #69ff91;"
                "border-radius: 11px;"
            )
            self.value_label.setToolTip("Available")
        else:
            self.value_label.setStyleSheet(
                "background-color: #ef3038;"
                "border: 2px solid #ff6868;"
                "border-radius: 11px;"
            )
            self.value_label.setToolTip("Not available")
