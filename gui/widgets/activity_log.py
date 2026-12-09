"""Reusable activity log panel."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)


class ActivityLog(QFrame):
    def __init__(self, parent=None, *, log_path=None):
        super().__init__(parent)
        self._log_path = log_path
        self.setObjectName("activityPanel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)

        # Activity log heading and controls.
        heading_row = QHBoxLayout()
        heading_row.setSpacing(5)

        self.heading_label = QLabel("ACTIVITY LOG")
        self.heading_label.setObjectName("sectionTitle")

        self.auto_scroll_button = QPushButton("Auto Scroll")
        self.auto_scroll_button.setCheckable(True)
        self.auto_scroll_button.setChecked(True)
        self.auto_scroll_button.setObjectName("logControlButton")
        self.auto_scroll_button.setProperty("logAction", "autoScroll")
        self.auto_scroll_button.setFixedHeight(31)
        self.auto_scroll_button.setToolTip("Follow new messages when enabled.")

        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("logControlButton")
        self.clear_button.setProperty("logAction", "clear")
        self.clear_button.setFixedHeight(31)

        self.copy_button = QPushButton("Copy Log")
        self.copy_button.setObjectName("logControlButton")
        self.copy_button.setProperty("logAction", "copy")
        self.copy_button.setFixedHeight(31)
        self.copy_button.setToolTip("Copy all text currently in this dashboard's Activity Log.")

        heading_row.addWidget(self.heading_label, 1)
        heading_row.addWidget(self.auto_scroll_button)
        heading_row.addWidget(self.clear_button)
        heading_row.addWidget(self.copy_button)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText(
            "Activity messages will appear here."
        )
        self.log_view.setObjectName("activityText")

        layout.addLayout(heading_row)
        layout.addWidget(self.log_view, 1)

        if self._log_path is not None:
            self.clear_button.setToolTip("Clear this worker’s activity and saved log.")
        self.clear_button.clicked.connect(self.clear)
        self.copy_button.clicked.connect(self.copy_log)
        self.auto_scroll_button.toggled.connect(self._auto_scroll_changed)

    def clear(self):
        if self._log_path is not None:
            try:
                with self._log_path.open("r+b") as log:
                    log.truncate(0)
            except FileNotFoundError:
                pass
            except OSError as exc:
                QMessageBox.warning(self, "Clear Activity Log", str(exc))
                return
        self.log_view.clear()

    def copy_log(self):
        QApplication.clipboard().setText(self.log_view.toPlainText())
        self.copy_button.setToolTip("Dashboard log copied to the clipboard.")

    def append_message(self, message: str) -> None:
        scrollbar = self.log_view.verticalScrollBar()
        previous_position = scrollbar.value()
        follow = self.auto_scroll_button.isChecked()
        self.log_view.appendPlainText(str(message))
        position = None if follow else previous_position
        QTimer.singleShot(
            0,
            self,
            lambda: self._restore_scroll_position(position),
        )

    def _restore_scroll_position(self, position: int | None) -> None:
        scrollbar = self.log_view.verticalScrollBar()
        if position is None:
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(min(position, scrollbar.maximum()))

    def _auto_scroll_changed(self, enabled):
        if enabled:
            QTimer.singleShot(
                0,
                self,
                lambda: self._restore_scroll_position(None),
            )
