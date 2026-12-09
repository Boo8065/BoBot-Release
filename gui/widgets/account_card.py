"""Reusable account display card."""

from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout


class AccountCard(QFrame):
    def __init__(
        self,
        account_name: str,
        status: str = "Stopped",
        town_hall: str = "Unknown",
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("accountCard")

        layout = QVBoxLayout(self)

        self.name_label = QLabel(account_name)
        self.name_label.setObjectName("sectionTitle")

        self.status_label = QLabel(status)
        self.status_label.setObjectName("status")

        self.town_hall_label = QLabel(f"Town Hall: {town_hall}")
        self.town_hall_label.setObjectName("muted")

        self.edit_button = QPushButton("EDIT")
        self.stats_button = QPushButton("STATS")
        self.remove_button = QPushButton("REMOVE")

        layout.addWidget(self.name_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.town_hall_label)
        layout.addWidget(self.edit_button)
        layout.addWidget(self.stats_button)
        layout.addWidget(self.remove_button)

    def set_status(self, status: str) -> None:
        self.status_label.setText(status)
