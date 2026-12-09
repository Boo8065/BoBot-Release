"""BoBot per-worker shared settings tab — visual preferences only."""

from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class WorkerSettingsTab(QWidget):
    """Worker-wide preferences and maintenance actions."""

    def __init__(self, parent=None, *, reset_all_cycles=None):
        super().__init__(parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(10)

        intro = QFrame()
        intro.setObjectName("workerSettingsHeader")
        intro_layout = QVBoxLayout(intro)
        intro_layout.setContentsMargins(14, 12, 14, 12)
        intro_layout.setSpacing(4)

        heading = QLabel("WORKER SETTINGS")
        heading.setObjectName("sectionTitle")
        intro_layout.addWidget(heading)

        description = QLabel(
            "Settings in this tab are shared by all accounts in this worker. "
            "Account-specific attack settings remain in Attack Settings. "
            "Event options are not saved or applied yet."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        intro_layout.addWidget(description)
        layout.addWidget(intro)

        # Event settings
        events_group = QGroupBox("EVENTS")
        events_group.setObjectName("workerEventsGroup")
        events_layout = QVBoxLayout(events_group)
        events_layout.setContentsMargins(12, 14, 12, 10)
        events_layout.setSpacing(7)

        self.treasure_hunt_checkbox = QCheckBox("Treasure Hunt")
        self.clan_games_checkbox = QCheckBox("Clan Games")

        events_row = QHBoxLayout()
        events_row.setSpacing(22)
        events_row.addWidget(self.treasure_hunt_checkbox)
        events_row.addWidget(self.clan_games_checkbox)
        events_row.addStretch(1)
        events_layout.addLayout(events_row)

        layout.addWidget(events_group)

        maintenance_group = QGroupBox("ACCOUNT CYCLE PROGRESS")
        maintenance_group.setObjectName("workerCycleGroup")
        maintenance_layout = QVBoxLayout(maintenance_group)
        maintenance_layout.setContentsMargins(12, 14, 12, 10)
        maintenance_layout.setSpacing(8)
        maintenance_description = QLabel(
            "Clear saved Home Village and Builder Base cycle progress for every registered account "
            "in the selected worker. Account identity and attack settings are kept."
        )
        maintenance_description.setObjectName("muted")
        maintenance_description.setWordWrap(True)
        maintenance_layout.addWidget(maintenance_description)

        self.reset_all_cycles_button = QPushButton("Reset All Account Cycles")
        self.reset_all_cycles_button.setObjectName("resetSavedRunButton")
        self.reset_all_cycles_button.setFixedSize(220, 36)
        self.reset_all_cycles_button.setToolTip(
            "Reset saved Home Village and Builder Base cycle progress for all registered accounts "
            "in the selected worker."
        )
        if reset_all_cycles is None:
            self.reset_all_cycles_button.setEnabled(False)
        else:
            self.reset_all_cycles_button.clicked.connect(reset_all_cycles)
        maintenance_row = QHBoxLayout()
        maintenance_row.setSpacing(10)
        maintenance_row.addWidget(self.reset_all_cycles_button, 0)
        maintenance_row.addStretch(1)
        maintenance_layout.addLayout(maintenance_row)
        layout.addWidget(maintenance_group)
        layout.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll)
