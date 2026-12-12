"""BoBot per-worker shared settings tab."""

from contextlib import nullcontext

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.state.state_models import worker_event_settings
from core.state.state_store import StateStoreError


class WorkerSettingsTab(QWidget):
    """Worker-wide preferences and maintenance actions."""

    def __init__(self, parent=None, *, reset_all_cycles=None):
        super().__init__(parent)
        self._worker_number = None
        self._state_store = None
        self._write_guard = nullcontext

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
            "Pick a Reward is saved for the selected worker. "
            "The other event options are not saved or applied yet."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        intro_layout.addWidget(description)
        layout.addWidget(intro)

        # Event settings
        events_group = QGroupBox("EVENTS")
        events_group.setObjectName("workerEventsGroup")
        self.events_group = events_group
        events_layout = QVBoxLayout(events_group)
        events_layout.setContentsMargins(12, 14, 12, 10)
        events_layout.setSpacing(7)

        self.pick_a_reward_checkbox = QCheckBox("Pick a Reward")
        self.pick_a_reward_checkbox.setEnabled(False)
        self.pick_a_reward_checkbox.toggled.connect(
            lambda enabled: self._save_event("pick_a_reward", enabled)
        )
        self.crafting_event_checkbox = QCheckBox("Crafting Event")
        self.crafting_event_checkbox.setEnabled(False)
        self.crafting_event_checkbox.toggled.connect(
            lambda enabled: self._save_event("crafting_event", enabled)
        )

        new_events_row = QHBoxLayout()
        new_events_row.setSpacing(22)
        new_events_row.addWidget(self.pick_a_reward_checkbox)
        new_events_row.addWidget(self.crafting_event_checkbox)
        new_events_row.addStretch(1)
        events_layout.addLayout(new_events_row)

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

    def show_worker(self, worker_number, state_store, write_guard=nullcontext):
        """Load one worker's saved event options. Later ticks save to it only."""
        self._worker_number = worker_number
        self._state_store = state_store
        self._write_guard = write_guard
        self.events_group.setTitle(f"EVENTS - WORKER {worker_number}")
        self.refresh_events()

    def refresh_events(self):
        events, error = {}, "No profile store is available for this worker."
        if self._state_store is not None:
            try:
                events = worker_event_settings(
                    self._state_store.load_application_state()
                )
                error = None
            except StateStoreError as exc:
                error = str(exc)
        for checkbox, key, description in (
            (
                self.pick_a_reward_checkbox, "pick_a_reward",
                "Picks a resource or event card when the popup opens in an attack.",
            ),
            (
                self.crafting_event_checkbox, "crafting_event",
                "Collects free materials and crafts affordable orders once per cycle.",
            ),
        ):
            with QSignalBlocker(checkbox):
                checkbox.setChecked(events.get(key, False))
            checkbox.setEnabled(error is None)
            checkbox.setToolTip(
                error
                or f"{description} Saved for Worker {self._worker_number} only. "
                "Stop the worker to change it."
            )

    def _save_event(self, key, enabled):
        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                if application["last_session"]["lifecycle_state"] not in {
                    "STOPPED", "FAILED",
                }:
                    raise StateStoreError(
                        f"Stop Worker {self._worker_number} before changing its events."
                    )
                events = application["shared_settings"].setdefault("events", {})
                events[key] = enabled
                self._state_store.save_application_state(application)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Worker Settings", str(exc))
        self.refresh_events()
