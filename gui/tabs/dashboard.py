"""BoBot Dashboard tab ? presentation only."""

from pathlib import Path
from contextlib import nullcontext

from PySide6.QtCore import Qt, QSize, QSignalBlocker
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.state.account_rotation import ACCOUNT_IDS
from core.state.state_models import new_account_state
from core.state.state_store import StateStoreError
from version import BUILD_ID, VERSION
from gui.widgets.activity_log import ActivityLog
from gui.widgets.resource_card import ResourceCard
from gui.widgets.status_card import StatusCard


class DashboardBanner(QLabel):
    """Responsive banner image that preserves its aspect ratio."""

    def __init__(self, image_path: Path, parent=None):
        super().__init__(parent)
        self._source_pixmap = QPixmap(str(image_path))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumHeight(1)
        self.setScaledContents(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._source_pixmap.isNull():
            self.setPixmap(
                self._source_pixmap.scaled(
                    self.contentsRect().size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class EmulatorComboBox(QComboBox):
    def __init__(self, refresh):
        super().__init__()
        self._refresh = refresh

    def showPopup(self):
        self._refresh()
        super().showPopup()


class DashboardTab(QWidget):
    """Compact Dashboard with an expanded Activity Log."""

    def __init__(self, worker_number: int = 1, parent=None, *, state_store=None,
                 discover_emulators=None, managed_emulator=False, log_path=None,
                 set_emulator_visibility=None, write_guard=nullcontext):
        super().__init__(parent)
        self.worker_number = worker_number
        self._state_store = state_store
        self._write_guard = write_guard
        self._discover_emulators = discover_emulators
        self._selected_emulator = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Active account and bot controls
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        account_panel = QFrame()
        account_panel.setObjectName("accountPanel")
        account_panel.setFixedHeight(82)
        account_layout = QVBoxLayout(account_panel)
        account_layout.setContentsMargins(6, 3, 6, 3)
        account_layout.setSpacing(2)

        heading_font = QFont()
        heading_font.setPointSize(12)
        heading_font.setBold(True)

        account_heading = QLabel("ACTIVE ACCOUNT")
        account_heading.setObjectName("sectionTitle")
        account_heading.setFont(heading_font)
        account_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        account_heading.setFixedHeight(24)

        self.active_account_label = QLabel("No account selected")
        self.active_account_label.setObjectName("accountValue")
        self.active_account_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_account_label.setWordWrap(True)
        self.active_account_label.setFixedHeight(32)

        account_layout.addWidget(account_heading)
        account_layout.addWidget(self.active_account_label)

        emulator_panel = QFrame()
        emulator_panel.setObjectName("accountPanel")
        emulator_panel.setFixedSize(166, 82)
        emulator_layout = QVBoxLayout(emulator_panel)
        emulator_layout.setContentsMargins(6, 3, 6, 3)
        emulator_layout.setSpacing(2)
        emulator_heading = QLabel("EMULATOR")
        emulator_heading.setObjectName("sectionTitle")
        emulator_heading.setFont(heading_font)
        emulator_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emulator_heading.setFixedHeight(24)
        emulator_layout.addWidget(emulator_heading)
        if managed_emulator:
            self.assigned_emulator_label = QLabel("Unassigned")
            self.assigned_emulator_label.setObjectName("accountValue")
            self.assigned_emulator_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.assigned_emulator_label.setTextFormat(Qt.TextFormat.PlainText)
            self.assigned_emulator_label.setFixedHeight(32)
            emulator_layout.addWidget(self.assigned_emulator_label)
        else:
            self.emulator_combo = EmulatorComboBox(self.refresh_emulators)
            self.emulator_combo.setAccessibleName(f"Worker {worker_number} emulator")
            self.emulator_combo.setFixedHeight(32)
            self.emulator_combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            emulator_layout.addWidget(self.emulator_combo)
            self._load_emulator_selection()
            self.emulator_combo.activated.connect(self._save_emulator_selection)

        control_panel = QFrame()
        control_panel.setObjectName("controlPanel")
        control_panel.setFixedHeight(82)
        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(6, 3, 6, 3)
        control_layout.setSpacing(2)

        control_heading = QLabel("BOT CONTROL")
        control_heading.setObjectName("sectionTitle")
        control_heading.setFont(heading_font)
        control_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        control_heading.setFixedHeight(24)

        button_row = QHBoxLayout()
        button_row.setSpacing(7)

        self.start_button = QPushButton("START")
        self.start_button.setObjectName("startButton")
        self.start_button.setFixedHeight(30)
        self.start_button.setMinimumWidth(0)
        self.start_button.setStyleSheet(
            "min-height: 0px; padding: 3px 8px; "
            "font-family: Segoe UI; font-size: 10pt; font-weight: 800;"
        )
        self.start_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.start_button.setToolTip(
            f"Worker {worker_number}: visual placeholder — not connected"
        )

        self.pause_button = QPushButton("PAUSE")
        self.pause_button.setObjectName("pauseButton")
        self.pause_button.setFixedHeight(30)
        self.pause_button.setMinimumWidth(0)
        self.pause_button.setStyleSheet(
            "min-height: 0px; padding: 3px 8px; "
            "font-family: Segoe UI; font-size: 10pt; font-weight: 800;"
        )
        self.pause_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.pause_button.setToolTip(
            f"Worker {worker_number}: visual placeholder — not connected"
        )

        self.stop_button = QPushButton("STOP")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setFixedHeight(30)
        self.stop_button.setMinimumWidth(0)
        self.stop_button.setStyleSheet(
            "min-height: 0px; padding: 3px 8px; "
            "font-family: Segoe UI; font-size: 10pt; font-weight: 800;"
        )
        self.stop_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.stop_button.setToolTip(
            f"Worker {worker_number}: visual placeholder — not connected"
        )

        button_row.addWidget(self.start_button)
        button_row.addWidget(self.pause_button)
        button_row.addWidget(self.stop_button)

        control_layout.addWidget(control_heading)
        control_layout.addLayout(button_row)
        
        top_row.addWidget(emulator_panel)
        top_row.addWidget(account_panel, 4)
        top_row.addWidget(control_panel, 5)
        layout.addLayout(top_row)

        startup_panel = QFrame()
        startup_panel.setObjectName("startupControlPanel")
        startup_row = QHBoxLayout(startup_panel)
        startup_row.setContentsMargins(9, 3, 5, 3)
        startup_row.setSpacing(6)
        startup_label = QLabel("Start with account")
        startup_label.setMinimumWidth(0)
        self.start_account_combo = QComboBox()
        self.start_account_combo.setObjectName("startupAccountCombo")
        self.start_account_combo.setAccessibleName("Start with account")
        self.start_account_combo.setFixedSize(150, 30)
        startup_label.setBuddy(self.start_account_combo)
        startup_row.addWidget(startup_label)
        startup_row.addWidget(self.start_account_combo)

        self.reset_saved_run_button = QPushButton("Reset Saved Run")
        self.reset_saved_run_button.setObjectName("resetSavedRunButton")
        self.reset_saved_run_button.setAccessibleName(
            f"Reset saved run for the selected account on Worker {worker_number}"
        )
        self.reset_saved_run_button.setToolTip(
            "Clear saved Home Village and Builder Base run progress for the selected account. "
            "Account identity and attack settings are kept."
        )
        self.reset_saved_run_button.setFixedSize(132, 31)
        self.reset_saved_run_button.setEnabled(state_store is not None)
        self.reset_saved_run_button.clicked.connect(self.reset_saved_run)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setObjectName("emulatorVisibilityDivider")
        divider.setFixedHeight(23)

        icon_dir = Path(__file__).resolve().parents[1] / "assets" / "icons"
        self.emulator_visibility_button = QPushButton("Hide")
        self.emulator_visibility_button.setObjectName("emulatorVisibilityButton")
        self.emulator_visibility_button.setAccessibleName(f"Hide Worker {worker_number} emulator")
        self.emulator_visibility_button.setToolTip("Hide this worker's assigned emulator window.")
        self.emulator_visibility_button.setIcon(QIcon(str(icon_dir / "hide_emulator.svg")))
        self.emulator_visibility_button.setIconSize(QSize(20, 20))
        self.emulator_visibility_button.setFixedSize(88, 31)
        enabled = set_emulator_visibility is not None and managed_emulator
        self.emulator_visibility_button.setEnabled(enabled)
        if set_emulator_visibility is None:
            self.emulator_visibility_button.setToolTip("Emulator window controls are unavailable in this mode.")
        if set_emulator_visibility is not None:
            self.emulator_visibility_button.clicked.connect(
                lambda _checked=False: set_emulator_visibility(worker_number)
            )
        startup_row.addStretch(1)
        startup_row.addWidget(self.reset_saved_run_button)
        startup_row.addWidget(divider)
        startup_row.addWidget(self.emulator_visibility_button)
        self.refresh_start_accounts()
        self.start_account_combo.activated.connect(self._save_start_account)
        layout.addWidget(startup_panel)

        resource_panel = QFrame()
        resource_panel.setObjectName("villagePanel")
        resource_layout = QVBoxLayout(resource_panel)
        resource_layout.setContentsMargins(7, 6, 7, 6)
        resource_layout.setSpacing(4)

        resource_heading = QLabel("VILLAGE STATUS")
        resource_heading.setObjectName("cardHeading")

        resource_grid = QGridLayout()
        resource_grid.setContentsMargins(0, 0, 0, 0)
        resource_grid.setSpacing(5)

        self.gold_card = ResourceCard("Gold", "—", compact=True)
        self.elixir_card = ResourceCard("Elixir", "—", compact=True)
        self.dark_elixir_card = ResourceCard("Dark Elixir", "—", compact=True)

        resource_grid.addWidget(self.gold_card, 0, 0)
        resource_grid.addWidget(self.elixir_card, 0, 1)
        resource_grid.addWidget(self.dark_elixir_card, 0, 2)

        resource_layout.addWidget(resource_heading)
        resource_layout.addLayout(resource_grid)
        status_grid = QGridLayout()
        status_grid.setContentsMargins(0, 0, 0, 0)
        status_grid.setSpacing(5)

        self.home_worker_card = StatusCard("Home Workers", "?", compact=True)
        self.pet_upgrade_card = StatusCard("Pet Upgrade", "?", compact=True, show_timer=True)
        self.research_card = StatusCard("Lab Research", "?", compact=True, show_timer=True)
        worker_text_width = self.home_worker_card.value_label.fontMetrics().horizontalAdvance("Unknown")
        self.home_worker_card.setFixedWidth(worker_text_width + 42)
        self.pet_upgrade_card.value_label.setWordWrap(True)
        self.research_card.value_label.setWordWrap(True)

        status_grid.addWidget(self.home_worker_card, 0, 0)
        status_grid.addWidget(self.pet_upgrade_card, 0, 1)
        status_grid.addWidget(self.research_card, 0, 2)

        status_grid.setColumnStretch(1, 1)
        status_grid.setColumnStretch(2, 1)

        resource_layout.addLayout(status_grid)
        layout.addWidget(resource_panel)

        # Activity Log ? takes all remaining Dashboard height
        self.activity_log = ActivityLog(log_path=log_path)
        ready = f"Worker {worker_number} dashboard ready."
        if state_store is None or (discover_emulators is None and not managed_emulator):
            ready = f"Worker {worker_number} dashboard ready (visual placeholder only)."
        self.activity_log.append_message(ready)
        self.activity_log.setObjectName("activityPanel")
        self.activity_log.setMinimumHeight(0)
        self.activity_log.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        layout.addWidget(self.activity_log, 1)

    def refresh_start_accounts(self):
        if self._state_store is None:
            self.start_account_combo.addItem("Select account", None)
            self.start_account_combo.setEnabled(False)
            return
        try:
            state = self._state_store.load_application_state()
        except StateStoreError as exc:
            self.start_account_combo.setToolTip(str(exc))
            return
        # An account picked here is kept until a run verifies an account. After
        # that, start from the account this worker last verified.
        shared = state.get("shared_settings", {})
        worker_choices = shared.get("worker_start_accounts", {})
        selected = (
            worker_choices.get(str(self.worker_number))
            if isinstance(worker_choices, dict) else None
        )
        if selected not in ACCOUNT_IDS:
            selected = state["last_active_account"]
        if selected not in ACCOUNT_IDS:
            selected = ACCOUNT_IDS[0]
        with QSignalBlocker(self.start_account_combo):
            self.start_account_combo.clear()
            for number, account in enumerate(ACCOUNT_IDS, 1):
                if account in (ACCOUNT_IDS[0], selected, state["last_active_account"]) or (
                    self._state_store.account_state_path(account).is_file()
                ):
                    self.start_account_combo.addItem(f"Account {number}", account)
            self.start_account_combo.setCurrentIndex(self.start_account_combo.findData(selected))

    def _save_start_account(self, index):
        account = self.start_account_combo.itemData(index)
        if account not in ACCOUNT_IDS:
            return
        try:
            with self._write_guard():
                state = self._state_store.load_application_state()
                if state["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    raise StateStoreError("Stop the bot before changing its startup account.")
                choices = state["shared_settings"].setdefault("worker_start_accounts", {})
                if not isinstance(choices, dict):
                    raise StateStoreError("Saved startup accounts could not be read.")
                choices[str(self.worker_number)] = account
                self._state_store.save_application_state(state)
        except (OSError, RuntimeError, StateStoreError) as exc:
            self.refresh_start_accounts()
            self.start_account_combo.setToolTip(str(exc))

    def reset_saved_run(self):
        """Clear saved runtime progress for the account selected to start."""
        if self._state_store is None:
            return

        account_id = self.start_account_combo.currentData()
        account_label = self.start_account_combo.currentText()
        if account_id not in ACCOUNT_IDS:
            QMessageBox.warning(
                self, "Reset Saved Run", "Choose a registered account first."
            )
            return

        try:
            application = self._state_store.load_application_state()
            if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                raise StateStoreError("Stop this worker before resetting an account's saved run.")
        except (OSError, StateStoreError, ValueError) as exc:
            QMessageBox.warning(self, "Reset Saved Run", str(exc))
            return

        answer = QMessageBox.question(
            self,
            "Reset Saved Run",
            f"Clear saved run progress for {account_label}?\n\n"
            "This resets the saved Home Village and Builder Base checkpoints. "
            "Account identity and attack settings will be kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    raise StateStoreError("Stop this worker before resetting an account's saved run.")
                account_state = self._state_store.load_account_state(account_id)
                defaults = new_account_state(account_id)
                account_state["cycle_progress"] = defaults["cycle_progress"]
                account_state["builder_base"] = defaults["builder_base"]
                account_state["last_operation"] = defaults["last_operation"]
                self._state_store.save_account_state(account_state)
        except (OSError, RuntimeError, StateStoreError, ValueError) as exc:
            QMessageBox.warning(self, "Reset Saved Run", str(exc))
            return

        self.activity_log.append_message(
            f"Reset saved run progress for {account_label}."
        )

    def _load_emulator_selection(self):
        if self._state_store is not None:
            try:
                state = self._state_store.load_application_state()
                selections = state["shared_settings"].get("worker_emulators", {})
                if isinstance(selections, dict):
                    selected = selections.get(str(self.worker_number))
                    if isinstance(selected, str) and selected:
                        self._selected_emulator = selected
            except StateStoreError as exc:
                self.emulator_combo.setToolTip(str(exc))
        self._show_emulators((), discovered=False)

    def show_assigned_emulator(self, label, tooltip):
        field = self.assigned_emulator_label
        width = field.parentWidget().width() - 24
        field.setText(field.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, width))
        field.setToolTip(f"{label}\n{tooltip}")
        field.setAccessibleName(label)

    def set_emulator_visibility_enabled(self, enabled):
        self.emulator_visibility_button.setEnabled(bool(enabled))

    def show_emulator_visibility_action(self, visible):
        action = "Hide" if visible else "Show"
        icon_name = "hide_emulator.svg" if visible else "show_emulator.svg"
        icon_dir = Path(__file__).resolve().parents[1] / "assets" / "icons"
        self.emulator_visibility_button.setText(action)
        self.emulator_visibility_button.setAccessibleName(
            f"{action} Worker {self.worker_number} emulator"
        )
        self.emulator_visibility_button.setIcon(QIcon(str(icon_dir / icon_name)))
        if visible:
            tip = "Hide this worker's assigned emulator window."
        else:
            tip = "Show this worker's assigned emulator window. MEmu may briefly appear during account-switch capture."
        self.emulator_visibility_button.setToolTip(tip)

    def _show_emulators(self, serials, *, discovered=True):
        with QSignalBlocker(self.emulator_combo):
            self.emulator_combo.clear()
            self.emulator_combo.addItem("Select emulator", None)
            for serial in serials:
                self.emulator_combo.addItem(serial, serial)
            selected = self._selected_emulator
            if selected is not None and selected not in serials:
                text = f"{selected} (offline)" if discovered else selected
                self.emulator_combo.addItem(text, selected)
                item = self.emulator_combo.model().item(self.emulator_combo.count() - 1)
                item.setEnabled(False)
            elif discovered and not serials:
                self.emulator_combo.setItemText(0, "No emulators")
            self.emulator_combo.setCurrentIndex(self.emulator_combo.findData(selected))

    def refresh_emulators(self):
        if self._discover_emulators is None:
            return
        try:
            serials = self._discover_emulators()
        except (OSError, RuntimeError) as exc:
            self.emulator_combo.setToolTip(f"Could not read connected emulators: {exc}")
            self._show_emulators((), discovered=False)
            self.emulator_combo.setItemText(0, "Scan unavailable")
            return
        selected = self._selected_emulator
        self.emulator_combo.setToolTip(
            f"{selected} is offline." if selected and selected not in serials
            else "The list refreshes whenever you open it."
        )
        self._show_emulators(serials)

    def _save_emulator_selection(self, index):
        serial = self.emulator_combo.itemData(index)
        if self._state_store is not None:
            try:
                with self._write_guard():
                    application = self._state_store.load_application_state()
                    if application["last_session"]["lifecycle_state"] != "STOPPED":
                        raise StateStoreError("Stop the console bot before changing emulator assignments.")
                    selections = application["shared_settings"].setdefault("worker_emulators", {})
                    if not isinstance(selections, dict):
                        raise StateStoreError("Saved emulator assignments could not be read.")
                    if serial is None:
                        selections.pop(str(self.worker_number), None)
                    else:
                        selections[str(self.worker_number)] = serial
                    self._state_store.save_application_state(application)
            except (OSError, RuntimeError, StateStoreError) as exc:
                with QSignalBlocker(self.emulator_combo):
                    self.emulator_combo.setCurrentIndex(self.emulator_combo.findData(self._selected_emulator))
                QMessageBox.warning(self, "Emulator", str(exc))
                return
        self._selected_emulator = serial

    def show_farming_status(self, account_label, resources):
        self.active_account_label.setText(account_label or "No account selected")
        if not account_label:
            self.show_village_status({})
        for name, card in (
            ("gold", self.gold_card),
            ("elixir", self.elixir_card),
            ("dark_elixir", self.dark_elixir_card),
        ):
            value = resources.get(name)
            card.set_amount(f"{value:,}" if type(value) is int and value >= 0 else "—")

    def show_village_status(self, status):
        for name, card in (
            ("workers", self.home_worker_card),
            ("research", self.research_card),
            ("pet", self.pet_upgrade_card),
        ):
            value = status.get(name)
            card.set_value(value if isinstance(value, str) else "?")
