"""BoBot Accounts tab — visual account management shell."""

from contextlib import nullcontext

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.state.account_rotation import (
    ACCOUNT_IDS,
    account_switch_settings,
    initialize_registered_account_defaults,
)
from core.state.state_store import StateStoreError
from gui.models.account_display import editable_account_count, mask_village_name
from gui.widgets.resource_card import ResourceCard
from gui.widgets.status_card import StatusCard

class AccountSlotCard(QFrame):
    """One of the six visual account slots."""

    def __init__(self, slot_number: int, parent=None):
        super().__init__(parent)
        self.setObjectName("accountCard")
        self.slot_number = slot_number

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        self.slot_label = QLabel(f"ACCOUNT SLOT {slot_number}")
        self.slot_label.setObjectName("sectionTitle")

        self.name_label = QLabel("Empty Slot")
        self.name_label.setObjectName("cardValue")

        self.status_label = QLabel("Not Registered")
        self.status_label.setObjectName("muted")

        self.add_button = QPushButton("＋  ADD ACCOUNT")
        self.enable_checkbox = None
        self.add_button.setObjectName("saveButton")
        self.add_button.setMinimumHeight(36)
        self.add_button.setToolTip(
            "Visual placeholder — account registration is not connected"
        )

        # The Enabled checkbox joins the title row once the slot is registered.
        self.title_row = QHBoxLayout()
        self.title_row.addWidget(self.slot_label, 1)
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_row.addWidget(self.name_label)
        name_row.addWidget(self.status_label, 1)
        layout.addLayout(self.title_row)
        layout.addLayout(name_row)
        layout.addWidget(self.add_button)

        self.readings = QWidget()
        rows = QVBoxLayout(self.readings)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(5)
        resources = QVBoxLayout()
        resources.setContentsMargins(0, 0, 0, 0)
        resources.setSpacing(4)
        village = QGridLayout()
        village.setContentsMargins(0, 0, 0, 0)
        village.setHorizontalSpacing(5)
        self.resource_cards = {
            key: ResourceCard(label, "—", compact=True)
            for key, label in (("gold", "Gold"), ("elixir", "Elixir"), ("dark_elixir", "Dark Elixir"))
        }
        self.village_cards = {
            key: StatusCard(label, "—", compact=True)
            for key, label in (("workers", "Home Workers"), ("pet", "Pet Upgrade"), ("research", "Lab Research"))
        }
        resource_top = QHBoxLayout()
        resource_top.setContentsMargins(0, 0, 0, 0)
        resource_top.setSpacing(5)
        resource_top.addWidget(self.resource_cards["gold"], 1)
        resource_top.addWidget(self.resource_cards["elixir"], 1)
        resource_bottom = QHBoxLayout()
        resource_bottom.setContentsMargins(0, 0, 0, 0)
        resource_bottom.setSpacing(5)
        resource_bottom.addWidget(self.resource_cards["dark_elixir"], 9)
        resource_bottom.addWidget(self.village_cards["pet"], 11)
        resources.addLayout(resource_top)
        resources.addLayout(resource_bottom)

        self.village_cards["workers"].setFixedWidth(90)
        village.addWidget(self.village_cards["workers"], 0, 0)
        village.addWidget(self.village_cards["research"], 0, 1)
        village.setColumnStretch(0, 0)
        village.setColumnStretch(1, 1)
        for card in self.village_cards.values():
            card.value_label.setWordWrap(True)
        rows.addLayout(resources)
        rows.addLayout(village)
        layout.addWidget(self.readings)
        # Keep the rows at the top when a neighbouring card is taller.
        layout.addStretch(1)
        self.readings.hide()

    def set_readings(self, update):
        if "resources" in update:
            for key, card in self.resource_cards.items():
                value = update["resources"].get(key)
                card.set_amount(f"{value:,}" if type(value) is int and value >= 0 else "—")
        if "village" in update:
            for key, card in self.village_cards.items():
                value = update["village"].get(key)
                card.set_value(value if isinstance(value, str) else "—")
        self.readings.setVisible(any(update.values()))

    def clear_readings(self):
        self.set_readings({"resources": {}, "village": {}})


class AccountsTab(QWidget):
    """Six account slots with saved global and per-account controls."""

    account_count_changed = Signal()
    MAX_ACCOUNTS = 6

    def __init__(self, parent=None, *, state_store=None, write_guard=nullcontext):
        super().__init__(parent)
        self._state_store = state_store
        self._write_guard = write_guard

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(12)

        heading = QLabel("ACCOUNT MANAGEMENT")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        description = QLabel(
            "Manage up to six account profiles. Account registration, "
            "editing, statistics, removal, and account switching are "
            "not connected in this visual stage."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)

        if state_store is not None:
            description.setText("Slots follow the top-to-bottom order on the Switch ID screen.")
            count_row = QHBoxLayout()
            count_label = QLabel("Number of accounts")
            self.account_count_combo = QComboBox()
            count_label.setBuddy(self.account_count_combo)
            self.account_count_combo.setToolTip("Number of slots available to edit in Attack Settings.")
            for number in range(1, self.MAX_ACCOUNTS + 1):
                self.account_count_combo.addItem(str(number), number)
            count_row.addWidget(count_label)
            count_row.addWidget(self.account_count_combo)
            count_row.addStretch()
            layout.addLayout(count_row)
            self.switch_accounts = QCheckBox("Switch Accounts")
            layout.addWidget(self.switch_accounts)

        self.account_count_label = QLabel("0 / 6 ACCOUNTS REGISTERED")
        self.account_count_label.setObjectName("status")
        layout.addWidget(self.account_count_label)

        self.account_grid = QGridLayout()
        self.account_grid.setSpacing(10)
        self.account_grid.setContentsMargins(0, 0, 0, 0)

        self.account_slots = []
        self._slot_columns = 0

        for index in range(self.MAX_ACCOUNTS):
            slot = AccountSlotCard(index + 1)
            self.account_slots.append(slot)
        self._layout_account_slots()
        layout.addLayout(self.account_grid)
        if state_store is not None:
            self._bind_rotation_controls()
        layout.addStretch()

        scroll.setWidget(content)
        root.addWidget(scroll)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_account_slots()

    def _layout_account_slots(self):
        columns = 2 if self.width() >= 560 else 1
        if columns == self._slot_columns:
            return
        for slot in self.account_slots:
            self.account_grid.removeWidget(slot)
        self._slot_columns = columns
        for index, slot in enumerate(self.account_slots):
            self.account_grid.addWidget(slot, index // columns, index % columns)
        for column in range(2):
            self.account_grid.setColumnStretch(column, 1 if column < columns else 0)

    def _bind_rotation_controls(self):
        self.refresh_profiles()
        self.account_count_combo.currentIndexChanged.connect(self._save_account_count)
        self.switch_accounts.toggled.connect(
            lambda checked: self._save_toggle(self.switch_accounts, checked),
        )

    def show_live_readings(self, account, update):
        self.account_slots[ACCOUNT_IDS.index(account)].set_readings(update)

    def clear_live_readings(self):
        for slot in self.account_slots:
            slot.clear_readings()

    def refresh_profiles(self):
        try:
            application = self._state_store.load_application_state()
        except (StateStoreError, ValueError) as exc:
            self.account_count_combo.setEnabled(False)
            self.switch_accounts.setEnabled(False)
            self.switch_accounts.setToolTip(str(exc))
            return
        with QSignalBlocker(self.account_count_combo):
            self.account_count_combo.setCurrentIndex(editable_account_count(self._state_store, application) - 1)
        self.account_count_combo.setEnabled(application["last_session"]["lifecycle_state"] in {"STOPPED", "FAILED"})
        registered_accounts = []
        for account in ACCOUNT_IDS:
            reference = self._state_store.profiles_root / account / "switch_home_name.png"
            try:
                profile = self._state_store.load_account_state(account)
            except StateStoreError:
                continue
            if reference.is_file() or profile.get("village_name") is not None:
                registered_accounts.append(account)
        if application["last_session"]["lifecycle_state"] in {"STOPPED", "FAILED"}:
            try:
                with self._write_guard():
                    application = self._state_store.load_application_state()
                    if application["last_session"]["lifecycle_state"] in {"STOPPED", "FAILED"} and initialize_registered_account_defaults(application, registered_accounts):
                        self._state_store.save_application_state(application)
            except (OSError, RuntimeError, StateStoreError, ValueError) as exc:
                self.switch_accounts.setEnabled(False)
                self.switch_accounts.setToolTip(str(exc))
                return
        try:
            enabled, accounts, _ = account_switch_settings(application)
        except ValueError as exc:
            self.switch_accounts.setEnabled(False)
            self.switch_accounts.setToolTip(str(exc))
            return
        with QSignalBlocker(self.switch_accounts):
            self.switch_accounts.setChecked(enabled)
        registered = 0
        for account, slot in zip(ACCOUNT_IDS, self.account_slots):
            reference = self._state_store.profiles_root / account / "switch_home_name.png"
            slot.add_button.hide()
            try:
                profile = self._state_store.load_account_state(account)
            except StateStoreError as exc:
                slot.status_label.setText("Profile unavailable")
                slot.status_label.setToolTip(str(exc))
                continue
            village_name = profile.get("village_name")
            if not reference.is_file() and village_name is None:
                slot.name_label.setText("Empty Slot")
                slot.status_label.setText("Not Registered")
                slot.status_label.setToolTip("")
                if slot.enable_checkbox is not None:
                    slot.enable_checkbox.hide()
                continue
            registered += 1
            slot.name_label.setText(
                mask_village_name(village_name) if village_name else f"Account {slot.slot_number}"
            )
            home = profile["cycle_progress"]
            builder = profile["builder_base"]
            slot.status_label.setToolTip(
                f"Account ID: {account}\n"
                f"Saved Home Base attempts: {home['home_attacks_used']}/{home['home_attack_target']}\n"
                f"Saved Builder Base verified attacks: {builder['attacks_completed']}/{builder['attack_target']}\n"
                f"Saved Builder Base attempts used: {builder['attacks_used']}/{builder['attack_target']}"
            )
            slot.status_label.setText("Registered")
            checkbox = slot.enable_checkbox
            if checkbox is None:
                checkbox = slot.enable_checkbox = QCheckBox("Enabled")
                slot.title_row.addWidget(checkbox)
                checkbox.toggled.connect(
                    lambda checked, checkbox=checkbox, account=account:
                    self._save_toggle(checkbox, checked, account),
                )
            with QSignalBlocker(checkbox):
                checkbox.setChecked(accounts.get(account, False))
            checkbox.show()
        self.account_count_label.setText(f"{registered} / {self.MAX_ACCOUNTS} ACCOUNTS REGISTERED")

    def _save_account_count(self, index):
        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    raise StateStoreError("Stop this worker before changing the number of accounts.")
                application["shared_settings"]["gui_account_count"] = self.account_count_combo.itemData(index)
                self._state_store.save_application_state(application)
        except (OSError, RuntimeError, StateStoreError) as exc:
            QMessageBox.warning(self, "Number of Accounts", str(exc))
            self.refresh_profiles()
            return
        self.account_count_changed.emit()

    def _save_toggle(self, checkbox, checked, account=None):
        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                if application["last_session"]["lifecycle_state"] != "STOPPED":
                    raise StateStoreError("Stop the console bot before changing account rotation.")
                config = application["shared_settings"].setdefault("account_switching", {})
                if account is None:
                    config["enabled"] = checked
                else:
                    config.setdefault("accounts", {})[account] = checked
                account_switch_settings(application)
                self._state_store.save_application_state(application)
        except (OSError, RuntimeError, StateStoreError, ValueError) as exc:
            with QSignalBlocker(checkbox):
                checkbox.setChecked(not checked)
            QMessageBox.warning(self, "Account Rotation", str(exc))
