"""BoBot Attack Settings tab."""

from contextlib import ExitStack, nullcontext

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt, QSize, QSignalBlocker
from PySide6.QtGui import QPixmap

from core.state.account_rotation import ACCOUNT_IDS
from core.state.state_models import DEFAULT_CYCLE_ATTACKS, MAX_CYCLE_ATTACKS, MIN_CYCLE_ATTACKS
from core.state.state_store import StateStoreError
from gui.models.account_display import editable_account_count


class AttackSettingsTab(QWidget):
    """Edit the selected account using the existing attack settings controls."""

    _PROFILE_KEYS = {"E-Drag": "e_drag", "Dragon": "dragon"}
    _PROFILE_IMAGES = {
        "E-Drag": "e_drag_gui.png",
        "Dragon": "drag_gui.png",
    }
    _MODULE_CONTROLS = {
        "Builder Base Visit": ("builder_base_visit", False),
        "Builder Base Attacks": ("builder_base_attacks", False),
        "Spam Attack (Home Base)": ("home_base_spam_attacks", False),
        "Spam Attack (Builder Base)": ("builder_base_spam_attacks", False),
        "Ranked Battle": ("ranked_attacks", False),
        "Request Troops": ("troop_requests", False),
        "Donate Troops": ("troop_donation", False),
        "Clan Capital Gold Collection": ("clan_capital_collection", False),
        "Forced Attack (Star Bonus)": (
            "force_star_bonus_when_full", False,
        ),
    }

    COMPOSITION_PROFILES = {
        "E-Drag": {
            "description": (
                "Electro Dragons: 8 | Balloons: 20 | Rage: 5 | Freeze: 1\n"
                "Clan Castle: 1 Rage + 2 Freeze\n"
                "Siege: Stone Slammer or Sky Wagon | Heroes: all six supported heroes"
            ),
        },
        "Dragon": {
            "description": (
                "Dragons: 14 | Balloons: 12 | Rage: 5 | Freeze: 1\n"
                "Clan Castle: 1 Rage + 2 Freeze\n"
                "Siege: Stone Slammer or Sky Wagon | Heroes: all six supported heroes"
            ),
        },
    }

    def __init__(self, parent=None, *, state_store=None, write_guard=nullcontext):
        super().__init__(parent)
        self._state_store = state_store
        self._write_guard = write_guard

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(6)

        # 1. Account header: selector, registration count, and status in one row.
        account_group = QFrame()
        account_group.setObjectName("attackAccountPanel")
        account_row = QHBoxLayout(account_group)
        account_row.setContentsMargins(8, 6, 8, 6)
        account_row.setSpacing(7)

        account_icon = QLabel("●")
        account_icon.setObjectName("attackAccountIcon")
        account_row.addWidget(account_icon)

        account_title = QLabel("Account:")
        account_title.setObjectName("attackPanelLabel")
        account_row.addWidget(account_title)

        self.account_combo = QComboBox()
        self.account_combo.addItem("Select registered account")
        self.account_combo.setMinimumWidth(190)
        account_row.addWidget(self.account_combo, 1)

        self.account_position_label = QLabel("— of 6")
        self.account_position_label.setObjectName("muted")
        account_row.addWidget(self.account_position_label)

        self.account_status_label = QLabel("NO ACCOUNT")
        self.account_status_label.setObjectName("statusInactive")
        account_row.addWidget(self.account_status_label)
        layout.addWidget(account_group)

        # 2. Attack strategy and a single, non-duplicated profile description.
        strategy_group = QFrame()
        strategy_group.setObjectName("attackStrategyPanel")
        strategy_layout = QVBoxLayout(strategy_group)
        strategy_layout.setContentsMargins(10, 7, 10, 9)
        strategy_layout.setSpacing(6)

        strategy_heading = QLabel("ATTACK STRATEGY")
        strategy_heading.setObjectName("sectionTitle")
        strategy_layout.addWidget(strategy_heading)

        profile_row = QHBoxLayout()
        profile_label = QLabel("Attack Strategy:")
        profile_label.setObjectName("attackPanelLabel")
        profile_row.addWidget(profile_label)

        self.composition_combo = QComboBox()
        self.composition_combo.addItems(["E-Drag", "Dragon"])
        profile_row.addWidget(self.composition_combo, 1)
        strategy_layout.addLayout(profile_row)

        description_panel = QFrame()
        description_panel.setObjectName("infoCard")
        description_layout = QHBoxLayout(description_panel)
        description_layout.setContentsMargins(8, 6, 8, 6)
        description_layout.setSpacing(7)

        info_icon = QLabel("ℹ")
        info_icon.setObjectName("compositionInfoIcon")
        info_icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        description_layout.addWidget(info_icon)

        description_text_layout = QVBoxLayout()
        description_text_layout.setSpacing(2)
        description_title = QLabel("DESCRIPTION")
        description_title.setObjectName("cardHeading")
        description_text_layout.addWidget(description_title)

        self.composition_description = QLabel(
            self.COMPOSITION_PROFILES["E-Drag"]["description"]
        )
        self.composition_description.setObjectName("compositionDescription")
        self.composition_description.setWordWrap(True)
        description_text_layout.addWidget(self.composition_description)

        self.composition_warning = QLabel(
            "Use only the troops and spells listed above, and do not exceed "
            "the listed amounts. Any remaining army space is reserved for "
            "event troops, which are deployed automatically when available. "
            "Event spells are not supported yet."
        )
        self.composition_warning.setObjectName("compositionWarning")
        self.composition_warning.setWordWrap(True)
        self.composition_warning.setStyleSheet(
            "color: #ff5c68; background: transparent; font-weight: 600;"
        )
        description_text_layout.addWidget(self.composition_warning)
        description_layout.addLayout(description_text_layout, 1)

        self.strategy_image = QLabel()
        self.strategy_image.setObjectName("attackStrategyImage")
        self.strategy_image.setAccessibleName("Attack strategy illustration")
        self.strategy_image.setFixedSize(120, 120)
        self.strategy_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.strategy_image.setAutoFillBackground(False)
        self.strategy_image.setStyleSheet(
            "background: transparent; border: none; padding: 0px;"
        )
        description_layout.addWidget(
            self.strategy_image, 0, Qt.AlignmentFlag.AlignVCenter
        )
        strategy_layout.addWidget(description_panel)

        self.composition_combo.currentTextChanged.connect(
            self._update_composition_display
        )
        self._update_composition_display(self.composition_combo.currentText())
        layout.addWidget(strategy_group)

        # 3. Scouting thresholds, attack cycles, and module checkboxes in
        # independent boxes. The checkbox panel uses the full column height
        # so future options can be added without compressing the left panels.
        settings_columns = QHBoxLayout()
        settings_columns.setSpacing(8)

        left_column = QVBoxLayout()
        left_column.setSpacing(6)

        criteria_group = QFrame()
        criteria_group.setObjectName("attackCriteriaPanel")
        criteria_layout = QVBoxLayout(criteria_group)
        criteria_layout.setContentsMargins(10, 7, 10, 9)
        criteria_layout.setSpacing(6)

        criteria_heading = QLabel("SCOUTING CRITERIA")
        criteria_heading.setObjectName("sectionTitle")
        criteria_layout.addWidget(criteria_heading)

        loot_column = QVBoxLayout()
        loot_column.setSpacing(5)
        self.min_gold = self._number_input(0, 2_000_000_000)
        self.min_elixir = self._number_input(0, 2_000_000_000)
        self.min_dark_elixir = self._number_input(0, 2_000_000_000)
        self.gold_icon = self._resource_icon("Gold.webp", "Gold resource")
        self.elixir_icon = self._resource_icon("Elixir.webp", "Elixir resource")
        self.dark_elixir_icon = self._resource_icon(
            "Dark_Elixir.webp", "Dark Elixir resource"
        )

        for label_text, field, icon in (
            ("Min. Gold:", self.min_gold, self.gold_icon),
            ("Min. Elixir:", self.min_elixir, self.elixir_icon),
            ("Min. Dark Elixir:", self.min_dark_elixir, self.dark_elixir_icon),
        ):
            row = QHBoxLayout()
            row.setSpacing(5)
            row.addWidget(icon)
            label = QLabel(label_text)
            label.setObjectName("attackPanelLabel")
            label.setMinimumWidth(78)
            row.addWidget(label)
            row.addWidget(field, 1)
            loot_column.addLayout(row)
        criteria_layout.addLayout(loot_column)
        left_column.addWidget(criteria_group)

        options_group = QFrame()
        options_group.setObjectName("attackOptionsPanel")
        options_layout = QVBoxLayout(options_group)
        options_layout.setContentsMargins(10, 7, 10, 9)
        options_layout.setSpacing(5)
        options_heading = QLabel("OTHER OPTIONS")
        options_heading.setObjectName("sectionTitle")
        options_layout.addWidget(options_heading)
        options_column = QVBoxLayout()
        options_column.setSpacing(3)
        self.option_checkboxes = {}
        option_names = [
            "Builder Base Visit",
            "Builder Base Attacks",
            "Spam Attack (Home Base)",
            "Spam Attack (Builder Base)",
            "Ranked Battle",
            "Request Troops",
            "Donate Troops",
            "Clan Capital Gold Collection",
            "Forced Attack (Star Bonus)",
        ]
        for option in option_names:
            checkbox = QCheckBox(option)
            checkbox.setObjectName("attackOption")
            if option == "Builder Base Visit":
                checkbox.setToolTip(
                    "Visit the Builder Base to collect resources"
                )
            elif option == "Builder Base Attacks":
                checkbox.setToolTip(
                    "Enable or disable attacks during a Builder Base visit."
                )
            elif option == "Spam Attack (Home Base)":
                checkbox.setToolTip(
                    "Continue Home Base attacks until Gold, Elixir, and Dark Elixir are confirmed full."
                )
            elif option == "Spam Attack (Builder Base)":
                checkbox.setToolTip(
                    "Continue Builder Base attacks until both Builder Base storages are confirmed full."
                )
            elif option == "Request Troops":
                checkbox.setChecked(True)
                checkbox.setToolTip(
                    "Check the clan request button before each attack."
                )
            elif option == "Donate Troops":
                checkbox.setToolTip(
                    "Donate available requested troops and spells before an attack."
                )
            elif option == "Clan Capital Gold Collection":
                checkbox.setChecked(True)
                checkbox.setToolTip(
                    "Collect available Clan Capital Forge gold after the village cycle."
                )
            elif option == "Forced Attack (Star Bonus)":
                checkbox.setToolTip(
                    "Allow Star Bonus attacks when resources are full."
                )
            self.option_checkboxes[option] = checkbox
            options_column.addWidget(checkbox)
        options_layout.addLayout(options_column)
        options_layout.addStretch(1)

        # Attack cycles remain a separate box beneath Scouting Criteria.
        cycles_group = QFrame()
        cycles_group.setObjectName("attackCyclesPanel")
        cycles_outer = QVBoxLayout(cycles_group)
        cycles_outer.setContentsMargins(10, 7, 10, 9)
        cycles_outer.setSpacing(6)

        cycles_heading = QLabel("ATTACK CYCLES")
        cycles_heading.setObjectName("sectionTitle")
        cycles_outer.addWidget(cycles_heading)

        cycles_grid_host = QWidget()
        cycles_layout = QGridLayout(cycles_grid_host)
        cycles_layout.setContentsMargins(0, 0, 0, 0)
        cycles_layout.setHorizontalSpacing(8)
        cycles_layout.setVerticalSpacing(5)

        village_heading = QLabel("VILLAGE")
        village_heading.setObjectName("cardHeading")
        minimum_heading = QLabel("MINIMUM")
        minimum_heading.setObjectName("cardHeading")
        minimum_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        maximum_heading = QLabel("MAXIMUM")
        maximum_heading.setObjectName("cardHeading")
        maximum_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cycles_layout.addWidget(village_heading, 0, 0)
        cycles_layout.addWidget(minimum_heading, 0, 1)
        cycles_layout.addWidget(maximum_heading, 0, 2)
        cycles_layout.setColumnStretch(0, 4)
        cycles_layout.setColumnStretch(1, 3)
        cycles_layout.setColumnStretch(2, 3)

        self._attack_range_inputs = {
            base: (
                self._number_input(MIN_CYCLE_ATTACKS, MAX_CYCLE_ATTACKS),
                self._number_input(MIN_CYCLE_ATTACKS, MAX_CYCLE_ATTACKS),
            )
            for base in ("home_village", "builder_base")
        }
        self.home_min, self.home_max = self._attack_range_inputs["home_village"]
        self.builder_min, self.builder_max = self._attack_range_inputs["builder_base"]
        for minimum, maximum in self._attack_range_inputs.values():
            minimum.setValue(DEFAULT_CYCLE_ATTACKS)
            maximum.setValue(DEFAULT_CYCLE_ATTACKS)

        home_base_row = self._base_row("home_base.png", "Home Base:")
        builder_base_row = self._base_row("builder_base.png", "Builder Base:")
        cycles_layout.addWidget(home_base_row, 1, 0)
        cycles_layout.addWidget(self.home_min, 1, 1)
        cycles_layout.addWidget(self.home_max, 1, 2)

        cycles_layout.addWidget(builder_base_row, 2, 0)
        cycles_layout.addWidget(self.builder_min, 2, 1)
        cycles_layout.addWidget(self.builder_max, 2, 2)
        cycles_outer.addWidget(cycles_grid_host)
        left_column.addWidget(cycles_group)

        settings_columns.addLayout(left_column, 6)
        settings_columns.addWidget(options_group, 5)
        layout.addLayout(settings_columns)

        layout.addStretch(1)
        scroll.setWidget(content)
        if self._state_store is not None:
            self._bind_account_settings()
        root.addWidget(scroll)

    def _bind_account_settings(self):
        self._loot_inputs = {
            "gold": self.min_gold, "elixir": self.min_elixir, "dark_elixir": self.min_dark_elixir,
        }
        self._saved_settings = None
        self._settings_editable = False
        self._bound_fields = [
            self.composition_combo, *self._loot_inputs.values(),
            *(self.option_checkboxes[label] for label in self._MODULE_CONTROLS),
            *(widget for pair in self._attack_range_inputs.values() for widget in pair),
        ]
        try:
            application = self._state_store.load_application_state()
            self._console_account = application["last_active_account"]
            shared = application["shared_settings"]
            self._preferred_account = shared.get("gui_edit_account", shared.get("gui_start_account"))
        except StateStoreError as exc:
            self.account_status_label.setText("PROFILE UNAVAILABLE")
            self.account_status_label.setToolTip(str(exc))
            for field in self._bound_fields:
                field.setEnabled(False)
            return

        self.refresh_profiles()
        self.account_combo.currentIndexChanged.connect(self._load_account_settings)
        self.account_combo.activated.connect(self._save_edit_account)

        self.composition_combo.activated.connect(
            lambda index: self._save_account_setting(
                "attack_profile", self._PROFILE_KEYS[self.composition_combo.itemText(index)],
            )
        )
        for resource, field in self._loot_inputs.items():
            field.setKeyboardTracking(False)
            field.valueChanged.connect(
                lambda value, resource=resource: self._save_account_setting(
                    "loot_thresholds", value, key=resource,
                )
            )
        for label, (module, inverted) in self._MODULE_CONTROLS.items():
            self.option_checkboxes[label].toggled.connect(
                lambda enabled, module=module, inverted=inverted: self._save_account_setting(
                    "modules", enabled != inverted, key=module,
                )
            )
        self.option_checkboxes["Spam Attack (Home Base)"].toggled.connect(
            self._update_attack_range_enabled
        )
        self.option_checkboxes["Spam Attack (Builder Base)"].toggled.connect(
            self._update_attack_range_enabled
        )
        self.option_checkboxes["Builder Base Visit"].toggled.connect(
            self._update_builder_base_controls
        )
        for base, (minimum, maximum) in self._attack_range_inputs.items():
            for field, edited_minimum in ((minimum, True), (maximum, False)):
                field.setKeyboardTracking(False)
                field.valueChanged.connect(
                    lambda _value, base=base, edited_minimum=edited_minimum:
                    self._save_attack_range(base, edited_minimum)
                )

    def refresh_profiles(self):
        if not hasattr(self, "_console_account"):
            return
        try:
            application = self._state_store.load_application_state()
        except StateStoreError as exc:
            self.account_status_label.setToolTip(str(exc))
            return
        count = editable_account_count(self._state_store, application)
        selected = self.account_combo.currentData() or self._preferred_account
        with QSignalBlocker(self.account_combo):
            self.account_combo.clear()
            for number, account_id in enumerate(ACCOUNT_IDS[:count], 1):
                self.account_combo.addItem(f"Account {number}", account_id)
            if self._console_account not in ACCOUNT_IDS and "gui_account_count" not in application["shared_settings"]:
                self.account_combo.addItem(self._console_account, self._console_account)
            index = self.account_combo.findData(selected)
            self.account_combo.setCurrentIndex(
                index if index >= 0 else max(0, self.account_combo.findData(self._console_account)),
            )
        self._load_account_settings()

    def _save_edit_account(self, index):
        account = self.account_combo.itemData(index)
        if account not in ACCOUNT_IDS:
            return
        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    return
                application["shared_settings"]["gui_edit_account"] = account
                self._state_store.save_application_state(application)
        except (OSError, RuntimeError, StateStoreError) as exc:
            self.account_status_label.setToolTip(str(exc))

    def _load_account_settings(self):
        account_id = self.account_combo.currentData()
        try:
            account = self._state_store.load_account_state(account_id)
        except StateStoreError as exc:
            self._saved_settings = None
            self._settings_editable = False
            self.account_status_label.setText("PROFILE UNAVAILABLE")
            self.account_status_label.setToolTip(str(exc))
            for field in self._bound_fields:
                field.setEnabled(False)
            return

        self.account_status_label.setText(
            "CONSOLE ACCOUNT" if account_id == self._console_account else "PROFILE"
        )
        self.account_status_label.setToolTip("Edits save to the selected profile while the console is stopped.")
        position = ACCOUNT_IDS.index(account_id) + 1 if account_id in ACCOUNT_IDS else None
        count = self.account_combo.count()
        self.account_position_label.setText(f"{position} of {count}" if position else f"— of {count}")
        for field in self._bound_fields:
            field.setEnabled(True)
        self._settings_editable = True
        self._saved_settings = account["settings"]
        self._show_account_settings()

    def _show_account_settings(self):
        settings = self._saved_settings
        with ExitStack() as stack:
            for field in self._bound_fields:
                stack.enter_context(QSignalBlocker(field))
            profile_label = next(
                label for label, key in self._PROFILE_KEYS.items() if key == settings["attack_profile"]
            )
            self.composition_combo.setCurrentText(profile_label)
            self._update_composition_display(profile_label)
            for resource, field in self._loot_inputs.items():
                field.setValue(settings["loot_thresholds"][resource])
            for label, (module, inverted) in self._MODULE_CONTROLS.items():
                self.option_checkboxes[label].setChecked(settings["modules"][module] != inverted)
            for base, (minimum, maximum) in self._attack_range_inputs.items():
                limits = settings["attack_ranges"][base]
                minimum.setValue(limits["min_attacks"])
                maximum.setValue(limits["max_attacks"])
        self._update_attack_range_enabled()
        self._update_builder_base_controls()

    def _update_builder_base_controls(self, *_):
        """Disable the attacks toggle when the entire Builder Base visit is off."""
        visit = self.option_checkboxes.get("Builder Base Visit")
        attacks = self.option_checkboxes.get("Builder Base Attacks")
        if visit is not None and attacks is not None:
            attacks.setEnabled(self._settings_editable and visit.isChecked())

    def _update_attack_range_enabled(self, *_):
        spam_by_base = {
            "home_village": "Spam Attack (Home Base)",
            "builder_base": "Spam Attack (Builder Base)",
        }
        for base, (minimum, maximum) in self._attack_range_inputs.items():
            enabled = (
                self._settings_editable
                and not self.option_checkboxes[spam_by_base[base]].isChecked()
            )
            minimum.setEnabled(enabled)
            maximum.setEnabled(enabled)

    def _save_attack_range(self, base, edited_minimum):
        minimum, maximum = (field.value() for field in self._attack_range_inputs[base])
        if edited_minimum:
            maximum = max(minimum, maximum)
        else:
            minimum = min(minimum, maximum)
        self._save_account_setting(
            "attack_ranges", {"min_attacks": minimum, "max_attacks": maximum}, key=base,
        )

    def _save_account_setting(self, section, value, *, key=None):
        if self._saved_settings is None:
            return
        try:
            with self._write_guard():
                application = self._state_store.load_application_state()
                account_id = self.account_combo.currentData()
                if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    raise StateStoreError("Stop the console bot before changing attack settings.")
                account = self._state_store.load_account_state(account_id)
                settings = account["settings"]
                if key is None:
                    settings[section] = value
                else:
                    settings[section][key] = value
                if section == "attack_profile":
                    settings["use_saved_attack_profile"] = True
                elif section == "loot_thresholds":
                    settings["use_saved_loot_thresholds"] = True
                self._state_store.save_account_state(account)
                self._saved_settings = settings
        except (OSError, RuntimeError, StateStoreError, ValueError) as exc:
            QMessageBox.warning(self, "Attack Settings", str(exc))
        self._show_account_settings()

    @staticmethod
    def _resource_icon(filename: str, accessible_name: str) -> QLabel:
        """Load a resource icon from gui/assets/icons without distorting it."""
        from pathlib import Path

        icon_path = Path(__file__).resolve().parents[1] / "assets" / "icons" / filename
        label = QLabel()
        label.setObjectName(f"resourceIcon_{filename.rsplit('.', 1)[0]}")
        label.setAccessibleName(accessible_name)
        label.setFixedSize(34, 34)
        # The shared QWidget rule paints a solid background on every widget.
        # Override it so the resource image's alpha channel stays transparent.
        label.setAutoFillBackground(False)
        label.setStyleSheet("background: transparent; border: none; padding: 0px;")

        pixmap = QPixmap(str(icon_path))
        if not pixmap.isNull():
            label.setPixmap(
                pixmap.scaled(
                    QSize(32, 32),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            label.setText("•")
            label.setToolTip(f"Missing resource icon: {icon_path}")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    @staticmethod
    def _base_row(filename: str, text: str) -> QWidget:
        """Pair a transparent village icon with its cycle row label."""
        from pathlib import Path

        icon_path = Path(__file__).resolve().parents[1] / "assets" / filename
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(5)

        icon = QLabel()
        asset_name = filename.rsplit(".", 1)[0]
        icon.setObjectName(f"baseIcon_{asset_name}")
        icon.setAccessibleName(text.rstrip(":"))
        icon.setFixedSize(36, 36)
        icon.setAutoFillBackground(False)
        icon.setStyleSheet("background: transparent; border: none; padding: 0px;")
        pixmap = QPixmap(str(icon_path))
        if not pixmap.isNull():
            # These converted PNGs preserve the source transparency and fit
            # into matched visual areas despite their different aspect ratios.
            display_size = 35 if asset_name == "builder_base" else 30
            icon.setPixmap(
                pixmap.scaled(
                    QSize(display_size, display_size),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            icon.setText("•")
            icon.setToolTip(f"Missing base icon: {icon_path}")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row_layout.addWidget(icon)

        label = QLabel(text)
        label.setObjectName("attackPanelLabel")
        row_layout.addWidget(label, 1)
        return row

    @staticmethod
    def _number_input(minimum: int, maximum: int) -> QSpinBox:
        field = QSpinBox()
        field.setRange(minimum, maximum)
        field.setGroupSeparatorShown(True)
        return field

    def _update_composition_display(self, composition: str) -> None:
        profile = self.COMPOSITION_PROFILES.get(
            composition,
            self.COMPOSITION_PROFILES["E-Drag"],
        )
        self.composition_description.setText(profile["description"])
        image_name = self._PROFILE_IMAGES.get(composition)
        if image_name:
            from pathlib import Path

            image_path = (
                Path(__file__).resolve().parents[1]
                / "assets"
                / "attack_strategy"
                / image_name
            )
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                self.strategy_image.setPixmap(
                    pixmap.scaled(
                        QSize(120, 120),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                self.strategy_image.setToolTip(
                    f"{composition} attack strategy illustration"
                )
                self.strategy_image.show()
                return

        self.strategy_image.clear()
        self.strategy_image.setToolTip("Strategy illustration is unavailable")
