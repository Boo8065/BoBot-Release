"""BoBot Build tab — visual upgrade configuration only."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


class BuildTab(QWidget):
    """Account-specific building, research, and other upgrade settings."""

    def __init__(self, parent=None):
        super().__init__(parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(10)

        heading = QLabel("BUILD MANAGEMENT")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        description = QLabel(
            "Configure construction and upgrade preferences independently "
            "for each account. No upgrades are executed in this visual stage."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)

        # Account selection
        account_group = QGroupBox("ACCOUNT CONFIGURATION")
        account_form = QFormLayout(account_group)

        self.account_combo = QComboBox()
        self.account_combo.addItem("Select registered account")

        account_form.addRow("Account:", self.account_combo)
        layout.addWidget(account_group)

        # Global build toggle within this account's build configuration
        self.auto_upgrade_checkbox = QCheckBox("Enable Auto Upgrade")
        layout.addWidget(self.auto_upgrade_checkbox)

        # Three main build sections
        self.sections = QTabWidget()
        self.sections.addTab(self._create_buildings_section(), "Buildings")
        self.sections.addTab(self._create_research_section(), "Research")
        self.sections.addTab(self._create_other_upgrades_section(), "Other Upgrades")

        layout.addWidget(self.sections)

        self.save_button = QPushButton("SAVE BUILD SETTINGS")
        self.save_button.setObjectName("saveButton")
        self.save_button.setMinimumHeight(42)
        self.save_button.setToolTip("Visual placeholder — not connected")
        layout.addWidget(self.save_button)

        layout.addStretch()
        scroll.setWidget(content)
        root.addWidget(scroll)

    @staticmethod
    def _number_input(minimum: int = 0, maximum: int = 2_000_000_000):
        field = QSpinBox()
        field.setRange(minimum, maximum)
        field.setGroupSeparatorShown(True)
        return field

    def _create_buildings_section(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # Building mode
        mode_group = QGroupBox("BUILD MODE")
        mode_form = QFormLayout(mode_group)

        self.build_mode_combo = QComboBox()
        self.build_mode_combo.addItems([
            "Auto (Recommended)",
            "Priority List",
            "Custom Selection",
        ])
        mode_form.addRow("Upgrade Mode:", self.build_mode_combo)

        layout.addWidget(mode_group)

        # Builder selection
        builder_group = QGroupBox("BUILDER SELECTION")
        builder_layout = QVBoxLayout(builder_group)

        self.builder_checkboxes = {}

        for number in range(1, 7):
            label = f"Builder {number}"
            if number == 5:
                label += " (B.O.B.)"

            checkbox = QCheckBox(label)
            self.builder_checkboxes[number] = checkbox
            builder_layout.addWidget(checkbox)

        layout.addWidget(builder_group)

        # Upgrade conditions
        conditions_group = QGroupBox("UPGRADE CONDITIONS")
        conditions_layout = QVBoxLayout(conditions_group)

        self.reserve_resources_checkbox = QCheckBox(
            "Keep minimum resources reserved for attacks"
        )
        self.free_builder_checkbox = QCheckBox(
            "Only upgrade when a builder is free"
        )

        conditions_layout.addWidget(self.reserve_resources_checkbox)
        conditions_layout.addWidget(self.free_builder_checkbox)

        reserve_form = QFormLayout()
        self.reserve_gold = self._number_input()
        self.reserve_elixir = self._number_input()
        self.reserve_dark_elixir = self._number_input()

        reserve_form.addRow("Gold Reserve:", self.reserve_gold)
        reserve_form.addRow("Elixir Reserve:", self.reserve_elixir)
        reserve_form.addRow("Dark Elixir Reserve:", self.reserve_dark_elixir)

        conditions_layout.addLayout(reserve_form)
        layout.addWidget(conditions_group)

        # Building priority table
        priority_group = QGroupBox("BUILDING UPGRADE PRIORITY")
        priority_layout = QVBoxLayout(priority_group)

        self.building_table = QTableWidget(0, 4)
        self.building_table.setHorizontalHeaderLabels([
            "Building Name",
            "Current Level",
            "Target Level",
            "Upgrade Priority",
        ])
        self.building_table.setAlternatingRowColors(True)
        self.building_table.horizontalHeader().setStretchLastSection(True)

        priority_layout.addWidget(self.building_table)
        layout.addWidget(priority_group)

        # Status
        status_group = QGroupBox("BUILD STATUS")
        status_grid = QGridLayout(status_group)

        self.build_status_labels = {}

        status_items = [
            "Available Builders",
            "Gold",
            "Elixir",
            "Dark Elixir",
            "Next Scheduled Upgrade",
        ]

        for index, name in enumerate(status_items):
            value = QLabel("Not Available")
            value.setObjectName("status")
            self.build_status_labels[name] = value

            row = index // 2
            column = (index % 2) * 2

            status_grid.addWidget(QLabel(name + ":"), row, column)
            status_grid.addWidget(value, row, column + 1)

        layout.addWidget(status_group)
        layout.addStretch()

        return page

    def _create_research_section(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        heading = QLabel("LABORATORY RESEARCH")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        self.research_enabled_checkbox = QCheckBox(
            "Enable Laboratory Research Preferences"
        )
        layout.addWidget(self.research_enabled_checkbox)

        mode_group = QGroupBox("RESEARCH MODE")
        mode_form = QFormLayout(mode_group)

        self.research_mode_combo = QComboBox()
        self.research_mode_combo.addItems([
            "Auto (Recommended)",
            "Priority List",
            "Custom Selection",
        ])

        mode_form.addRow("Research Mode:", self.research_mode_combo)
        layout.addWidget(mode_group)

        priority_group = QGroupBox("RESEARCH PRIORITY")
        priority_layout = QVBoxLayout(priority_group)

        self.research_table = QTableWidget(0, 3)
        self.research_table.setHorizontalHeaderLabels([
            "Research Item",
            "Current Level",
            "Target Level",
        ])
        self.research_table.setAlternatingRowColors(True)
        self.research_table.horizontalHeader().setStretchLastSection(True)

        priority_layout.addWidget(self.research_table)
        layout.addWidget(priority_group)

        note = QLabel(
            "Research availability and upgrade details will be populated "
            "when account data and research automation are integrated."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        layout.addStretch()
        return page

    def _create_other_upgrades_section(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        heading = QLabel("OTHER UPGRADES")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)

        description = QLabel(
            "Select the upgrade categories to include in this account's "
            "future build configuration."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)

        categories_group = QGroupBox("UPGRADE CATEGORIES")
        categories_layout = QVBoxLayout(categories_group)

        self.other_upgrade_checkboxes = {}

        categories = [
            "Heroes",
            "Pets",
            "Equipment",
            "Walls",
            "Traps",
            "Other Village Upgrades",
        ]

        for category in categories:
            checkbox = QCheckBox(category)
            self.other_upgrade_checkboxes[category] = checkbox
            categories_layout.addWidget(checkbox)

        layout.addWidget(categories_group)
        layout.addStretch()

        return page
