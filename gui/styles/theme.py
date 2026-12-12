"""BoBot GUI shared visual theme."""

WORKER_ACCENTS = {
    2: ("#bca9f0", "#9b7fd5", "#58457e", "#665786"),
    3: ("#66dfc4", "#36bba2", "#186657", "#346f70"),
}


def worker_content_style(worker_number):
    if worker_number not in WORKER_ACCENTS:
        return ""
    text, border, selected, card_border = WORKER_ACCENTS[worker_number]
    return f"""
        QFrame#accountPanel, QFrame#controlPanel, QFrame#villagePanel,
        QFrame#startupControlPanel, QFrame#activityPanel,
        QFrame#attackAccountPanel, QFrame#attackStrategyPanel,
        QFrame#attackCriteriaPanel, QFrame#attackCyclesPanel,
        QFrame#attackOptionsPanel {{
            border-color: {border};
        }}
        QFrame#resourceCard, QFrame#infoCard, QFrame#accountCard, QFrame#panel,
        QLineEdit, QSpinBox, QComboBox, QTextEdit, QPlainTextEdit, QTableWidget {{
            border-color: {card_border};
            selection-background-color: {selected};
        }}
        QLabel#sectionTitle, QLabel#cardHeading, QLabel#status {{
            color: {text};
        }}
        QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{
            border-color: {border};
        }}
        QComboBox QAbstractItemView {{
            selection-background-color: {selected};
            border-color: {card_border};
        }}
        QCheckBox::indicator:checked {{
            background-color: {selected};
            border-color: {border};
        }}
    """


def worker_tab_style(worker_number, *, tint_inactive=False):
    if worker_number not in WORKER_ACCENTS:
        return ""
    text, border, selected, _ = WORKER_ACCENTS[worker_number]
    inactive = f"QTabBar::tab:!selected {{ color: {text}; }}" if tint_inactive else ""
    return inactive + f"""
        QTabBar::tab:selected {{
            background-color: {selected};
            border-color: {border};
            border-bottom-color: {text};
            color: {"#f0eaff" if worker_number == 2 else "#bcffef"};
        }}
    """


DARK_THEME = """
QMainWindow, QWidget {
    background-color: #0b1220;
    color: #e5edf8;
    font-family: "Segoe UI";
    font-size: 9pt;
}

QFrame#header, QFrame#panel, QFrame#infoCard,
QFrame#resourceCard, QFrame#accountCard {
    background-color: #111d30;
    border: 1px solid #294766;
    border-radius: 10px;
}

QFrame#attackAccountPanel, QFrame#attackStrategyPanel,
QFrame#attackCriteriaPanel, QFrame#attackCyclesPanel,
QFrame#attackOptionsPanel {
    background-color: #0b1e36;
    border: 2px solid #159bff;
    border-radius: 14px;
}

QFrame#attackStrategyPanel {
    background-color: #071b35;
}

QFrame#attackCriteriaPanel, QFrame#attackCyclesPanel,
QFrame#attackOptionsPanel {
    border-radius: 12px;
}

QLabel#brand {
    color: #f8fbff;
    font-size: 20pt;
    font-weight: 800;
}

QLabel#dashboardBanner {
    background-color: #040d20;
    border: 1px solid #294766;
    border-radius: 9px;
}

QLabel#compactResourceValue, QLabel#compactVillageValue {
    color: #e5edf8;
    background-color: transparent;
    font-size: 9pt;
    font-weight: 600;
    padding: 0;
}

QPushButton#emulatorSettingsButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1c5574, stop:1 #103750);
    border: 2px solid #63c9eb;
    border-radius: 11px;
    color: #e8f6ff;
    font-size: 12px;
    font-weight: 700;
    padding: 4px 8px;
}

QPushButton#emulatorSettingsButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #26799c, stop:1 #155071);
    border-color: #a5efff;
}

QPushButton#emulatorSettingsButton:focus {
    border: 2px solid #a4efff;
}

QPushButton#emulatorSettingsButton:pressed {
    background: #102333;
}

QPushButton#emulatorSettingsButton:disabled {
    background: #152335;
    border-color: #38617b;
    color: #859db3;
}

QLabel#subtitle {
    color: #69c8ff;
    font-size: 8pt;
    font-weight: 700;
}

QLabel#sectionTitle {
    color: #55c8ff;
    font-size: 12pt;
    font-weight: 700;
}

QLabel#cardHeading {
    color: #a9bfd9;
    font-size: 8pt;
    font-weight: 700;
}

QLabel#cardValue {
    color: #ffffff;
    font-size: 15pt;
    font-weight: 800;
}

QLabel#muted {
    color: #91a8c5;
}

QLabel#status {
    color: #55d6ff;
    font-weight: 700;
}

QTabWidget::pane {
    background-color: #0e1929;
    border: 1px solid #294766;
    border-radius: 8px;
    top: -1px;
}

QTabBar {
    background-color: #0b1220;
}

QTabBar::tab {
    background-color: #14243a;
    color: #b7c9df;
    padding: 5px 1px;
    margin: 1px 0px 2px 0px;
    border: 1px solid #203a5c;
    border-radius: 5px;
    font-family: "Segoe UI";
    font-size: 8pt;
    font-weight: 700;
}

QTabBar::tab:selected {
    background-color: #075985;
    color: #ffffff;
    border: 1px solid #38bdf8;
}

QTabBar::tab:hover:!selected {
    background-color: #1b3552;
    border-color: #3b6388;
}

QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #147ca8, stop:1 #075985);
    color: #f4fbff;
    border: 1px solid #32a9df;
    border-bottom: 2px solid #06496f;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 700;
}

QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #1998c8, stop:1 #0875a8);
    border-color: #72d4ff;
}

QPushButton:pressed {
    background: #06496f;
    border-color: #58bde9;
    border-bottom-width: 1px;
}

QPushButton:focus {
    border-color: #8be0ff;
}

QPushButton:disabled {
    background: #1c2b3d;
    color: #8193a8;
    border: 1px solid #344b63;
}

/* Keep Pause visually distinct from the shared polished action buttons. */
QPushButton#pauseButton {
    background-color: #075985;
    color: white;
    border: 1px solid #0ea5e9;
    border-radius: 7px;
    padding: 8px 12px;
    font-weight: 700;
}

QPushButton#pauseButton:hover {
    background-color: #0369a1;
}

QPushButton#pauseButton:pressed {
    background-color: #0c4a6e;
}

QPushButton#pauseButton:disabled {
    background-color: #26364a;
    color: #8293a8;
    border: 2px solid #3d4a59;
}

QPushButton#startButton {
    background-color: #087f5b;
    border: 1px solid #20c997;
}

QPushButton#stopButton {
    background-color: #991b1b;
    border: 1px solid #ef4444;
}

QPushButton#saveButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #10a77d, stop:1 #087451);
    border: 1px solid #49e3b2;
    border-bottom: 2px solid #05573f;
    border-radius: 8px;
}

QPushButton#saveButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #19c592, stop:1 #098b63);
    border-color: #87f3d1;
}

QLineEdit, QSpinBox, QComboBox, QTextEdit,
QPlainTextEdit, QTableWidget {
    background-color: #0a1422;
    color: #e5edf8;
    border: 1px solid #355574;
    border-radius: 6px;
    padding: 6px;
    selection-background-color: #075985;
}

QComboBox {
    background-color: #0d1a2b;
    color: #e5edf8;
    border: 1px solid #3b6388;
    border-radius: 6px;
    padding: 3px 28px 3px 9px;
    min-height: 25px;
    selection-background-color: #087fb0;
}

QComboBox:hover {
    background-color: #10243a;
    border-color: #4cb9ed;
}

QComboBox:focus, QComboBox:on {
    border: 1px solid #55c8ff;
}

QComboBox:disabled {
    background-color: #101a28;
    color: #8193a8;
    border-color: #2b3d52;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 23px;
    margin: 3px;
    border-left: 1px solid #294766;
    border-radius: 3px;
    background-color: #142b43;
}

QComboBox::drop-down:hover {
    background-color: #1b4261;
}

QComboBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #8ddcff;
}

QComboBox:disabled::down-arrow {
    border-top-color: #72869a;
}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus,
QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #38bdf8;
}

QComboBox#startupAccountCombo {
    padding: 2px 27px 2px 7px;
    min-height: 21px;
}

QComboBox QAbstractItemView {
    background-color: #0d1a2b;
    color: #e5edf8;
    selection-background-color: #087fb0;
    border: 1px solid #4b789c;
    border-radius: 7px;
    outline: 0;
    padding: 4px;
}

QComboBox QAbstractItemView::item {
    min-height: 25px;
    padding: 5px 9px;
    border-radius: 4px;
}

QComboBox QAbstractItemView::item:hover {
    background-color: #173954;
    color: #f3fbff;
}

QComboBox QAbstractItemView::item:selected {
    background-color: #087fb0;
    color: #ffffff;
}

QHeaderView::section {
    background-color: #172b43;
    color: #9edcff;
    padding: 7px;
    border: none;
    font-weight: 700;
}

QCheckBox {
    spacing: 8px;
    color: #d8e5f5;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #52708f;
    border-radius: 4px;
    background-color: #0a1422;
}

QCheckBox::indicator:checked {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
}

QScrollArea {
    border: none;
    background: transparent;
}

QScrollBar:vertical {
    background: #081525;
    width: 12px;
    margin: 3px 2px;
    border-radius: 6px;
}

QScrollBar::handle:vertical {
    background: #315474;
    min-height: 34px;
    border: 2px solid #081525;
    border-radius: 6px;
}

QScrollBar::handle:vertical:hover {
    background: #4c83a9;
}

QScrollBar::handle:vertical:pressed {
    background: #62b4d9;
}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {
    height: 0px;
    border: none;
}

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {
    background: transparent;
}

QScrollBar:horizontal {
    background: #081525;
    height: 12px;
    margin: 2px 3px;
    border-radius: 6px;
}

QScrollBar::handle:horizontal {
    background: #315474;
    min-width: 34px;
    border: 2px solid #081525;
    border-radius: 6px;
}

QScrollBar::handle:horizontal:hover {
    background: #4c83a9;
}

QScrollBar::handle:horizontal:pressed {
    background: #62b4d9;
}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal {
    width: 0px;
    border: none;
}

QScrollBar::add-page:horizontal,
QScrollBar::sub-page:horizontal {
    background: transparent;
}

/* Dashboard redesigned panels */
QFrame#controlPanel {
    background-color: #071b35;
    border: 2px solid #159bff;
    border-radius: 14px;
}

QFrame#villagePanel {
    background-color: #0b1e36;
    border: 2px solid #159bff;
    border-radius: 14px;
}

QFrame#emulatorVisibilityDivider {
    color: #355574;
    background-color: #355574;
    border: none;
    max-width: 1px;
}

QPushButton#emulatorVisibilityButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #174361, stop:1 #102d45);
    color: #e7f4ff;
    border: 1px solid #3c7899;
    border-radius: 8px;
    padding: 2px 5px;
    font-size: 8pt;
    font-weight: 700;
}

QPushButton#emulatorVisibilityButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #205c7c, stop:1 #16425f);
    border-color: #69b7d9;
}

QPushButton#emulatorVisibilityButton:pressed {
    background: #0b2639;
}

QPushButton#emulatorVisibilityButton:disabled {
    background-color: #26364a;
    color: #8293a8;
    border-color: #34465c;
}

QPushButton#resetSavedRunButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #76531f, stop:1 #533913);
    color: #fff4d2;
    border: 1px solid #d5a746;
    border-radius: 8px;
    padding: 2px 5px;
    font-size: 8pt;
    font-weight: 700;
}

QPushButton#resetSavedRunButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #966b24, stop:1 #704b16);
    border-color: #f4cf76;
}

QPushButton#resetSavedRunButton:pressed {
    background: #49320f;
    border-color: #d5a746;
}

QPushButton#resetSavedRunButton:disabled {
    background: #26364a;
    color: #8293a8;
    border-color: #34465c;
}

QFrame#activityPanel {
    background-color: #081a35;
    border: 2px solid #7562ff;
    border-radius: 14px;
}

QLabel#accountValue {
    color: #ffe34d;
    background-color: #102b4d;
    border: 1px solid #e5c52b;
    border-radius: 8px;
    padding: 5px;
    font-size: 10pt;
    font-weight: 800;
}

QPlainTextEdit#activityText {
    background-color: #06162c;
    color: #dcecff;
    border: 1px solid #5479b4;
    border-radius: 9px;
    padding: 8px;
    font-family: "Consolas";
    font-size: 9pt;
}

QPushButton#startButton {
    background-color: #00a83b;
    color: #ffffff;
    border: 2px solid #35ed72;
    border-radius: 11px;
    padding: 10px 4px;
    font-size: 11pt;
    font-weight: 900;
}

QPushButton#startButton:hover {
    background-color: #08c94c;
}

QPushButton#stopButton {
    background-color: #c51e25;
    color: #ffffff;
    border: 2px solid #ff5555;
    border-radius: 11px;
    padding: 10px 4px;
    font-size: 11pt;
    font-weight: 900;
}

QPushButton#stopButton:hover {
    background-color: #e32c35;
}

QPushButton#startButton:disabled,
QPushButton#pauseButton:disabled,
QPushButton#stopButton:disabled {
    background-color: #253140;
    color: #8996a6;
    border: 2px solid #3d4a59;
}

QPushButton#logControlButton {
    background: #10263b;
    color: #f0f7ff;
    border: 1px solid #426783;
    border-radius: 9px;
    padding: 2px 5px;
    font-size: 8pt;
    font-weight: 700;
}

QPushButton#logControlButton:hover {
    background: #173550;
    border-color: #6aa3c5;
}

QPushButton#logControlButton:checked {
    background: #075779;
    border: 1px solid #45c8f2;
    color: #ffffff;
}

QPushButton#logControlButton[logAction="autoScroll"]:checked {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #087d9b, stop:1 #07566e);
    border-color: #58d6ec;
}

QPushButton#logControlButton[logAction="clear"] {
    background: #332733;
    border-color: #745565;
    color: #f4e8ed;
}

QPushButton#logControlButton[logAction="clear"]:hover {
    background: #51313c;
    border-color: #c77e8b;
}

QPushButton#logControlButton[logAction="copy"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #167da7, stop:1 #0b557d);
    border-color: #4dc5ec;
}

QPushButton#logControlButton[logAction="copy"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #229ec8, stop:1 #0d6c98);
    border-color: #a0e8ff;
}

QPushButton#logControlButton:pressed {
    background: #0a1b2c;
    border-color: #8adcf5;
}

QPushButton#logControlButton:disabled {
    background: #1a2633;
    border-color: #344657;
    color: #8191a2;
}


/* Dashboard redesign: compact account and control row */
QFrame#accountPanel {
    background-color: #0b1e36;
    border: 2px solid #159bff;
    border-radius: 12px;
}

/* Resource values sized for large loot amounts */
QLabel#resourceValue {
    color: #ffffff;
    font-family: "Segoe UI";
    font-size: 10pt;
    font-weight: 800;
    padding: 2px 0px;
}

QLabel#resourceIcon, QLabel#statusIcon {
    font-family: "Segoe UI Emoji";
    font-size: 14pt;
    font-weight: 700;
}

QLabel#statusIndicator {
    font-size: 21pt;
    font-weight: 900;
}

QFrame#resourceCard, QFrame#infoCard {
    background-color: #10243d;
    border: 1px solid #315779;
    border-radius: 8px;
}

QFrame#resourceCard {
    min-width: 0px;
}

QFrame#villagePanel {
    background-color: #0b1e36;
    border: 2px solid #159bff;
    border-radius: 12px;
}

QLabel#cardHeading {
    font-size: 7.5pt;
    font-weight: 700;
}

QLabel#cardValue {
    font-size: 12pt;
    font-weight: 800;
}

QPushButton#startButton, QPushButton#stopButton {
    min-width: 0px;
    font-size: 10pt;
    font-weight: 800;
}

QTabBar::tab {
    font-family: "Segoe UI";
    font-size: 8pt;
    font-weight: 700;
    padding: 5px 1px;
}
/* BoBot reference-inspired Dashboard spacing */
QFrame#resourceCard, QFrame#infoCard {
    background-color: #0c1b30;
    border: 1px solid #355779;
    border-radius: 11px;
}

QLabel#resourceValue {
    color: #ffffff;
    background-color: #07162a;
    border-radius: 6px;
    padding: 7px 2px;
    font-family: "Segoe UI";
    font-size: 11pt;
    font-weight: 800;
}

QLabel#cardHeading {
    color: #e4efff;
    font-size: 8pt;
    font-weight: 800;
}

QFrame#accountPanel, QFrame#controlPanel {
    border-radius: 14px;
}

QFrame#villagePanel {
    border-radius: 15px;
}

QFrame#startupControlPanel {
    background-color: #091a2b;
    border: 1px solid #315779;
    border-radius: 10px;
}

QFrame#workerSettingsHeader {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #102c48, stop:1 #0b1c30);
    border: 1px solid #28618a;
    border-left: 3px solid #27b7ed;
    border-radius: 10px;
}

QGroupBox#workerEventsGroup, QGroupBox#workerCycleGroup {
    background-color: #0b1727;
    border: 1px solid #294766;
    border-radius: 10px;
    margin-top: 12px;
    padding-top: 3px;
    color: #56caff;
    font-size: 9pt;
    font-weight: 800;
}

QGroupBox#workerEventsGroup::title, QGroupBox#workerCycleGroup::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #56caff;
}

QGroupBox#workerEventsGroup QCheckBox {
    spacing: 8px;
    color: #dceaff;
}

QGroupBox#workerEventsGroup QCheckBox:disabled {
    color: #61758a;
}

QGroupBox#workerEventsGroup QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border: 1px solid #4e7594;
    border-radius: 4px;
    background: #0c1a2b;
}

QGroupBox#workerEventsGroup QCheckBox::indicator:checked {
    background: #0789bc;
    border-color: #39c5f5;
}

QGroupBox#workerEventsGroup QCheckBox::indicator:disabled {
    background: #16202d;
    border-color: #2b3d52;
}

QLabel#sectionTitle {
    font-size: 13pt;
    font-weight: 800;
}

QPushButton#startButton, QPushButton#stopButton {
    min-height: 46px;
    font-size: 12pt;
    font-weight: 900;
}
/* Build 0026 three-worker selector row — BoBot dark blue / cyan theme */
QTabBar#workerTabBar {
    background-color: #07162a;
    qproperty-expanding: true;
    border: none;
}

/* Inactive workers stay visibly subdued. */
QTabBar#workerTabBar::tab {
    background-color: #0d1d32;
    color: #91abc7;
    min-height: 26px;
    padding: 5px 8px;
    margin: 0px 2px 3px 2px;
    border: 1px solid #254663;
    border-bottom: 2px solid #254663;
    border-radius: 3px;
    font-family: "Segoe UI";
    font-size: 9pt;
    font-weight: 800;
}

/* Selected worker gets a brighter cyan fill and strong lower accent. */
QTabBar#workerTabBar::tab:selected {
    background-color: #087eaa;
    color: #ffffff;
    border: 1px solid #43d8ff;
    border-bottom: 4px solid #22d3ee;
}

/* Hover is distinct from both the selected and idle states. */
QTabBar#workerTabBar::tab:hover:!selected {
    background-color: #193957;
    color: #e8f7ff;
    border: 1px solid #3b9bd8;
    border-bottom: 3px solid #38bdf8;
}
"""

