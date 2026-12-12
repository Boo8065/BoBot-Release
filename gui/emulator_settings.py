"""Shared MEmu and LDPlayer assignment dialog."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from core.state.account_rotation import ACCOUNT_IDS
from core.state.state_store import StateStoreError


WORKERS = ("1", "2", "3")
_VENDOR_ICONS = {"MEmu": "memu_icon.png", "LDPlayer": "ldplayer_icon.png"}


def worker_instances(application):
    assignments = application["shared_settings"].get("worker_instances", {})
    if not isinstance(assignments, dict) or any(
        worker not in WORKERS or not isinstance(item, dict)
        or not isinstance(item.get("identity"), str) or not item["identity"]
        or not isinstance(item.get("name"), str) or not item["name"]
        for worker, item in assignments.items()
    ):
        raise StateStoreError("Saved emulator assignments could not be read.")
    if len({item["identity"] for item in assignments.values()}) != len(assignments):
        raise StateStoreError("Multiple workers are assigned to the same emulator instance.")
    return assignments


def scan_folders(application):
    folders = application["shared_settings"].get("emulator_scan_folders", [])
    if not isinstance(folders, list) or not all(isinstance(folder, str) for folder in folders):
        raise StateStoreError("Saved emulator folders could not be read.")
    return folders


class WorkerAssignmentDialog(QDialog):
    def __init__(self, instance, choices, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Assign Emulator")
        self.setWindowIcon(parent.windowIcon())
        self.setFixedWidth(360)
        self.setStyleSheet("""
            QDialog { background: #080f1d; color: #e7f2ff; }
            QLabel { color: #dbeaff; }
            QLabel#dialogTitle { color: #43c9ff; font-size: 15px; font-weight: 700; }
            QLabel#muted { color: #8faaca; }
            QFrame#emulatorSummary {
                background: #101d30; border: 1px solid #203c5b; border-radius: 9px;
            }
            QComboBox { min-height: 34px; }
            QPushButton { min-height: 32px; min-width: 88px; border-radius: 8px; }
            QPushButton#assignButton {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #10a77d,stop:1 #087451);
                border: 1px solid #49e3b2; border-bottom: 2px solid #05573f;
            }
            QPushButton#assignButton:hover {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #19c592,stop:1 #098b63);
                border-color: #87f3d1;
            }
        """)
        self.worker_combo = QComboBox()
        for worker in choices:
            self.worker_combo.addItem(f"Worker {worker}", worker)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        title = QLabel("Choose a worker")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        summary = QFrame()
        summary.setObjectName("emulatorSummary")
        summary_layout = QHBoxLayout(summary)
        summary_layout.setContentsMargins(11, 9, 11, 9)
        summary_layout.setSpacing(10)
        icon = QLabel()
        icon.setPixmap(parent._vendor_icons[instance.vendor])
        icon.setToolTip(instance.vendor)
        summary_layout.addWidget(icon)
        names = QVBoxLayout()
        names.setContentsMargins(0, 0, 0, 0)
        names.setSpacing(2)
        name = QLabel(instance.name)
        name.setStyleSheet("font-weight: 700;")
        names.addWidget(name)
        detail = QLabel(f"{instance.vendor} · {instance.serial}" if instance.serial else instance.vendor)
        detail.setObjectName("muted")
        names.addWidget(detail)
        summary_layout.addLayout(names, 1)
        layout.addWidget(summary)

        prompt = QLabel("Assign this emulator to")
        prompt.setStyleSheet("font-weight: 600;")
        layout.addWidget(prompt)
        layout.addWidget(self.worker_combo)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        assign = QPushButton("Assign")
        assign.setObjectName("assignButton")
        assign.setDefault(True)
        cancel.clicked.connect(self.reject)
        assign.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(assign)
        layout.addLayout(buttons)

    def selected_worker(self):
        return self.worker_combo.currentData()


class EmulatorSettings(QDialog):
    def __init__(self, store, scan, worker_active, update_dashboards, parent, *,
                 profile_replacement=None, worker_write_guards=None,
                 shared_write_guard=nullcontext):
        super().__init__(parent)
        self.setWindowTitle("Emulator Settings")
        self.setWindowIcon(parent.emulator_settings_button.icon())
        self.resize(590, 610)
        self.setStyleSheet("""
            QDialog { background: #080f1d; color: #e7f2ff; }
            QLabel { color: #dbeaff; }
            QLabel#sectionTitle {
                color: #43c9ff; font-size: 13px; font-weight: 700;
                padding: 2px 0 4px 0;
            }
            QFrame#sectionPanel {
                background: #0b1526; border: 1px solid #1d4264; border-radius: 10px;
            }
            QFrame#instanceRow {
                background: #101d30; border: 1px solid #203c5b; border-radius: 8px;
            }
            QLabel#instanceName { color: #f0f7ff; font-weight: 650; }
            QLabel#instanceDetail { color: #8ea9c4; font-size: 10px; }
            QLabel#onlineStatus {
                color: #67e8ad; background: #10352f; border: 1px solid #286b58;
                border-radius: 9px; padding: 3px 8px; font-weight: 700;
            }
            QLabel#offlineStatus {
                color: #f4c16d; background: #352a19; border: 1px solid #6c5128;
                border-radius: 9px; padding: 3px 8px; font-weight: 700;
            }
            QLabel#adbStatus {
                color: #ff9d9d; background: #3a2029; border: 1px solid #7d3745;
                border-radius: 9px; padding: 3px 8px; font-weight: 700;
            }
            QPushButton { min-height: 30px; padding: 2px 12px; border-radius: 8px; }
            QPushButton#scanButton {
                min-height: 38px; font-size: 12px; font-weight: 700;
                border: 1px solid #4cc8f5; border-bottom: 2px solid #083959;
                border-radius: 9px;
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1979a8,stop:1 #0b4c79);
                color: #f4fbff;
            }
            QPushButton#scanButton:hover {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #229dd1,stop:1 #0d6d9f);
                border-color: #a0e8ff;
            }
        """)
        self._store = store
        self._scan = scan
        self._worker_active = worker_active
        self._update_dashboards = update_dashboards
        self._instances = ()
        self._profile_replacement = profile_replacement
        self._worker_write_guards = worker_write_guards or [nullcontext] * len(WORKERS)
        self._shared_write_guard = shared_write_guard
        self._replacement = None
        assets = Path(__file__).with_name("assets")
        self._vendor_icons = {
            vendor: QPixmap(str(assets / filename)).scaled(
                24, 24, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            )
            for vendor, filename in _VENDOR_ICONS.items()
        }
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._timer = QTimer(self, interval=80)
        self._timer.timeout.connect(self._finish_scan)
        self.finished.connect(self._dispose_scan)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        assignments_panel = QFrame()
        assignments_panel.setObjectName("sectionPanel")
        assignments_layout = QVBoxLayout(assignments_panel)
        assignments_layout.setContentsMargins(12, 9, 12, 10)
        assignments_layout.setSpacing(5)
        assignments_title = QLabel("WORKER ASSIGNMENTS")
        assignments_title.setObjectName("sectionTitle")
        assignments_layout.addWidget(assignments_title)
        self.assignments_grid = QGridLayout()
        self.assignments_grid.setContentsMargins(0, 0, 0, 0)
        self.assignments_grid.setHorizontalSpacing(10)
        self.assignments_grid.setVerticalSpacing(5)
        self.assignments_grid.setColumnStretch(1, 1)
        assignments_layout.addLayout(self.assignments_grid)
        layout.addWidget(assignments_panel)

        guide_panel = QFrame()
        guide_panel.setObjectName("sectionPanel")
        guide_layout = QVBoxLayout(guide_panel)
        guide_layout.setContentsMargins(12, 9, 12, 10)
        guide_layout.setSpacing(5)
        guide_title = QLabel("GUIDE TO LOAD PROFILES")
        guide_title.setObjectName("sectionTitle")
        guide_layout.addWidget(guide_title)
        guide_steps = QLabel(
            "1. Click Scan to find your emulator instances.\n"
            "2. Click Assign… beside an online instance and choose a worker.\n"
            "3. Open that emulator and launch Clash of Clans to the Home Village.\n"
            "4. Click Load Profiles… beside the assigned worker."
        )
        guide_steps.setWordWrap(True)
        guide_steps.setStyleSheet("color: #d2e3f5; line-height: 1.3;")
        guide_layout.addWidget(guide_steps)
        guide_note = QLabel("Loading profiles is optional. You can start the worker without loading them.")
        guide_note.setWordWrap(True)
        guide_note.setStyleSheet("color: #8faaca; font-style: italic;")
        guide_layout.addWidget(guide_note)
        layout.addWidget(guide_panel)

        self.scan_button = QPushButton("Scan")
        self.scan_button.setObjectName("scanButton")
        layout.addWidget(self.scan_button)

        instances_panel = QFrame()
        instances_panel.setObjectName("sectionPanel")
        instances_layout = QVBoxLayout(instances_panel)
        instances_layout.setContentsMargins(12, 9, 12, 10)
        instances_layout.setSpacing(6)
        instances_title = QLabel("DETECTED INSTANCES")
        instances_title.setObjectName("sectionTitle")
        instances_layout.addWidget(instances_title)
        self.message = QLabel()
        self.message.setStyleSheet("color: #91b6d8; padding: 1px 3px;")
        self.message.setWordWrap(True)
        instances_layout.addWidget(self.message)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        content = QWidget()
        content.setStyleSheet("background: transparent;")
        self.instances_grid = QVBoxLayout(content)
        self.instances_grid.setContentsMargins(2, 2, 4, 2)
        self.instances_grid.setSpacing(6)
        scroll.setWidget(content)
        instances_layout.addWidget(scroll, 1)
        layout.addWidget(instances_panel, 1)
        self.scan_button.clicked.connect(self.start_scan)
        self._render()
        self.start_scan()

    def _dispose_scan(self):
        self._timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _editable_state(self):
        state = self._store.load_application_state()
        if self._worker_active() or state["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
            raise StateStoreError("Stop the running bot before changing emulator settings.")
        return state

    def start_scan(self):
        if self._future is not None:
            return
        try:
            folders = scan_folders(self._store.load_application_state())
        except StateStoreError as exc:
            self.message.setText(str(exc))
            return
        self.scan_button.setEnabled(False)
        self.message.setText("Scanning for MEmu and LDPlayer instances…")
        self._future = self._executor.submit(self._scan, folders)
        self._timer.start()

    def _finish_scan(self):
        if not self._future.done():
            return
        self._timer.stop()
        replacement, self._replacement = self._replacement, None
        try:
            result = self._future.result()
            if replacement is None:
                self._instances, notices = result
                self.message.setText("\n".join(notices) or (
                    "" if self._instances else "No MEmu or LDPlayer instances were found in the detected locations."
                ))
                self._update_dashboards(self._instances)
            else:
                self._confirm_replacement(*replacement, result)
        except (OSError, RuntimeError, ValueError) as exc:
            self.message.setText(str(exc))
        finally:
            self._future = None
            self.scan_button.setEnabled(True)
        self._render()

    def _render(self):
        for grid in (self.assignments_grid, self.instances_grid):
            while grid.count():
                item = grid.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
        try:
            assignments = worker_instances(self._store.load_application_state())
        except StateStoreError as exc:
            self.message.setText(str(exc))
            return
        editable = not self._worker_active() and self._future is None
        live = {instance.identity: instance for instance in self._instances}
        owners = {item["identity"]: worker for worker, item in assignments.items()}
        for row, worker in enumerate(WORKERS):
            item = assignments.get(worker)
            worker_label = QLabel(f"Worker {worker}")
            worker_label.setStyleSheet("color: #43c9ff; font-weight: 700;")
            self.assignments_grid.addWidget(worker_label, row, 0)
            if item is None:
                unassigned = QLabel("Unassigned")
                unassigned.setStyleSheet("color: #8398b2;")
                self.assignments_grid.addWidget(unassigned, row, 1)
                continue
            instance = live.get(item["identity"])
            assigned_name = QLabel(instance.name if instance else item["name"])
            assigned_name.setStyleSheet("color: #f0f7ff; font-weight: 600;")
            self.assignments_grid.addWidget(assigned_name, row, 1)
            locked = QLabel("LOCKED")
            locked.setStyleSheet(
                "color: #67e8ad; background: #10352f; border: 1px solid #286b58; "
                "border-radius: 8px; padding: 2px 7px; font-size: 10px; font-weight: 700;"
            )
            self.assignments_grid.addWidget(locked, row, 2)
            release = QPushButton("Release")
            release.setEnabled(editable)
            release.clicked.connect(lambda _checked=False, key=worker: self._change(key))
            self.assignments_grid.addWidget(release, row, 3)
            if self._profile_replacement is not None:
                replace = QPushButton("Load Profiles…")
                replace.setToolTip("Scan the open game and load this worker’s account roster.")
                replace.setEnabled(bool(editable and instance and instance.online and instance.serial))
                replace.clicked.connect(lambda _checked=False, key=worker, device=instance:
                                        self._start_replacement(key, device))
                self.assignments_grid.addWidget(replace, row, 4)

        for row, instance in enumerate(sorted(self._instances, key=lambda item: (item.vendor, item.name.casefold()))):
            card = QFrame()
            card.setObjectName("instanceRow")
            card_layout = QHBoxLayout(card)
            card_layout.setContentsMargins(10, 7, 9, 7)
            card_layout.setSpacing(9)
            icon = QLabel()
            icon.setPixmap(self._vendor_icons[instance.vendor])
            icon.setAccessibleName(instance.vendor)
            icon.setToolTip(instance.vendor)
            card_layout.addWidget(icon)
            text_layout = QVBoxLayout()
            text_layout.setContentsMargins(0, 0, 0, 0)
            text_layout.setSpacing(1)
            label = QLabel(instance.name)
            label.setObjectName("instanceName")
            if instance.serial:
                label.setToolTip(instance.serial)
            text_layout.addWidget(label)
            detail = QLabel(instance.serial or instance.vendor)
            detail.setObjectName("instanceDetail")
            text_layout.addWidget(detail)
            card_layout.addLayout(text_layout, 1)
            status = "Online" if instance.online else ("ADB unavailable" if instance.running else "Offline")
            status_label = QLabel(status)
            status_label.setObjectName(
                "onlineStatus" if instance.online else "adbStatus" if instance.running else "offlineStatus"
            )
            card_layout.addWidget(status_label)
            owner = owners.get(instance.identity)
            if owner:
                owner_label = QLabel(f"Worker {owner}")
                owner_label.setStyleSheet("color: #c6a5ff; font-weight: 650; padding: 0 4px;")
                card_layout.addWidget(owner_label)
            else:
                assign = QPushButton("Assign…")
                assign.setEnabled(editable and len(assignments) < len(WORKERS))
                assign.clicked.connect(lambda _checked=False, item=instance: self._assign(item))
                card_layout.addWidget(assign)
            self.instances_grid.addWidget(card)

    def _start_replacement(self, worker, instance):
        if self._future is not None:
            return
        try:
            assignment = worker_instances(self._editable_state()).get(worker)
            if not assignment or assignment["identity"] != instance.identity:
                raise StateStoreError("The emulator assignment changed. Scan again.")
            if sum(item.serial == instance.serial for item in self._instances) != 1:
                raise StateStoreError("Multiple instances report the same ADB address.")
            stores, scan, _apply = self._profile_replacement
            store = stores[int(worker) - 1]
            names = {slot: store.load_account_state(slot).get("village_name") for slot in ACCOUNT_IDS}
        except (OSError, StateStoreError) as exc:
            self.message.setText(str(exc))
            return
        self._replacement = worker, instance, names
        self.message.setText("Reading the Switch ID roster. Clash of Clans must be open at Home Village.")
        self.scan_button.setEnabled(False)
        self._future = self._executor.submit(scan, worker, instance.serial)
        self._render()
        self._timer.start()

    def _confirm_replacement(self, worker, instance, names, roster):
        rows = "\n".join(
            f"Account {index}   {names[slot] or 'Empty'}  →  {roster.get(slot, 'Empty')}"
            for index, slot in enumerate(ACCOUNT_IDS, 1)
        )
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Load Profiles")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"Load Worker {worker} profiles from {instance.name}?\n\n{rows}")
        dialog.setInformativeText(
            "Slot settings are kept. Changed villages lose saved progress and profile data. "
            "Replacement is permanent and creates no backup."
        )
        confirm = dialog.addButton("Load Profiles", QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        if dialog.clickedButton() != confirm:
            self.message.setText("Loading profiles canceled.")
            return
        assignment = worker_instances(self._editable_state()).get(worker)
        if not assignment or assignment["identity"] != instance.identity:
            raise StateStoreError("The emulator assignment changed. Scan again.")
        _stores, _scan, apply = self._profile_replacement
        changed = apply(worker, instance.serial, roster, names)
        self.message.setText(f"Loaded profiles for {len(changed)} changed Worker {worker} slots."
                             if changed else f"Worker {worker} already has this roster.")

    def _assign(self, instance):
        try:
            assigned = worker_instances(self._editable_state())
        except StateStoreError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        choices = [f"Worker {worker}" for worker in WORKERS if worker not in assigned]
        if choices:
            dialog = WorkerAssignmentDialog(instance, [choice.split()[-1] for choice in choices], self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._change(dialog.selected_worker(), instance)

    def _change(self, worker, instance=None):
        try:
            guard = self._worker_write_guards[int(worker) - 1]
            with guard():
                with self._shared_write_guard():
                    state = self._editable_state()
                    assignments = worker_instances(state).copy()
                    if instance is None:
                        assignments.pop(worker, None)
                    else:
                        if worker in assignments or any(item["identity"] == instance.identity for item in assignments.values()):
                            raise StateStoreError("Release the existing assignment before changing it.")
                        assignments[worker] = {"identity": instance.identity, "name": instance.name}
                    state["shared_settings"]["worker_instances"] = assignments
                    self._store.save_application_state(state)
            self._update_dashboards(self._instances)
            self._render()
        except (OSError, RuntimeError, StateStoreError) as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
