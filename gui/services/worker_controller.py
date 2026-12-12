"""Connect existing Dashboard buttons to a single console worker process."""

import json
import sys
from html import escape
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal
from PySide6.QtWidgets import QMessageBox

from core.state.account_rotation import ACCOUNT_IDS
from core.state.state_store import StateStoreError


_STATUS_PREFIX = "BOBOT_DASHBOARD_STATUS "
_ROSTER_SYNC_PREFIX = "BOBOT_ACCOUNT_ROSTER_SYNC"


class DashboardWorkerController(QObject):
    finished = Signal()
    account_readings = Signal(str, dict)
    roster_synced = Signal()

    def __init__(self, dashboards, state_store, parent, *, resolve_device=None, worker_number=None):
        super().__init__(parent)
        self._dashboards = dashboards
        self._store = state_store
        self._resolve_device = resolve_device
        self._worker_number = worker_number
        self._dashboard = None
        self._pending_output = b""
        self._assigned_workers = None
        self._farming_ready = False
        self._pause_requested = False
        self._stopping = False
        self._process = QProcess(self)
        self._process.setInputChannelMode(QProcess.InputChannelMode.ManagedInputChannel)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.started.connect(self._started)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._process_error)
        self._process.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        for dashboard in dashboards:
            dashboard.start_button.clicked.connect(lambda _checked=False, tab=dashboard: self.start(tab))
            dashboard.pause_button.clicked.connect(lambda _checked=False, tab=dashboard: self.pause(tab))
            dashboard.stop_button.clicked.connect(lambda _checked=False, tab=dashboard: self.stop(tab))
            dashboard.start_button.setToolTip("Start the console workflow on the selected emulator.")
            dashboard.pause_button.setToolTip("Pause at the next safe boundary, or resume.")
            dashboard.stop_button.setToolTip("Stop the worker and save the current checkpoint.")
        self._update_buttons()

    @property
    def is_active(self):
        return self._dashboard is not None

    def set_assigned_workers(self, assignments):
        self._assigned_workers = assignments
        self._update_buttons()

    def _update_buttons(self):
        for dashboard in self._dashboards:
            active = dashboard is self._dashboard
            assigned = self._assigned_workers is None or str(dashboard.worker_number) in self._assigned_workers
            dashboard.start_button.setEnabled(assigned and not self.is_active)
            dashboard.start_account_combo.setEnabled(not self.is_active)
            dashboard.reset_saved_run_button.setEnabled(
                dashboard._state_store is not None and not self.is_active
            )
            if self._resolve_device is None:
                dashboard.emulator_combo.setEnabled(not self.is_active)
            dashboard.pause_button.setEnabled(active and self._farming_ready and not self._stopping)
            dashboard.stop_button.setEnabled(active and not self._stopping)
            dashboard.pause_button.setText("RESUME" if active and self._pause_requested else "PAUSE")

    def start(self, dashboard):
        if self.is_active:
            return
        serial = None if self._resolve_device is not None else dashboard.emulator_combo.currentData()
        if serial is None and self._resolve_device is None:
            QMessageBox.warning(self.parent(), "Start BoBot", "Select an emulator on this Dashboard first.")
            return
        try:
            application = self._store.load_application_state()
        except StateStoreError as exc:
            QMessageBox.warning(self.parent(), "Start BoBot", str(exc))
            return
        if self._worker_number is None and application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
            QMessageBox.warning(self.parent(), "Start BoBot", "Stop the existing console session first.")
            return

        account = dashboard.start_account_combo.currentData()
        if account is None:
            QMessageBox.warning(self.parent(), "Start BoBot", "Choose an account in the Dashboard first.")
            return
        if self._resolve_device is not None:
            try:
                serial = self._resolve_device(dashboard.worker_number)
            except (OSError, RuntimeError) as exc:
                QMessageBox.warning(self.parent(), "Start BoBot", str(exc))
                return
        instance = serial if isinstance(serial, dict) else None
        target = instance["name"] if instance else serial
        approval = QMessageBox.question(
            self.parent(), "Start live gameplay",
            f"<p>Start Worker {dashboard.worker_number} on <b>{escape(target)}</b> "
            f"and switch to <b>{escape(account)}</b>, the startup account selected on this Dashboard?</p>",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if approval != QMessageBox.StandardButton.Yes:
            return

        self._dashboard = dashboard
        self._pending_output = b""
        self._farming_ready = False
        self._pause_requested = False
        self._stopping = False
        self._update_buttons()
        dashboard.show_farming_status(None, {})
        dashboard.activity_log.append_message(f"Starting Worker {dashboard.worker_number} on {target}.")
        environment = QProcessEnvironment.systemEnvironment()
        for key, value in {
            "BOBOT_ENABLE_DEVICE_INTERACTION": "1",
            "BOBOT_ENABLE_LIVE_DEPLOYMENT": "1",
            "BOBOT_ENABLE_BATTLE_MONITOR": "1",
            "BOBOT_HUD_VERIFY_ONLY": "0",
            "BOBOT_STARTUP_ONLY": "0",
            "BOBOT_ATTACK_PROFILE": "dragon",
            "PYTHONIOENCODING": "utf-8",
        }.items():
            environment.insert(key, value)
        self._process.setProcessEnvironment(environment)
        interpreter = Path(sys.executable)
        if sys.platform == "win32":
            windowless = interpreter.with_name("pythonw.exe")
            if windowless.is_file():
                interpreter = windowless
        arguments = ["-u", "-m", "runners.run_gui_worker"]
        if self._worker_number is not None:
            arguments.extend(("--worker", str(self._worker_number)))
        arguments.extend(("--instance", instance["identity"]) if instance else ("--device", serial))
        arguments.extend(("--account", account))
        self._process.start(str(interpreter), arguments)

    def pause(self, dashboard):
        if dashboard is not self._dashboard or not self._farming_ready or self._stopping:
            return
        self._pause_requested = not self._pause_requested
        if self._process.state() == QProcess.ProcessState.Running:
            self._process.write(b"PAUSE\n" if self._pause_requested else b"RESUME\n")
        dashboard.activity_log.append_message(
            "Pause requested. Waiting for a safe boundary."
            if self._pause_requested else "Resume requested."
        )
        self._update_buttons()

    def stop(self, dashboard=None):
        if not self.is_active or self._stopping:
            return
        if dashboard is not None and dashboard is not self._dashboard:
            return
        self._stopping = True
        self._dashboard.activity_log.append_message("Stop requested. Waiting for the worker to finish.")
        if self._process.state() == QProcess.ProcessState.Running:
            self._process.write(b"STOP\n")
        self._update_buttons()

    def _started(self):
        if self._stopping:
            self._process.write(b"STOP\n")
        elif self._pause_requested:
            self._process.write(b"PAUSE\n")

    def _read_output(self):
        chunk = bytes(self._process.readAllStandardOutput())
        if self._dashboard is None:
            return
        *lines, self._pending_output = (self._pending_output + chunk).split(b"\n")
        for line in lines:
            message = line.decode("utf-8", errors="replace").rstrip("\r")
            if message.startswith(_STATUS_PREFIX):
                self._show_farming_status(message[len(_STATUS_PREFIX):])
            elif message == _ROSTER_SYNC_PREFIX:
                self.roster_synced.emit()
            else:
                if "[RECOVERY] Dashboard paused:" in message:
                    self._farming_ready = True
                    self._pause_requested = True
                    self._update_buttons()
                self._dashboard.activity_log.append_message(message)

    def _show_farming_status(self, payload):
        try:
            status = json.loads(payload)
        except ValueError:
            return
        if not isinstance(status, dict) or not isinstance(status.get("resources"), dict):
            return
        account = status.get("account")
        if account is None:
            self._dashboard.show_farming_status(None, {})
        elif account in ACCOUNT_IDS:
            if not self._farming_ready:
                self._farming_ready = True
                self._update_buttons()
            if isinstance(status.get("village"), dict):
                self._dashboard.show_village_status(status["village"])
                self.account_readings.emit(account, {"village": status["village"]})
                return
            label = f"Account {ACCOUNT_IDS.index(account) + 1}"
            self._dashboard.show_farming_status(label, status["resources"])
            if status["resources"]:
                self.account_readings.emit(account, {"resources": status["resources"]})

    def _finished(self, exit_code, exit_status):
        if self._dashboard is None:
            return
        self._read_output()
        if self._pending_output:
            self._dashboard.activity_log.append_message(self._pending_output.decode("utf-8", errors="replace"))
        if exit_status == QProcess.ExitStatus.CrashExit:
            message = f"Worker process crashed (exit code {exit_code})."
        else:
            message = "Worker stopped." if exit_code == 0 else f"Worker exited with code {exit_code}."
        self._dashboard.activity_log.append_message(message)
        self._dashboard.show_farming_status(None, {})
        self._dashboard = None
        self._farming_ready = False
        self._pause_requested = False
        self._stopping = False
        self._update_buttons()
        self.finished.emit()

    def _process_error(self, error):
        if self._dashboard is not None:
            self._dashboard.activity_log.append_message(self._process.errorString())
            if error == QProcess.ProcessError.FailedToStart:
                self._finished(1, None)
