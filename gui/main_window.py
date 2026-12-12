"""BoBot Build 0026 modular PySide6 main window.

Three visual worker selectors sit above the six approved navigation tabs.
Each worker has an independent Dashboard and emulator selection.
"""

from contextlib import nullcontext
from pathlib import Path
from functools import partial

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QStackedWidget,
    QMessageBox,
)

from version import PROJECT_NAME, VERSION, BUILD_ID
from core.state.account_rotation import ACCOUNT_IDS
from core.state.state_models import new_account_state
from core.state.state_store import StateStoreError

from gui.emulator_settings import EmulatorSettings, scan_folders, worker_instances
from gui.services.emulator_window_visibility import (
    get_emulator_window_visible,
    set_emulator_window_visible,
)
from gui.services.worker_controller import DashboardWorkerController
from gui.styles.theme import DARK_THEME, worker_content_style, worker_tab_style
from gui.tabs.dashboard import DashboardTab, DashboardBanner
from gui.tabs.attack_settings import AttackSettingsTab
from gui.tabs.accounts import AccountsTab
from gui.tabs.build import BuildTab
from gui.tabs.worker_settings import WorkerSettingsTab
from gui.tabs.reserved import ReservedTab


class CompactTabBar(QTabBar):
    """Compact navigation for the six approved tabs."""

    def tabSizeHint(self, index):
        base_size = super().tabSizeHint(index)
        return QSize(99, base_size.height())


class WorkerTabBar(QTabBar):
    """Three equal-width visual worker selectors."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("workerTabBar")
        self.setExpanding(True)
        self.setDrawBase(False)
        self.setMovable(False)
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)

        for number in range(1, 4):
            self.addTab(f"Worker {number}")


class BoBotMainWindow(QMainWindow):
    """Main window with three worker dashboards and six navigation tabs."""

    WORKER_COUNT = 3

    def __init__(self, parent=None, *, state_store=None, discover_emulators=None, scan_instances=None,
                 worker_stores=None, profile_replacement=None, launch_assigned_emulator=False,
                 worker_write_guards=None, shared_write_guard=nullcontext):
        super().__init__(parent)
        self._state_store = state_store
        self._scan_instances = scan_instances
        self._profile_replacement = profile_replacement

        self.setWindowTitle(f"{PROJECT_NAME} | v{VERSION} | Build {BUILD_ID}")

        # Preserve the current resizable window behavior.
        self.resize(600, 800)
        self.setMinimumSize(520, 650)

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # BoBot branding banner.
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(74)

        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(8, 5, 8, 5)
        header_layout.setSpacing(9)

        banner_path = (
            Path(__file__).resolve().parent
            / "assets"
            / "bobot_compact_banner.png"
        )

        self.banner_label = DashboardBanner(banner_path)
        self.banner_label.setObjectName("dashboardBanner")

        if self.banner_label._source_pixmap.isNull():
            self.banner_label.setText(
                f"{PROJECT_NAME} | CLASH OF CLANS AUTOMATION"
            )

        header_layout.addWidget(self.banner_label, 1)
        self.emulator_settings_button = QPushButton("  Emulator Settings")
        self.emulator_settings_button.setObjectName("emulatorSettingsButton")
        self.emulator_settings_button.setFixedSize(166, 54)
        self.emulator_settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        android_icon = banner_path.with_name("android_robot_head.webp")
        self.emulator_settings_button.setIcon(QIcon(str(android_icon)))
        self.emulator_settings_button.setIconSize(QSize(24, 24))
        self.emulator_settings_button.setAccessibleName("Emulator Settings")
        self.emulator_settings_button.setEnabled(state_store is not None and scan_instances is not None)
        self.emulator_settings_button.clicked.connect(self._show_emulator_settings)
        header_layout.addWidget(self.emulator_settings_button, 0, Qt.AlignmentFlag.AlignVCenter)
        root_layout.addWidget(header)

        # Worker selector stays between the banner and main navigation.
        self.worker_tabs = WorkerTabBar()
        root_layout.addWidget(self.worker_tabs)

        # Six approved navigation tabs.
        self.tabs = QTabWidget()
        self.tabs.setTabBar(CompactTabBar())
        self.tabs.setObjectName("mainTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setIconSize(QSize(14, 14))
        self.tabs.setMovable(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)

        # Three separate visual dashboards, one for each worker selector.
        stores = worker_stores or [state_store] * self.WORKER_COUNT
        self._worker_stores = stores
        write_guards = worker_write_guards or [nullcontext] * len(stores)
        self._worker_write_guards = write_guards
        self._shared_write_guard = shared_write_guard
        self.dashboard_tabs = [
            DashboardTab(
                worker_number=number, state_store=store,
                write_guard=write_guards[number - 1] if number <= len(write_guards) else nullcontext,
                discover_emulators=discover_emulators,
                managed_emulator=scan_instances is not None,
                log_path=store.profiles_root.parent / "bot.log" if worker_stores is not None else None,
                set_emulator_visibility=(
                    lambda worker: self._toggle_emulator_visibility(worker)
                ) if scan_instances is not None else None,
            )
            for number, store in enumerate(stores, 1)
        ]

        self.dashboard_stack = QStackedWidget()
        for dashboard in self.dashboard_tabs:
            self.dashboard_stack.addWidget(dashboard)

        # Keep dashboard_tab as a compatibility reference to Bot 1.
        self.dashboard_tab = self.dashboard_tabs[0]

        profile_stores = stores if worker_stores is not None else stores[:1]
        profile_write_guards = worker_write_guards or [nullcontext] * len(profile_stores)
        self._worker_views = []
        for store, write_guard in zip(profile_stores, profile_write_guards):
            attack = AttackSettingsTab(state_store=store, write_guard=write_guard)
            accounts = AccountsTab(state_store=store, write_guard=write_guard)
            build = BuildTab()
            build.account_combo.setModel(attack.account_combo.model())
            build.account_combo.setCurrentIndex(attack.account_combo.currentIndex())
            attack.account_combo.currentIndexChanged.connect(build.account_combo.setCurrentIndex)
            accounts.account_count_changed.connect(partial(self._refresh_attack_profiles, attack, build))
            self._worker_views.append((attack, accounts, build))
        self.attack_settings_tab, self.accounts_tab, self.build_tab = self._worker_views[0]
        self.worker_settings_tab = WorkerSettingsTab(
            reset_all_cycles=self._reset_all_cycles_for_selected_worker
        )
        self.reserved_tab = ReservedTab()

        self.tabs.addTab(self.dashboard_stack, "Dashboard")
        self._profile_stacks = []
        for index, name in enumerate(("Attack Settings", "Accounts", "Build")):
            if worker_stores is None:
                self.tabs.addTab(self._worker_views[0][index], name)
                continue
            stack = QStackedWidget()
            for views in self._worker_views:
                stack.addWidget(views[index])
            self.tabs.addTab(stack, name)
            self._profile_stacks.append(stack)
        self.tabs.addTab(self.worker_settings_tab, "Worker Setting")
        self.tabs.addTab(self.reserved_tab, "Reserved")

        root_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        # Selecting a worker changes the Dashboard view.
        self.worker_tabs.currentChanged.connect(
            self.dashboard_stack.setCurrentIndex
        )
        self.worker_tabs.currentChanged.connect(self._apply_worker_tab_accent)
        if worker_stores is not None:
            self.worker_tabs.currentChanged.connect(self._select_worker_views)
        self.worker_tabs.currentChanged.connect(self._show_worker_events)
        self._show_worker_events(self.worker_tabs.currentIndex())

        self.setStyleSheet(DARK_THEME)
        self._close_after_worker = False
        self._worker = None
        self._controllers = []
        if state_store is not None and (discover_emulators is not None or scan_instances is not None):
            resolver = self._resolve_worker_device if scan_instances is not None else None
            if launch_assigned_emulator:
                resolver = self._assigned_worker_instance
            if worker_stores is None:
                self._connect_worker(self.dashboard_tabs, state_store, self.accounts_tab, resolver)
            else:
                for dashboard, store, views in zip(self.dashboard_tabs, stores, self._worker_views):
                    self._connect_worker([dashboard], store, views[1], resolver, dashboard.worker_number)
            self._worker = self._controllers[0]
        if state_store is not None:
            self.tabs.currentChanged.connect(self._refresh_account_tabs)
        if scan_instances is not None and state_store is not None:
            self._refresh_worker_emulators(None)

    def _connect_worker(self, dashboards, store, accounts, resolver, worker_number=None):
        controller = DashboardWorkerController(
            dashboards, store, self, resolve_device=resolver, worker_number=worker_number,
        )
        self._controllers.append(controller)
        controller.finished.connect(accounts.clear_live_readings)
        controller.roster_synced.connect(accounts.refresh_profiles)
        controller.finished.connect(lambda: self._worker_finished(dashboards))
        controller.account_readings.connect(accounts.show_live_readings)

    def _select_worker_views(self, index):
        self.attack_settings_tab, self.accounts_tab, self.build_tab = self._worker_views[index]
        for stack in self._profile_stacks:
            stack.setCurrentIndex(index)
        self._refresh_account_tabs(self.tabs.currentIndex())

    def _show_worker_events(self, index):
        stores, guards = self._worker_stores, self._worker_write_guards
        self.worker_settings_tab.show_worker(
            index + 1,
            stores[index] if index < len(stores) else None,
            guards[index] if index < len(guards) else nullcontext,
        )

    def _reset_all_cycles_for_selected_worker(self):
        """Reset saved cycle progress for every registered account on this worker."""
        index = self.worker_tabs.currentIndex()
        worker_number = index + 1
        store = self._worker_stores[index] if index < len(self._worker_stores) else None
        if store is None:
            QMessageBox.warning(self, "Reset All Account Cycles", "No profile store is available for this worker.")
            return

        controller = next(
            (item for item in self._controllers if item._worker_number == worker_number),
            None,
        )
        if controller is not None and controller.is_active:
            QMessageBox.warning(
                self, "Reset All Account Cycles", f"Stop Worker {worker_number} before resetting its account cycles."
            )
            return

        try:
            application = store.load_application_state()
            if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                raise StateStoreError(f"Stop Worker {worker_number} before resetting its account cycles.")

            registered = []
            for account_id in ACCOUNT_IDS:
                account_state = store.load_account_state(account_id)
                reference = store.profiles_root / account_id / "switch_home_name.png"
                if account_state.get("village_name") is None and not reference.is_file():
                    continue
                defaults = new_account_state(account_id)
                account_state["cycle_progress"] = defaults["cycle_progress"]
                account_state["builder_base"] = defaults["builder_base"]
                account_state["last_operation"] = defaults["last_operation"]
                registered.append(account_state)
            if not registered:
                QMessageBox.information(
                    self, "Reset All Account Cycles", f"Worker {worker_number} has no registered accounts to reset."
                )
                return
        except (OSError, StateStoreError, ValueError) as exc:
            QMessageBox.warning(self, "Reset All Account Cycles", str(exc))
            return

        answer = QMessageBox.question(
            self,
            "Reset All Account Cycles",
            f"Reset saved Home Village and Builder Base cycle progress for all {len(registered)} registered account(s) "
            f"in Worker {worker_number}?\n\nAccount identity and attack settings will be kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            guard = self._worker_write_guards[index] if index < len(self._worker_write_guards) else nullcontext
            with guard():
                application = store.load_application_state()
                if application["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                    raise StateStoreError(f"Stop Worker {worker_number} before resetting its account cycles.")
                for account_state in registered:
                    latest = store.load_account_state(account_state["account_id"])
                    latest["cycle_progress"] = account_state["cycle_progress"]
                    latest["builder_base"] = account_state["builder_base"]
                    latest["last_operation"] = account_state["last_operation"]
                    store.save_account_state(latest)
        except (OSError, RuntimeError, StateStoreError, ValueError) as exc:
            QMessageBox.warning(self, "Reset All Account Cycles", str(exc))
            return

        self.dashboard_tabs[index].activity_log.append_message(
            f"Reset saved cycle progress for all {len(registered)} registered accounts in Worker {worker_number}."
        )

    def _apply_worker_tab_accent(self, index):
        worker = index + 1
        self.worker_tabs.setStyleSheet(worker_tab_style(worker))
        self.tabs.tabBar().setStyleSheet(worker_tab_style(worker, tint_inactive=True))
        self.tabs.setStyleSheet(worker_content_style(worker))

    def _show_emulator_settings(self):
        dialog = EmulatorSettings(
            self._state_store, self._scan_instances, lambda: any(c.is_active for c in self._controllers),
            self._refresh_worker_emulators, self, profile_replacement=self._profile_replacement,
            worker_write_guards=self._worker_write_guards,
            shared_write_guard=self._shared_write_guard,
        )
        dialog.exec()
        dialog.deleteLater()
        for dashboard in self.dashboard_tabs:
            dashboard.refresh_start_accounts()
        self._refresh_account_tabs(self.tabs.currentIndex())

    def _refresh_worker_emulators(self, instances):
        try:
            assignments = worker_instances(self._state_store.load_application_state())
        except StateStoreError as exc:
            for controller in self._controllers:
                controller.set_assigned_workers(())
            for dashboard in self.dashboard_tabs:
                dashboard.show_assigned_emulator("Assignment unavailable", str(exc))
            return
        for controller in self._controllers:
            controller.set_assigned_workers(assignments)
        by_id = {instance.identity: instance for instance in instances or ()}
        for dashboard in self.dashboard_tabs:
            item = assignments.get(str(dashboard.worker_number))
            instance = by_id.get(item["identity"]) if item else None
            if instance is not None:
                status = "Online" if instance.online else "Offline"
                dashboard.show_assigned_emulator(f"{instance.name} · {status}", instance.serial or status)
                visible = get_emulator_window_visible(instance)
                if visible is not None:
                    dashboard.show_emulator_visibility_action(visible)
            else:
                label = "Unassigned"
                if item is not None:
                    status = "Not scanned" if instances is None else "Not found"
                    label = f"{item['name']} · {status}"
                dashboard.show_assigned_emulator(label, "Open Emulator Settings to scan.")
            dashboard.set_emulator_visibility_enabled(item is not None)

    def _toggle_emulator_visibility(self, worker_number):
        dashboard = self.dashboard_tabs[int(worker_number) - 1]
        try:
            state = self._state_store.load_application_state()
            assignment = worker_instances(state).get(str(worker_number))
            if assignment is None:
                raise StateStoreError("Assign an emulator to this worker first.")
            instances, notices = self._scan_instances(scan_folders(state))
            instance = next(
                (item for item in instances if item.identity == assignment["identity"]),
                None,
            )
            if instance is None:
                raise StateStoreError(f"{assignment['name']} was not found. Scan in Emulator Settings.")
            visible = get_emulator_window_visible(instance)
            if visible is None:
                detail = f" {notices[0]}" if notices else ""
                raise StateStoreError(f"Could not find the {assignment['name']} window.{detail}")
            new_visibility = not visible
            changed = set_emulator_window_visible(instance, new_visibility)
            if changed:
                dashboard.show_emulator_visibility_action(new_visibility)
                action = "shown" if new_visibility else "hidden"
                dashboard.activity_log.append_message(
                    f"Worker {worker_number} emulator window {action}."
                )
        except (OSError, RuntimeError, StateStoreError) as exc:
            dashboard.activity_log.append_message(f"Emulator window control failed: {exc}")

    def _assigned_worker_instance(self, worker_number):
        assignment = worker_instances(self._state_store.load_application_state()).get(str(worker_number))
        if assignment is None:
            raise StateStoreError("Assign this worker an instance in Emulator Settings first.")
        return assignment

    def _resolve_worker_device(self, worker_number):
        assignment = self._assigned_worker_instance(worker_number)
        state = self._state_store.load_application_state()
        instances, notices = self._scan_instances(scan_folders(state))
        self._refresh_worker_emulators(instances)
        match = next((item for item in instances if item.identity == assignment["identity"]), None)
        if match is None:
            raise StateStoreError(f"{assignment['name']} was not found. Scan in Emulator Settings.")
        if not match.online or not match.serial:
            detail = f" {notices[0]}" if notices else ""
            raise StateStoreError(f"{match.name} is not online in ADB.{detail}")
        if sum(item.serial == match.serial for item in instances) != 1:
            raise StateStoreError("Multiple instances report the same ADB address.")
        return match.serial

    def _refresh_account_tabs(self, index):
        tab = self.tabs.widget(index)
        if tab in self._profile_stacks:
            tab = tab.currentWidget()
        if tab in (self.attack_settings_tab, self.build_tab):
            self._refresh_attack_profiles(self.attack_settings_tab, self.build_tab)
        elif tab == self.accounts_tab:
            self.accounts_tab.refresh_profiles()
        elif tab == self.worker_settings_tab:
            self.worker_settings_tab.refresh_events()

    @staticmethod
    def _refresh_attack_profiles(attack, build):
        attack.refresh_profiles()
        build.account_combo.setCurrentIndex(attack.account_combo.currentIndex())

    def closeEvent(self, event):
        active = [controller for controller in self._controllers if controller.is_active]
        if active:
            self._close_after_worker = True
            for controller in active:
                controller.stop()
            event.ignore()
            return
        super().closeEvent(event)

    def _worker_finished(self, dashboards):
        for dashboard in dashboards:
            dashboard.refresh_start_accounts()
        self._refresh_account_tabs(self.tabs.currentIndex())
        if self._close_after_worker and not any(controller.is_active for controller in self._controllers):
            self.close()
