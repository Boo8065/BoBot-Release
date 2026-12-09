"""BoBot modular PySide6 GUI entry point.

Loads the console account's attack ranges through the shared state store.
"""

import sys
from functools import partial
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from core.account_rotation import replace_account_profiles
from core.emulator_instances import scan_emulator_instances
from core.runtime_environment import create_runtime_environment
from core.state_store import StateStore
from core.worker_storage import migrate_worker_one, worker_root, worker_session
from gui.main_window import BoBotMainWindow
from runners.run_gui_worker import scan_worker_roster


def main():
    app = QApplication(sys.argv)

    icon_path = Path(__file__).resolve().parent / "assets" / "bobot_simple_icon.svg"
    app_icon = QIcon(str(icon_path))
    app.setWindowIcon(app_icon)

    project = Path(__file__).resolve().parents[1]
    runtime = create_runtime_environment(project)
    try:
        settings = migrate_worker_one(project)
    except (OSError, RuntimeError) as exc:
        QMessageBox.critical(None, "BoBot", str(exc))
        return 1
    stores = [StateStore(worker_root(project, worker) / "profiles") for worker in (1, 2, 3)]

    def apply_replacement(worker, serial, roster, expected_names):
        with worker_session(project, int(worker), serial):
            return replace_account_profiles(stores[int(worker) - 1], roster, expected_names)

    window = BoBotMainWindow(
        state_store=settings,
        worker_stores=stores,
        scan_instances=partial(scan_emulator_instances, runtime.adb_path),
        launch_assigned_emulator=True,
        profile_replacement=(stores, partial(scan_worker_roster, project), apply_replacement),
    )
    window.setWindowIcon(app_icon)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
