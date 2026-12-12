"""Run one console worker and accept Dashboard commands over stdin."""

import argparse
import faulthandler
import importlib
import json
import logging
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from threading import Event, Thread

from core.state.account_rotation import ACCOUNT_IDS, verified_roster_names
from core.device.device_io import run_adb_command
from core.device.device_safety import DEVICE_INTERACTION_ENV, require_device_interaction_enabled
from core.device.emulator_discovery import (
    is_local_emulator_serial,
    list_connected_emulators,
)
from core.device.emulator_instances import (
    scan_emulator_instances,
    wait_for_assigned_emulator,
)
from core.screenshot.memu_switch_capture import capture_memu_switch_frame
from core.runtime.runtime_environment import create_runtime_environment
from core.state.state_store import StateStore
from core.state.worker_storage import local_lock, migrate_worker_one, worker_root, worker_session


def ensure_multitouch_helper(project, adb_path, device):
    remote_path = "/data/local/tmp/mt.jar"
    read_check = ("shell", "test", "-r", remote_path)
    try:
        run_adb_command(adb_path, device, *read_check, timeout=5)
        return
    except RuntimeError:
        pass

    bundled_jar = project / "dependencies" / "adb-multitouch-upstream" / "mt.jar"
    if not bundled_jar.is_file():
        raise RuntimeError(f"Bundled multitouch helper is missing: {bundled_jar}")
    print(f"Installing the bundled multitouch helper on {device}.", flush=True)
    try:
        run_adb_command(adb_path, device, "push", str(bundled_jar), remote_path)
        run_adb_command(adb_path, device, *read_check, timeout=5)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not install or verify the multitouch helper on {device}: {exc}") from exc


def receive_commands(read, shutdown, pause):
    pending = b""
    try:
        while not shutdown.is_set():
            chunk = read()
            if not chunk:
                logging.warning("[DASHBOARD CONTROL] The GUI command pipe closed.")
                return
            pending += chunk
            while b"\n" in pending:
                command, pending = pending.split(b"\n", 1)
                if command == b"STOP":
                    return
                if command == b"PAUSE":
                    pause.set()
                elif command == b"RESUME":
                    pause.clear()
            if len(pending) > 128:
                logging.warning("[DASHBOARD CONTROL] The GUI sent an oversized command.")
                return
    except OSError:
        logging.exception("[DASHBOARD CONTROL] Could not read the GUI command pipe.")
    finally:
        shutdown.set()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--device")
    target.add_argument("--instance")
    parser.add_argument("--worker", type=int, choices=(1, 2, 3), default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--account", choices=ACCOUNT_IDS)
    mode.add_argument("--scan-roster", action="store_true")
    args = parser.parse_args()
    require_device_interaction_enabled("Dashboard worker")

    project = Path(__file__).resolve().parents[1]
    if args.device and not is_local_emulator_serial(args.device):
        raise RuntimeError("Invalid emulator selection.")
    if args.scan_roster and args.instance:
        parser.error("--scan-roster requires --device")
    if not StateStore(project / "shared").application_state_path.exists() or (
        project / f"worker_{args.worker}"
    ).exists():
        migrate_worker_one(project)
    if args.scan_roster:
        with worker_session(project, args.worker, args.device):
            print(json.dumps(scan_roster(project, args.worker, args.device)), flush=True)
            return 0
    # On Windows, NumPy's native initialization can block while a different
    # thread is waiting on a blocking CRT read from the Dashboard's stdin pipe.
    importlib.import_module("cv2")
    shutdown, pause = Event(), Event()
    Thread(
        target=receive_commands,
        args=(lambda: os.read(sys.stdin.fileno(), 256), shutdown, pause),
        daemon=True,
    ).start()
    if args.instance:
        with local_lock(project, f"worker_{args.worker}"):
            settings = StateStore(project / "shared").load_application_state()["shared_settings"]
            assignments = settings.get("worker_instances", {})
            assigned = assignments.get(str(args.worker), {})
            if assigned.get("identity") != args.instance:
                raise RuntimeError("The emulator assignment changed. Start the worker again.")
            folders = settings.get("emulator_scan_folders", [])
            runtime = create_runtime_environment(project)
            try:
                instance = wait_for_assigned_emulator(runtime.adb_path, args.instance, folders, shutdown)
            except (OSError, RuntimeError) as exc:
                if shutdown.is_set():
                    return 0
                print(f"[EMULATOR STARTUP] {exc}", flush=True)
                return 1
            if instance is None or shutdown.is_set():
                return 0
            args.device = instance.serial
            with local_lock(project, "adb_" + args.device.replace(":", "_")):
                window_tag = instance.window_tag if instance.vendor == "MEmu" else None
                return run_worker(
                    project, args, shutdown, pause, memu_window_tag=window_tag, emulator_vendor=instance.vendor,
                )
    with worker_session(project, args.worker, args.device):
        return run_worker(project, args, shutdown, pause)


def scan_roster(project, worker, device):
    from core.screenshot.screenshot_capture import capture_screenshot_frame
    from vision.home_village.home_village_verification import verify_home_village
    from workflows.account.account_switching import AccountSwitcher

    directory = worker_root(project, worker)
    runtime = create_runtime_environment(project, device_id=device, worker_dir=directory)
    if device not in list_connected_emulators(runtime.adb_path):
        raise RuntimeError(f"{device} is no longer connected.")

    def capture(_label, timeout_seconds=10):
        return capture_screenshot_frame(runtime.adb_path, device, timeout_seconds)

    def verify_home(timeout_seconds=None):
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        result = verify_home_village(
            str(runtime.adb_path), device, runtime.screenshots_dir,
            **({"timeout_seconds": min(10.0, timeout_seconds)} if timeout_seconds is not None else {}),
            on_log=lambda line: print(line, file=sys.stderr),
            capture_frame_fn=lambda timeout: capture(
                "roster_home",
                timeout_seconds=min(timeout, max(0.001, deadline - time.monotonic()))
                if deadline is not None else timeout,
            ),
        )
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Home Village verification exceeded the account verification deadline.")
        if result.state != "HOME_VILLAGE_CANDIDATE":
            raise RuntimeError("Open Clash of Clans at Home Village on the assigned emulator and scan again.")

    def input_command(*args):
        run_adb_command(runtime.adb_path, device, "shell", "input", *args)

    settings = StateStore(project / "shared").load_application_state()["shared_settings"]
    identity = settings.get("worker_instances", {}).get(str(worker), {}).get("identity", "")
    window_capture = None
    if identity.startswith("memu:"):
        instances, _ = scan_emulator_instances(runtime.adb_path, settings.get("emulator_scan_folders", []))
        instance = next((item for item in instances if item.identity == identity and item.serial == device), None)
        if instance and instance.window_tag:
            window_capture = partial(capture_memu_switch_frame, instance.window_tag)

    return AccountSwitcher(
        project_dir=project, profiles_root=directory / "profiles", capture=capture,
        tap=lambda x, y: input_command("tap", str(x), str(y)),
        swipe_up=lambda: input_command("swipe", "1200", "780", "1200", "410", "500"),
        verify_home=verify_home, cancel_check=lambda: False,
        screenshots_dir=runtime.screenshots_dir,
        capture_switch_list=window_capture,
    ).scan_roster(discover=True)


def scan_worker_roster(project, worker, serial):
    """Run the bounded device scan in a separate process from the GUI."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "runners.run_gui_worker", "--worker", worker,
             "--device", serial, "--scan-roster"],
            cwd=project, env={**os.environ, DEVICE_INTERACTION_ENV: "1", "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=150,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Switch ID roster scan timed out.") from exc
    if result.returncode:
        errors = result.stderr.strip().splitlines()
        raise RuntimeError(errors[-1].removeprefix("RuntimeError: ") if errors else "Roster scan failed.")
    return verified_roster_names(json.loads(result.stdout))


def run_worker(project, args, shutdown, pause, *, memu_window_tag=None, emulator_vendor=None):
    if shutdown.is_set():
        return 0
    print(f"[WORKER STARTUP] Checking ADB and the multitouch helper on {args.device}.", flush=True)
    directory = worker_root(project, args.worker)
    runtime = create_runtime_environment(project, device_id=args.device, worker_dir=directory)
    if args.device not in list_connected_emulators(runtime.adb_path):
        raise RuntimeError(f"{args.device} is no longer connected.")
    store = StateStore(directory / "profiles")
    ensure_multitouch_helper(project, runtime.adb_path, args.device)

    if shutdown.is_set():
        return 0
    print("[WORKER STARTUP] Loading the farming workflow.", flush=True)
    os.environ["BOBOT_DEVICE_ID"] = args.device
    os.environ["BOBOT_WORKER_NUMBER"] = str(args.worker)
    if emulator_vendor:
        os.environ["BOBOT_EMULATOR_VENDOR"] = emulator_vendor
    else:
        os.environ.pop("BOBOT_EMULATOR_VENDOR", None)
    if memu_window_tag:
        os.environ["BOBOT_MEMU_SWITCH_WINDOW"] = memu_window_tag
    else:
        os.environ.pop("BOBOT_MEMU_SWITCH_WINDOW", None)
    from main import main

    if shutdown.is_set():
        return 0

    def publish_status(account, resources, *, village=None):
        print("BOBOT_DASHBOARD_STATUS " + json.dumps({
            "account": account, "resources": resources, "village": village,
        }), flush=True)

    print(f"[WORKER STARTUP] Starting Clash of Clans workflow for {args.account}.", flush=True)
    return main(
        shutdown_event=shutdown, state_store=store, pause_event=pause, startup_account=args.account,
        dashboard_status=publish_status,
    )


if __name__ == "__main__":
    if sys.stderr is not None:
        faulthandler.enable()
    raise SystemExit(run())
