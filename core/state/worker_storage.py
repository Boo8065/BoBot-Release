"""Local storage and exclusive runtime ownership for Dashboard workers."""

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import shutil
import time

from core.state.state_models import new_application_state
from core.state.state_store import StateStore


def worker_root(project, worker):
    if worker not in (1, 2, 3):
        raise ValueError("Worker must be 1, 2, or 3.")
    return Path(project) / "workers" / f"worker_{worker}"


def worker_one_profile_store(project):
    project = Path(project)
    if (project / "shared" / "application_state.json").is_file():
        return StateStore(worker_root(project, 1) / "profiles")
    return StateStore(project / "profiles")


@contextmanager
def local_lock(project, name):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
        raise ValueError("Invalid lock name.")
    directory = Path(project) / ".worker_locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{name}.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"{name} is already in use by another BoBot process.") from exc
        try:
            yield
        finally:
            # Release now; Windows may free the lock some time after close.
            try:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)
            except OSError:
                pass


@contextmanager
def worker_session(project, worker, serial):
    with local_lock(project, f"worker_{worker}"):
        with local_lock(project, "adb_" + serial.replace(":", "_")):
            yield


def worker_write_session(project, worker):
    """Exclusively edit one worker's settings or profiles while it is stopped."""
    return local_lock(project, f"worker_{worker}")


@contextmanager
def shared_settings_session(project, *, timeout=2.0, sleep=time.sleep):
    """Exclusively read, modify, and write shared/application_state.json.

    Hold this only for that brief update. Lock order: take the worker lock
    first, then shared_state. Never take a worker lock while holding this one.
    """
    deadline = time.monotonic() + timeout
    with ExitStack() as locks:
        while True:
            try:
                locks.enter_context(local_lock(project, "shared_state"))
                break
            except RuntimeError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Shared emulator settings are being changed by another "
                        "BoBot window. Try again."
                    ) from exc
            sleep(0.05)
        yield


def migrate_worker_one(project):
    """Copy legacy profiles atomically and keep the original data as a backup."""
    project = Path(project)
    destination = worker_root(project, 1)
    legacy = StateStore(project / "profiles")
    target = StateStore(destination / "profiles")
    shared = StateStore(project / "shared")
    with local_lock(project, "migration"), ExitStack() as locks:
        if destination.parent.resolve() != project.resolve() / "workers":
            raise RuntimeError("The workers directory must be inside the BoBot project.")
        moves = [(project / f"worker_{worker}", worker_root(project, worker)) for worker in (1, 2, 3)
                 if (project / f"worker_{worker}").exists()]
        for source, target_directory in moves:
            locks.enter_context(local_lock(project, source.name))
            if source.resolve() != project.resolve() / source.name or target_directory.exists():
                raise RuntimeError(f"Cannot move {source} to {target_directory}. Check both paths.")
        for source, target_directory in moves:
            target_directory.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target_directory)
        if not shared.application_state_path.exists() and legacy.application_state_path.exists():
            state = legacy.load_application_state()
            if state["last_session"]["lifecycle_state"] not in {"STOPPED", "FAILED"}:
                raise RuntimeError("Stop the legacy BoBot worker before migrating Worker 1.")
            destination.mkdir(parents=True, exist_ok=True)
            if not target.profiles_root.exists():
                staging = destination / "profiles.migrating"
                shutil.copytree(legacy.profiles_root, staging, dirs_exist_ok=True)
                staging.rename(target.profiles_root)
        old_log = project / "logs" / "bot.log"
        new_log = destination / "bot.log"
        if not shared.application_state_path.exists() and old_log.is_file() and not new_log.exists():
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_log, new_log)

        with shared_settings_session(project):
            if not shared.application_state_path.exists():
                previous = legacy.load_application_state()["shared_settings"]
                settings = new_application_state()
                settings["shared_settings"] = {
                    key: previous[key]
                    for key in (
                        "worker_instances", "worker_emulators", "emulator_scan_folders",
                    )
                    if key in previous
                }
                shared.save_application_state(settings)
    return shared
