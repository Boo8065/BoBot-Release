"""Find local MEmu and LDPlayer instances and their current ADB endpoints."""

import csv
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from core.device.emulator_discovery import (
    is_local_emulator_serial,
    list_connected_emulators,
)
from core.device.device_io import run_adb_command


@dataclass(frozen=True)
class EmulatorInstance:
    identity: str
    name: str
    vendor: str
    serial: str | None = None
    online: bool = False
    running: bool = False
    launch_command: tuple = ()
    window_tag: str | None = None


def _registered_folders():
    if os.name != "nt":
        return
    import winreg

    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
                                    access=winreg.KEY_READ | view) as uninstall:
                    for index in range(winreg.QueryInfoKey(uninstall)[0]):
                        try:
                            with winreg.OpenKey(uninstall, winreg.EnumKey(uninstall, index)) as key:
                                name, _ = winreg.QueryValueEx(key, "DisplayName")
                                if not re.search(r"MEmu|LDPlayer", name, re.I):
                                    continue
                                for field in ("InstallLocation", "DisplayIcon"):
                                    try:
                                        value, _ = winreg.QueryValueEx(key, field)
                                    except OSError:
                                        continue
                                    path = Path(os.path.expandvars(value.rsplit(",", 1)[0].strip(' "')))
                                    if path.is_absolute():
                                        yield path.parent if field == "DisplayIcon" else path
                        except OSError:
                            continue
            except OSError:
                continue


def _installations(folders):
    roots = set(_registered_folders() or ())
    roots.update(Path(folder) for folder in folders)
    for letter in "CD":
        drive = Path(f"{letter}:/")
        roots.update(drive / folder for folder in ("LDPlayer", "MEmu", "Program Files/Microvirt"))
    candidates = set()
    for root in roots:
        candidates.add(root)
        try:
            candidates.update(child for child in root.iterdir() if child.is_dir())
        except OSError:
            continue
    for directory in sorted(candidates):
        if (directory / "memuc.exe").is_file():
            yield "MEmu", directory.resolve(), directory / "memuc.exe"
        for name in ("ldconsole.exe", "dnconsole.exe"):
            tool = directory / name
            if tool.is_file():
                yield "LDPlayer", directory.resolve(), tool
                break


def _run(tool, *args):
    return subprocess.run(
        [str(tool), *args], cwd=tool.parent, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, errors="replace", timeout=4, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def _request_elevated_launch(tool, args, name):
    import ctypes
    from ctypes import wintypes

    print(f"Windows requires administrator approval to launch {name}.", flush=True)
    shell_execute = ctypes.windll.shell32.ShellExecuteW
    shell_execute.argtypes = (
        wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int,
    )
    shell_execute.restype = ctypes.c_void_p
    result = shell_execute(None, "runas", str(tool), subprocess.list2cmdline(args), str(tool.parent), 0)
    if (result or 0) <= 32:
        if result == 5:
            raise RuntimeError(f"Windows did not grant permission to launch {name}.")
        raise RuntimeError(f"Windows could not start {name} with elevation (code {result or 0}).")


def _launch_instance(instance):
    tool, *args = instance.launch_command
    try:
        _run(tool, *args)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 740:
            _request_elevated_launch(tool, args, instance.name)
        else:
            raise RuntimeError(f"Could not launch {instance.name}: {exc}") from exc
    except subprocess.SubprocessError as exc:
        raise RuntimeError(f"Could not launch {instance.name}: {exc}") from exc


def _machine(config):
    try:
        return ET.parse(config).find(".//{*}Machine")
    except (OSError, ET.ParseError):
        return None


def scan_emulator_instances(adb_path, folders=()):
    """Return configured instances plus any scan notices without launching emulators."""
    instances = {}
    notices = []
    try:
        connected = set(list_connected_emulators(adb_path))
    except (OSError, RuntimeError) as exc:
        connected = set()
        notices.append(str(exc))

    for vendor, directory, tool in _installations(folders):
        if vendor == "MEmu":
            for config in directory.glob("MEmu* VMs/*/*.memu"):
                machine = _machine(config)
                if machine is None or not machine.get("uuid"):
                    continue
                serial = None
                for rule in machine.findall(".//{*}Forwarding"):
                    if (rule.get("name", "").casefold() == "adb" and
                            rule.get("hostip", "127.0.0.1") in ("", "127.0.0.1")):
                        candidate = f"127.0.0.1:{rule.get('hostport', '')}"
                        if is_local_emulator_serial(candidate):
                            serial = candidate
                            break
                identity = f"memu:{directory}:{machine.get('uuid').lower()}"
                name = machine.get("name") or config.stem
                tag = machine.find(".//{*}GuestProperty[@name='name_tag']")
                instances[identity] = EmulatorInstance(
                    identity, name, vendor, serial, serial in connected, serial in connected,
                    (tool, "start", "-n", name, "-t"),
                    tag.get("value") if tag is not None else None,
                )
            continue

        try:
            rows = _run(tool, "list2")
        except (OSError, subprocess.SubprocessError) as exc:
            notices.append(f"LDPlayer scan failed in {directory}: {exc}")
            continue
        for row in csv.reader(rows.splitlines()):
            if len(row) < 7 or not row[0].isdigit() or row[4] not in {"0", "1"}:
                continue
            index, name = row[:2]
            config = directory / "vms" / f"leidian{index}" / "leidian.vbox"
            machine = _machine(config)
            if machine is None or not machine.get("uuid"):
                notices.append(f"Could not read the identity of LDPlayer instance {name}.")
                continue
            identity = f"ldplayer:{directory}:{machine.get('uuid').lower()}"
            running = row[4] == "1"
            serial = None
            if running:
                try:
                    raw = _run(tool, "adb", "--index", index, "--command", "get-serialno")
                    serial = next((line.strip() for line in raw.splitlines()
                                   if is_local_emulator_serial(line.strip())), None)
                except (OSError, subprocess.SubprocessError):
                    notices.append(f"ADB serial could not be read for {name}.")
            instances[identity] = EmulatorInstance(
                identity, name, vendor, serial, serial in connected, running,
                (tool, "launch", "--index", index),
            )
    return tuple(instances.values()), tuple(notices)


def wait_for_assigned_emulator(adb_path, identity, folders, shutdown, *, timeout=120):
    """Launch the assigned instance once and wait until Android is ready."""
    deadline = time.monotonic() + timeout
    launch_checked = False
    announced = False
    while not shutdown.is_set() and time.monotonic() < deadline:
        instances, _ = scan_emulator_instances(adb_path, folders)
        if shutdown.is_set():
            return None
        instance = next((item for item in instances if item.identity == identity), None)
        if instance is None:
            raise RuntimeError("The assigned emulator was not found. Open Emulator Settings and scan again.")
        serial = instance.serial
        if serial and sum(item.serial == serial for item in instances) != 1:
            raise RuntimeError("Multiple emulator instances report the same ADB address.")
        if serial and serial.startswith("127.0.0.1:") and not instance.online:
            try:
                _run(adb_path, "connect", serial)
            except (OSError, subprocess.SubprocessError):
                pass
        if serial:
            try:
                ready = run_adb_command(adb_path, serial, "shell", "getprop", "sys.boot_completed", timeout=3)
                if ready.stdout.strip() == "1" and not shutdown.is_set():
                    print(f"{instance.name} is ready on {serial}.", flush=True)
                    return instance
            except (RuntimeError, subprocess.TimeoutExpired):
                pass

        if not launch_checked:
            if shutdown.is_set():
                return None
            launch_checked = True
            running = instance.running
            if instance.vendor == "MEmu" and not running:
                tool = instance.launch_command[0]
                try:
                    status = _run(tool, "isvmrunning", "-n", instance.name).strip().casefold()
                    running = status in {"running", "1", "true"}
                except (OSError, subprocess.SubprocessError):
                    pass
            if not running and not shutdown.is_set():
                print(f"Launching {instance.name}.", flush=True)
                _launch_instance(instance)
        if not announced:
            print(f"Waiting for Android and ADB on {instance.name}.", flush=True)
            announced = True
        shutdown.wait(2)
    if not shutdown.is_set():
        raise RuntimeError(f"The assigned emulator did not become ready within {timeout} seconds.")
    return None
